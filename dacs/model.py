"""Single-model DACS with calibrated structural and temporal evidence."""

import math
from typing import Mapping

import torch
from torch import nn

from .coordinates import (
    EPS, acf_features, build_patches, canonical_geometry, channel_corr_features,
    input_dimensions, temporal_zscore,
)
from .profiling import Profile


DEFAULT_CONFIG = {
    "evidence_dim": 128,
    "temporal_dim": 128,
    "operator_hidden": 8,
    "heads": 2,
    "kernel": 5,
    "gamma_init": 0.02,
    "gamma_max": 0.15,
}


class SharedChannelLocalOperator(nn.Module):
    """The same local nonlinear operator acts independently on every channel."""

    def __init__(self, hidden_dim: int, heads: int, kernel_size: int):
        super().__init__()
        self.heads = heads
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden_dim, kernel_size, padding=kernel_size // 2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, heads, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, patches):
        n, m, channels, length = patches.shape
        out = self.net(patches.reshape(n * m * channels, 1, length))
        return out.reshape(n, m, channels, self.heads, length)


class ResidualPatternBranch(nn.Module):
    """Two temporal convolutions, temporal mean pooling, and patch projection."""

    def __init__(self, in_channels: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, patches):
        n, m, channels, length = patches.shape
        pooled = self.net(patches.reshape(n * m, channels, length)).mean(dim=2)
        return _finite(self.proj(pooled).reshape(n, m, -1))


def _finite(value):
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _weighted_pool(features, scorer, *, clean_scores=False):
    scores = scorer(features).squeeze(-1)
    if clean_scores:
        scores = _finite(scores)
    weights = _finite(torch.softmax(scores, dim=1))
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(EPS)
    return _finite((features * weights.unsqueeze(-1)).sum(dim=1))


class DACS(nn.Module):
    """Calibrated correlation evidence plus a separately pooled temporal CNN.

    ``input_shape`` is (C,T) or (C,1,T); forward accepts (N,C,T) or (N,C,1,T).
    ``profile`` is a source-only Profile (or its serialized mapping). ``config``
    accepts only DEFAULT_CONFIG keys. Patch length is floor(T/2), stride is
    floor(patch length/2), and lag coordinates are absolute integers.

    The operator perturbation scale is fixed at 0.25. Its ACF residual is
    LayerNorm-normalized, then masked/calibrated using the same source lag
    scales as the fixed ACF. Fusion is fixed evidence + gamma * residual, with
    learned gamma = gamma_max * sigmoid(gamma_eta). Only ACF has a nonlinear
    residual; difference-ACF and channel correlation remain fixed statistics.

    Forward returns three raw logit tensors. Train with positive cross-entropy
    on full + 0.3 * structural + 0.3 * temporal. ``predict`` always returns full
    logits, not probabilities; ``predict_proba`` explicitly returns softmax.
    Neither method changes training/evaluation mode or disables gradients.
    """

    operator_residual_scale = 0.25

    def __init__(self, input_shape, num_classes: int, profile, config=None):
        super().__init__()
        supplied = dict(config or {})
        unknown = supplied.keys() - DEFAULT_CONFIG.keys()
        if unknown:
            raise ValueError(f"unsupported model configuration keys: {sorted(unknown)}")
        settings = {**DEFAULT_CONFIG, **supplied}
        for key in ("evidence_dim", "temporal_dim", "operator_hidden", "heads", "kernel"):
            value = settings[key]
            if isinstance(value, bool) or int(value) != value or int(value) < 1:
                raise ValueError(f"{key} must be a positive integer")
            settings[key] = int(value)
        if settings["kernel"] % 2 != 1:
            raise ValueError("kernel must be odd to preserve patch length")
        gamma_init, gamma_max = float(settings["gamma_init"]), float(settings["gamma_max"])
        if not (math.isfinite(gamma_max) and 0 < gamma_init < gamma_max):
            raise ValueError("require finite 0 < gamma_init < gamma_max")
        channels, length = input_dimensions(input_shape)
        if int(num_classes) != num_classes or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if isinstance(profile, Mapping):
            profile = Profile.from_dict(profile)
        if not isinstance(profile, Profile):
            raise TypeError("profile must be a Profile or its serialized mapping")
        if (profile.channels, profile.sequence_length) != (channels, length):
            raise ValueError("profile and model input shape do not match")
        if len(profile.class_counts) > num_classes:
            raise ValueError("profile contains class IDs outside num_classes")
        self.config = settings
        self.profile = profile
        self.input_shape = tuple(input_shape)
        self.num_classes = int(num_classes)
        self.channels = channels
        self.geometry = canonical_geometry(length)
        self.gamma_max = gamma_max
        self.heads = settings["heads"]
        evidence, temporal = settings["evidence_dim"], settings["temporal_dim"]
        self.register_buffer("acf_lag_scales", torch.tensor(profile.acf_lag_scales, dtype=torch.float32))
        self.register_buffer("diff_lag_scales", torch.tensor(profile.diff_lag_scales, dtype=torch.float32))
        acf_dim = channels * self.geometry.acf_lag_count
        diff_dim = channels * self.geometry.diff_lag_count
        pairs = channels * (channels - 1) // 2
        # Masked coordinates retain their positions in the fixed projector.
        self.band_dim = channels * 8
        self.lag_corr_dim = pairs * sum(lag < self.geometry.patch_length for lag in (1, 2, 4))
        self.structure_projector = nn.Linear(acf_dim + diff_dim + self.band_dim
                                             + pairs + self.lag_corr_dim, evidence)
        self.operator = SharedChannelLocalOperator(settings["operator_hidden"], self.heads, settings["kernel"])
        self.delta_norm = nn.LayerNorm(self.heads * acf_dim)
        with torch.no_grad():
            phase = torch.linspace(0.0, 2.0 * math.pi, steps=acf_dim)
            offsets = [0.02 * (torch.sin(phase) if h % 2 == 0 else torch.cos(phase))
                       for h in range(self.heads)]
            self.delta_norm.bias.copy_(torch.cat(offsets))
        self.delta_norm.requires_grad_(False)
        self.delta_projector = nn.Linear(self.heads * acf_dim, evidence)
        nn.init.zeros_(self.delta_projector.weight)
        nn.init.zeros_(self.delta_projector.bias)
        ratio = gamma_init / gamma_max
        self.gamma_eta = nn.Parameter(torch.tensor(math.log(ratio / (1.0 - ratio)), dtype=torch.float32))
        self.patch_scorer = nn.Linear(evidence, 1)
        self.residual_branch = ResidualPatternBranch(channels, max(channels, temporal), temporal)
        self.residual_patch_scorer = nn.Linear(temporal, 1)
        self.residual_to_struct = nn.Linear(temporal, evidence)
        for scorer in (self.patch_scorer, self.residual_patch_scorer):
            nn.init.zeros_(scorer.weight)
            nn.init.zeros_(scorer.bias)
        self.classifier = nn.Linear(2 * evidence, self.num_classes)
        self.struct_classifier = nn.Linear(evidence, self.num_classes)
        self.residual_classifier = nn.Linear(evidence, self.num_classes)

    @property
    def gamma(self):
        """Differentiable bounded scalar controlling nonlinear structural fusion."""
        return self.gamma_max * torch.sigmoid(self.gamma_eta)

    def forward(self, inputs):
        if inputs.ndim == 4 and inputs.shape[2] == 1:
            inputs = inputs.squeeze(2)
        if inputs.ndim != 3 or inputs.shape[1:] != (self.channels, self.geometry.sequence_length):
            raise ValueError("inputs must match the configured (N,C,T) or (N,C,1,T) shape")
        patches = build_patches(temporal_zscore(inputs), self.geometry)
        acf = acf_features(patches, self.geometry.acf_lag_count)
        diff = acf_features(patches.diff(dim=-1), self.geometry.diff_lag_count)
        corr = channel_corr_features(patches)
        acf_scale = self.acf_lag_scales.repeat(self.channels).to(acf)
        diff_scale = self.diff_lag_scales.repeat(self.channels).to(diff)
        fixed = _finite(torch.cat((
            acf * acf_scale, diff * diff_scale,
            patches.new_zeros(*patches.shape[:2], self.band_dim), corr,
            patches.new_zeros(*patches.shape[:2], self.lag_corr_dim),
        ), dim=-1))
        fixed_projected = _finite(self.structure_projector(fixed))
        bounded = torch.tanh(self.operator(patches))
        anchored = patches.unsqueeze(3)
        perturbed = anchored + self.operator_residual_scale * bounded
        states = anchored + (temporal_zscore(perturbed) - temporal_zscore(anchored))
        raw_delta = torch.cat([
            acf_features(states[:, :, :, h, :], self.geometry.acf_lag_count) - acf
            for h in range(self.heads)
        ], dim=-1)
        # Close invalid slots after affine LayerNorm, including its frozen offset.
        normalized = self.delta_norm(raw_delta) * acf_scale.repeat(self.heads)
        projected = self.delta_projector(normalized)
        gamma = projected.new_tensor(self.gamma_max) * torch.sigmoid(self.gamma_eta).to(projected.dtype)
        patch_evidence = _finite(fixed_projected + gamma * projected)
        structural = _weighted_pool(patch_evidence, self.patch_scorer, clean_scores=True)
        temporal_patches = self.residual_branch(patches)
        temporal = self.residual_to_struct(_weighted_pool(temporal_patches, self.residual_patch_scorer))
        return {
            "full_logits": self.classifier(torch.cat((structural, temporal), dim=1)),
            "structural_logits": self.struct_classifier(structural),
            "temporal_logits": self.residual_classifier(temporal),
        }

    def predict(self, inputs):
        """Return full-head raw logits; there is no inference-head selection."""
        return self(inputs)["full_logits"]

    def predict_proba(self, inputs):
        """Return full-head class probabilities (softmax over classes)."""
        return torch.softmax(self.predict(inputs), dim=1)
