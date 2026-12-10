"""Immutable lag reliability fitted exclusively on supplied source-training samples."""

from dataclasses import asdict, dataclass
import math
from typing import Mapping

import torch

from .coordinates import (
    acf_features, build_patches, canonical_geometry, channel_corr_features,
    temporal_zscore,
)


@dataclass(frozen=True)
class Component:
    block: str
    position: int
    slot: int
    coordinate: float
    effective_pair_count: float
    valid: bool
    B: float
    D: float
    W: float
    E: float


@dataclass(frozen=True)
class Profile:
    """Source statistics and fixed scales; tuples make nested contents immutable.

    ``to_dict`` returns a fresh JSON-serializable mapping. No validation or
    target samples are accepted by ``fit_profile`` on behalf of the caller.
    """

    channels: int
    sequence_length: int
    source_sample_count: int
    source_domains: tuple[int, ...]
    class_counts: tuple[int, ...]
    acf_lag_scales: tuple[float, ...]
    diff_lag_scales: tuple[float, ...]
    components: tuple[Component, ...] = ()

    def __post_init__(self):
        for name in ("source_domains", "class_counts", "acf_lag_scales",
                     "diff_lag_scales", "components"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        geometry = canonical_geometry(self.sequence_length)
        if self.channels < 1 or self.source_sample_count < 1:
            raise ValueError("profile requires channels and source observations")
        if any(not isinstance(row, Component) for row in self.components):
            raise TypeError("components must contain immutable Component objects")
        if (not self.class_counts or any(v < 0 for v in self.class_counts)
                or sum(self.class_counts) != self.source_sample_count):
            raise ValueError("class counts must sum to source_sample_count")
        for scales, count, length in (
            (self.acf_lag_scales, geometry.acf_lag_count, geometry.patch_length),
            (self.diff_lag_scales, geometry.diff_lag_count, geometry.patch_length - 1),
        ):
            if len(scales) != count:
                raise ValueError("lag scales do not match canonical coordinates")
            if any(not math.isfinite(v) or v < 0 for v in scales):
                raise ValueError("lag scales must be finite and nonnegative")
            if any(v != 0 for lag, v in enumerate(scales, 1) if length - lag <= 3):
                raise ValueError("invalid finite-pair coordinates must have zero scale")

    def to_dict(self) -> dict:
        result = asdict(self)
        for key in ("source_domains", "class_counts", "acf_lag_scales",
                    "diff_lag_scales", "components"):
            result[key] = list(result[key])
        return result

    @classmethod
    def from_dict(cls, value: Mapping) -> "Profile":
        fields = dict(value)
        fields["components"] = tuple(Component(**row) for row in fields.get("components", ()))
        return cls(**fields)


def variance_decomposition(values, labels, domains):
    """Frequency-weighted class, class-conditional domain, and within-cell variance."""
    values = values.to(torch.float64)
    total = float(len(values))
    grand = values.mean(dim=0)
    between = torch.zeros(values.shape[1], dtype=torch.float64)
    domain = torch.zeros_like(between)
    within = torch.zeros_like(between)
    for class_id in torch.unique(labels, sorted=True):
        mask = labels == class_id
        class_values = values[mask]
        class_count = int(mask.sum().item())
        class_weight = class_count / total
        class_mean = class_values.mean(dim=0)
        between += class_weight * (class_mean - grand).square()
        class_domains = domains[mask]
        for domain_id in torch.unique(class_domains, sorted=True):
            group_mask = class_domains == domain_id
            group = class_values[group_mask]
            group_count = int(group_mask.sum().item())
            domain += (class_weight * (group_count / float(class_count))
                       * (group.mean(dim=0) - class_mean).square())
            within += (group_count / total) * group.var(dim=0, unbiased=False)
    return between, domain, within


def _lag_scales(rows, block, count):
    sums = [dict(B=0.0, T=0.0, valid=False) for _ in range(count)]
    for row in rows:
        if row.block != block or not row.valid:
            continue
        item = sums[row.slot - 1]
        item["B"] += row.B
        item["T"] += sum((row.B, row.D, row.W, row.E))
        item["valid"] = True
    indices = [i for i, row in enumerate(sums) if row["valid"]]
    scores = [sums[i]["B"] / sums[i]["T"] if sums[i]["T"] != 0 else 0.0
              for i in indices]
    total = sum(scores)
    result = [0.0] * count
    for i, score in zip(indices, scores):
        result[i] = math.sqrt(len(indices) * score / total) if total else 1.0
    return tuple(result)


@torch.no_grad()
def fit_profile(inputs, labels, domains) -> Profile:
    """Fit on all supplied post-split source-training data, never subsampling.

    Inputs are (N,C,T). Labels are nonnegative integer class IDs; domains are
    integer source IDs. Patch correlations are averaged *before* Fisher's
    transform. Moments use float64 and population variances. Fisher uncertainty
    is 1/(effective pairs - 3); coordinates with <= 3 pairs are closed.
    Statistics run on CPU in batches of 512; this does not train a model.
    """
    x = torch.as_tensor(inputs).detach().cpu()
    y_raw = torch.as_tensor(labels).detach().cpu()
    d_raw = torch.as_tensor(domains).detach().cpu()
    if x.ndim != 3 or len(x) == 0 or x.shape[1] < 1:
        raise ValueError("inputs must be a nonempty (N,C,T) tensor")
    if (y_raw.ndim != 1 or d_raw.ndim != 1
            or len(y_raw) != len(x) or len(d_raw) != len(x)):
        raise ValueError("labels and domains must have shape (N,)")
    if not x.is_floating_point():
        x = x.float()
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("source inputs must be finite")
    y, d = y_raw.long(), d_raw.long()
    if not torch.equal(y_raw, y) or not torch.equal(d_raw, d) or (y < 0).any():
        raise ValueError("labels and domains must be integer IDs; labels must be nonnegative")
    geometry = canonical_geometry(x.shape[-1])
    collected = {name: [] for name in ("acf", "diffacf", "channelcorr")}
    for start in range(0, len(x), 512):
        patches = build_patches(temporal_zscore(x[start:start + 512]), geometry)
        blocks = (
            ("acf", acf_features(patches, geometry.acf_lag_count)),
            ("diffacf", acf_features(patches.diff(dim=-1), geometry.diff_lag_count)),
            ("channelcorr", channel_corr_features(patches)),
        )
        for name, features in blocks:
            collected[name].append(features.mean(dim=1))
    rows = []
    for block, parts in collected.items():
        correlations = torch.cat(parts, dim=0)
        epsilon = torch.finfo(correlations.dtype).eps
        values = torch.atanh(correlations.clamp(-1.0 + epsilon, 1.0 - epsilon))
        between, domain, within = variance_decomposition(values, y, d)
        count = geometry.acf_lag_count if block == "acf" else geometry.diff_lag_count
        for position in range(values.shape[1]):
            slot = 0 if block == "channelcorr" else position % count + 1
            pairs = float(geometry.patch_length - slot - (block == "diffacf"))
            valid = pairs > 3.0
            rows.append(Component(
                block, position, slot, float(slot), pairs, valid,
                float(between[position]) if valid else 0.0,
                float(domain[position]) if valid else 0.0,
                float(within[position]) if valid else 0.0,
                1.0 / (pairs - 3.0) if valid else 0.0,
            ))
    return Profile(
        int(x.shape[1]), geometry.sequence_length, len(x),
        tuple(int(v) for v in torch.unique(d, sorted=True)),
        tuple(int(v) for v in torch.bincount(y)),
        _lag_scales(rows, "acf", geometry.acf_lag_count),
        _lag_scales(rows, "diffacf", geometry.diff_lag_count), tuple(rows),
    )
