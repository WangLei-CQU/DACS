"""Fixed half-window patches and absolute, channel-major correlation coordinates."""

from dataclasses import dataclass

import torch


EPS = 1e-8


@dataclass(frozen=True)
class Geometry:
    sequence_length: int
    patch_length: int
    stride: int
    starts: tuple[int, ...]
    acf_lag_count: int
    diff_lag_count: int


def input_dimensions(input_shape) -> tuple[int, int]:
    shape = tuple(input_shape)
    if len(shape) == 3 and shape[1] == 1:
        shape = (shape[0], shape[2])
    if len(shape) != 2 or any(int(v) != v or int(v) <= 0 for v in shape):
        raise ValueError("input_shape must be (C,T) or (C,1,T)")
    return int(shape[0]), int(shape[1])


def canonical_geometry(sequence_length: int) -> Geometry:
    length = int(sequence_length)
    if length != sequence_length or length < 12:
        raise ValueError("sequence length must be an integer >= 12")
    patch = length // 2
    stride = max(1, patch // 2)

    def lag_count(n):
        limit = 25 if n <= 128 else 40 if n <= 200 else 80
        return min(limit, max(1, n - 1))

    return Geometry(length, patch, stride,
                    tuple(range(0, length - patch + 1, stride)),
                    lag_count(patch), lag_count(patch - 1))


def temporal_zscore(values: torch.Tensor) -> torch.Tensor:
    mean = values.mean(dim=-1, keepdim=True)
    std = values.std(dim=-1, keepdim=True, unbiased=False)
    return torch.nan_to_num((values - mean) / (std + EPS),
                            nan=0.0, posinf=0.0, neginf=0.0)


def build_patches(inputs: torch.Tensor, geometry: Geometry) -> torch.Tensor:
    """Stack contiguous patches as (N,M,C,P), without padding or tail extension."""
    if inputs.ndim != 3 or inputs.shape[-1] != geometry.sequence_length:
        raise ValueError("inputs must have shape (N,C,T) with the configured T")
    return torch.stack([inputs[..., s:s + geometry.patch_length]
                        for s in geometry.starts], dim=1)


def acf_features(patches: torch.Tensor, lag_count: int) -> torch.Tensor:
    """Uncentered autocorrelation, flattened in channel-major, lag-minor order."""
    denominator = patches.square().mean(dim=-1) + EPS
    parts = []
    for lag in range(1, lag_count + 1):
        if lag >= patches.shape[-1]:
            value = torch.zeros_like(denominator)
        else:
            value = (patches[..., :-lag] * patches[..., lag:]).mean(-1) / denominator
        parts.append(value)
    return torch.nan_to_num(torch.stack(parts, dim=-1).flatten(-2),
                            nan=0.0, posinf=0.0, neginf=0.0)


def channel_corr_features(patches: torch.Tensor) -> torch.Tensor:
    """Patch-centered Pearson correlations, strict upper triangle in row order."""
    n, m, channels, length = patches.shape
    flat = patches.reshape(n * m, channels, length)
    centered = flat - flat.mean(dim=2, keepdim=True)
    std = centered.square().mean(dim=2, keepdim=True).sqrt().clamp_min(EPS)
    normalized = centered / std
    corr = torch.matmul(normalized, normalized.transpose(1, 2)) / float(length)
    left, right = torch.triu_indices(channels, channels, offset=1, device=patches.device)
    return torch.nan_to_num(corr[:, left, right].reshape(n, m, -1),
                            nan=0.0, posinf=0.0, neginf=0.0)
