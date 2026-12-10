"""Array loading and source-only domain partitions for the supported settings."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "datasets"
_SETTINGS = (
    "dsads_people", "pamap_people", "usc_people", "wesad_people",
    "dsads_position", "pamap_position", "xtime_pamap", "xtime_wesad",
)


@dataclass
class PreparedData:
    """All indices refer to unchanged rows of inputs, labels, and domains.

    inputs has shape (N, C, T); the training adapter inserts the singleton
    spatial dimension. domains contains grouped IDs, not renumbered source IDs.
    Only source_indices may be used to fit a source profile.
    """

    inputs: np.ndarray
    labels: np.ndarray
    domains: np.ndarray
    source_indices: list[np.ndarray]
    validation_indices: np.ndarray
    target_indices: np.ndarray
    input_shape: tuple[int, int, int]
    num_classes: int


def list_settings() -> list[str]:
    """Return the eight supported setting names without reading any data."""
    return list(_SETTINGS)


def describe(setting: str | None = None) -> dict:
    """Return fresh configuration dictionaries, without accessing data arrays."""
    if setting is None:
        return {name: describe(name) for name in list_settings()}
    if setting not in _SETTINGS:
        raise ValueError(f"Unknown setting {setting!r}; choose from {list_settings()}")
    with (CONFIG_DIR / f"{setting}.json").open(encoding="utf-8") as handle:
        return json.load(handle)


def _group_domains(raw_domain: np.ndarray, config: dict) -> np.ndarray:
    groups = config.get("domain_groups")
    unique = sorted(np.unique(raw_domain).tolist())
    if not groups and config.get("auto_group_large_domains", True):
        count = int(config.get("num_domain_groups", 4))
        if len(unique) > int(config.get("domain_grouping_threshold", 5)) and count >= 2:
            base, remainder = divmod(len(unique), count)
            groups, start = [], 0
            for group in range(count):
                size = base + int(group < remainder)
                if size > 0:
                    groups.append(unique[start:start + size])
                    start += size
    if not groups:
        return raw_domain.copy()
    mapping = {}
    for group, members in enumerate(groups):
        for member in members:
            member = int(member)
            if member in mapping:
                raise ValueError(f"Raw domain {member} appears in multiple groups")
            mapping[member] = group
    missing = set(unique) - mapping.keys()
    if missing:
        raise ValueError(f"Domain groups do not cover raw domains {sorted(missing)}")
    return np.array([mapping[int(value)] for value in raw_domain], dtype=np.int64)


def _split_members(members: list[int], ratio: float, seed: int) -> tuple[list[int], list[int]]:
    if len(members) < 2:
        raise ValueError("Domain splitting requires at least two source members")
    members = np.array(sorted(int(member) for member in members), dtype=np.int64)
    shuffled = np.random.default_rng(seed).permutation(members)
    count = math.floor(len(members) * (1.0 - ratio))
    count = max(1, min(count, len(members) - 1))
    return sorted(shuffled[:count].tolist()), sorted(shuffled[count:].tolist())


def _split_indices(
    domains: np.ndarray, raw_domains: np.ndarray, seed: int, target: int, ratio: float,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    source_domains = [int(domain) for domain in np.unique(domains) if domain != target]
    sources, validations = [], []
    # Identity grouping takes the whole-domain branch, even if groups were specified.
    if np.array_equal(domains, raw_domains):
        training, validation = _split_members(source_domains, ratio, seed)
        sources = [np.flatnonzero(domains == domain) for domain in training]
        validations = [np.flatnonzero(domains == domain) for domain in validation]
    else:
        for domain in source_domains:
            mask = domains == domain
            members = np.unique(raw_domains[mask]).tolist()
            training, validation = _split_members(members, ratio, seed + domain)
            sources.append(np.flatnonzero(mask & np.isin(raw_domains, training)))
            validations.append(np.flatnonzero(mask & np.isin(raw_domains, validation)))
    if not sources or any(not len(indices) for indices in sources + validations):
        raise ValueError("Empty source training or validation partition")
    # Concatenation preserves validation-loader order, rather than globally sorting rows.
    return sources, np.concatenate(validations), np.flatnonzero(domains == target)


def _assert_partitions(
    domains: np.ndarray, sources: list[np.ndarray], validation: np.ndarray,
    targets: np.ndarray, target: int,
) -> None:
    training = np.concatenate(sources)
    partitions = (training, validation, targets)
    if any(not len(indices) for indices in partitions):
        raise AssertionError("All partitions must be nonempty")
    if any(len(np.unique(indices)) != len(indices) for indices in partitions):
        raise AssertionError("Duplicate raw row indices within a partition")
    if any(np.intersect1d(left, right).size for left, right in (
        (training, validation), (training, targets), (validation, targets),
    )):
        raise AssertionError("Training, validation, and target raw row indices overlap")
    if np.any(domains[training] == target) or np.any(domains[validation] == target):
        raise AssertionError("Target domain included in source training or validation")
    if not np.all(domains[targets] == target):
        raise AssertionError("Target partition contains a source domain")
    if sum(map(len, partitions)) != len(domains):
        raise AssertionError("Partitions do not cover the original rows")


def _integer_column(values: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} must contain finite integer labels")
    limits = np.iinfo(np.int64)
    if np.any(values < limits.min) or np.any(values >= 2**63):
        raise ValueError(f"{name} is outside the int64 label range")
    return values.astype(np.int64)


def load_data(
    setting: str, data_root: str | Path | None = None, seed: int = 0,
    target: int = 0, validation_ratio: float = 0.2,
) -> PreparedData:
    """Load packaged x/y arrays and reproduce the domain-based partitions.

    data_root defaults to the release's data directory, independently of cwd.
    No resampling, imputation, label remapping, augmentation, or normalization
    is performed. Sample/channel z-score belongs to the model, not this loader.
    Raw row disjointness does not establish independence of recording segments
    measured at different sensor positions.
    """
    config = describe(setting)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(target, (bool, np.bool_)) or not isinstance(target, (int, np.integer)):
        raise ValueError("target must be an integer domain ID")
    ratio = float(validation_ratio)
    if not math.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError("validation_ratio must lie in (0, 1)")
    seed, target = int(seed), int(target)
    if target not in config["target_domains"]:
        raise ValueError(f"target must be one of {config['target_domains']}")
    if config["val_strategy"] != "domain_split":
        raise ValueError("Only domain_split is supported")
    root = Path(data_root) if data_root is not None else ROOT / config["data_root"]
    x = np.load(root / config["x_file"], mmap_mode="r", allow_pickle=False)
    y = np.load(root / config["y_file"], mmap_mode="r", allow_pickle=False)
    if x.ndim != 3 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("Expected x (N,C,T) and y (N,K) with matching row counts")
    if x.dtype.kind not in "fiu" or y.dtype.kind not in "fiu":
        raise ValueError("Expected real numeric input and label arrays")
    shape = (x.shape[1], 1, x.shape[2])
    if shape != tuple(config["input_shape"]):
        raise ValueError(f"Input shape {shape} differs from {config['input_shape']}")
    class_index, domain_index = config["class_index"], config["domain_index"]
    if max(class_index, domain_index) >= y.shape[1]:
        raise ValueError("Missing required class or domain column")
    labels = _integer_column(y[:, class_index], "Class column")
    raw_domains = _integer_column(y[:, domain_index], "Domain column")
    num_classes = int(config["num_classes"])
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("Class labels are outside the configured class range")
    domains = _group_domains(raw_domains, config)
    if sorted(np.unique(domains).tolist()) != config["target_domains"]:
        raise ValueError("Available domains differ from configured target_domains")
    sources, validation, targets = _split_indices(domains, raw_domains, seed, target, ratio)
    _assert_partitions(domains, sources, validation, targets, target)
    # Retain read-only float32 memmaps; other numeric inputs are converted once.
    with np.errstate(over="ignore", invalid="ignore"):
        inputs = x.astype(np.float32, copy=False)
    for start in range(0, len(inputs), 512):
        if not np.isfinite(inputs[start:start + 512]).all():
            raise ValueError("Input contains nonfinite values after float32 conversion")
    return PreparedData(inputs, labels, domains, sources, validation, targets, shape, num_classes)
