from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import describe, load_data
from .metrics import classification_metrics
from .model import DACS
from .profiling import Profile, fit_profile


ROOT = Path(__file__).resolve().parents[1]
_HASH_CACHE = {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@contextlib.contextmanager
def preserve_rng():
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def resolve_device(name):
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("use cpu or an explicit cuda device")
    if device.type == "cuda" and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
        raise RuntimeError(f"requested device is unavailable: {device}")
    return device


class IndexedDataset(Dataset):
    def __init__(self, data, indices):
        self.inputs = data.inputs
        self.labels = data.labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        values = np.array(self.inputs[index], dtype=np.float32, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite input sample")
        return torch.from_numpy(values).unsqueeze(1), int(self.labels[index])


class InfiniteBatches:
    def __init__(self, dataset, batch_size, num_workers=0):
        if len(dataset) < 1 or int(batch_size) < 1:
            raise ValueError("source dataset and batch size must be nonempty and positive")
        sampler = torch.utils.data.RandomSampler(dataset, replacement=True, num_samples=max(len(dataset), batch_size))
        batches = torch.utils.data.BatchSampler(sampler, batch_size, drop_last=True)

        class RepeatedSampler(torch.utils.data.Sampler):
            def __init__(self):
                self.batches = batches

            def __iter__(self):
                while True:
                    yield from self.batches

        self.iterator = iter(DataLoader(dataset, batch_sampler=RepeatedSampler(), num_workers=num_workers))

    def __next__(self):
        return next(self.iterator)


def finite_loader(data, indices, batch_size):
    return DataLoader(IndexedDataset(data, indices), batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    labels, probabilities = [], []
    for inputs, truth in loader:
        logits = model(inputs.to(device))["full_logits"]
        labels.append(truth.numpy())
        probabilities.append(logits.softmax(-1).cpu().numpy())
    if not labels:
        raise ValueError("evaluation loader is empty")
    return np.concatenate(labels), np.concatenate(probabilities)


def save_checkpoint(path, model, data, profile, configuration, epoch, score):
    payload = {
        "model": model.state_dict(),
        "input_shape": list(data.input_shape),
        "num_classes": int(data.num_classes),
        "profile": profile.to_dict(),
        "configuration": configuration,
        "epoch": int(epoch),
        "source_validation_accuracy": float(score),
        "inference_head": "full",
    }
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, device="cpu"):
    device = resolve_device(device)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("inference_head") != "full":
        raise ValueError("checkpoint does not specify full-head inference")
    profile = Profile.from_dict(payload["profile"])
    model = DACS(tuple(payload["input_shape"]), payload["num_classes"], profile, payload["configuration"]["model"])
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model, payload


def _indices_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def file_hash(path):
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key in _HASH_CACHE:
        return _HASH_CACHE[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    _HASH_CACHE[key] = digest.hexdigest()
    return _HASH_CACHE[key]


def data_identity(setting, data_root=None):
    specification = describe(setting)
    root = Path(data_root) if data_root is not None else ROOT / specification["data_root"]
    return {
        "inputs_sha256": file_hash(root / specification["x_file"]),
        "labels_sha256": file_hash(root / specification["y_file"]),
        "dataset_configuration_sha256": file_hash(ROOT / "configs/datasets" / f"{setting}.json"),
    }


def validate_configuration(config):
    if config.get("checkpoint_metric") != "accuracy" or config.get("inference_head") != "full":
        raise ValueError("checkpoint selection uses source-validation accuracy; inference always uses the full head")
    for key in ("epochs", "steps_per_epoch", "batch_size", "eval_batch_size"):
        if int(config[key]) < 1:
            raise ValueError(f"{key} must be positive")
    if not 0 < float(config["validation_ratio"]) < 1:
        raise ValueError("validation_ratio must lie in (0,1)")
    if float(config["learning_rate"]) <= 0 or float(config["weight_decay"]) < 0:
        raise ValueError("invalid optimizer parameters")
    if min(float(config["lambda_s"]), float(config["lambda_r"])) < 0:
        raise ValueError("classification weights must be nonnegative")
    if int(config["num_workers"]) != 0:
        raise ValueError("this reproducible loader uses num_workers=0")


def train(setting, target, seed=0, device="cpu", output_root=None, data_root=None, configuration=None, overwrite=False):
    defaults = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
    config = dict(defaults, **(configuration or {}))
    validate_configuration(config)
    if int(seed) < 0:
        raise ValueError("seed must be nonnegative")
    device = resolve_device(device)
    output = Path(output_root or ROOT / "results") / setting / f"target_{target}" / f"seed_{seed}"
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError("run directory is not empty; choose another output root or explicitly use --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("this run is already locked; verify no process is active before removing .running") from exc
    os.close(descriptor)
    started = time.monotonic()
    try:
        write_json(output / "status.json", {"status": "running", "inference_head": "full"})
        effective_config = dict(config, setting=setting, target=int(target), seed=int(seed), data_identity=data_identity(setting, data_root))
        write_json(output / "configuration.json", effective_config)
        seed_everything(seed)
        data = load_data(setting, data_root=data_root, seed=seed, target=target, validation_ratio=config["validation_ratio"])
        train_indices = np.concatenate(data.source_indices)
        np.savez_compressed(output / "split_indices.npz", training=train_indices, validation=data.validation_indices, target=data.target_indices)
        audit = {
            "training_count": int(len(train_indices)),
            "validation_count": int(len(data.validation_indices)),
            "target_count": int(len(data.target_indices)),
            "source_domains": [int(data.domains[indices[0]]) for indices in data.source_indices],
            "target_domain": int(target),
            "training_validation_index_overlap": int(len(np.intersect1d(train_indices, data.validation_indices))),
            "training_target_index_overlap": int(len(np.intersect1d(train_indices, data.target_indices))),
            "validation_target_index_overlap": int(len(np.intersect1d(data.validation_indices, data.target_indices))),
            "training_indices_sha256": _indices_hash(train_indices),
            "validation_indices_sha256": _indices_hash(data.validation_indices),
            "profiling_samples": int(len(train_indices)),
            "target_samples_used_for_training_or_selection": 0,
        }
        if any(audit[key] for key in ("training_validation_index_overlap", "training_target_index_overlap", "validation_target_index_overlap")):
            raise RuntimeError("train/validation/target overlap")
        write_json(output / "split_audit.json", audit)
        sources = [InfiniteBatches(IndexedDataset(data, indices), config["batch_size"]) for indices in data.source_indices]
        validation = finite_loader(data, data.validation_indices, config["eval_batch_size"])
        print(f"[profile] setting={setting} target={target} seed={seed} source_samples={len(train_indices)}", flush=True)
        with preserve_rng(), torch.no_grad():
            profile = fit_profile(
                torch.from_numpy(np.asarray(data.inputs[train_indices], dtype=np.float32)),
                torch.from_numpy(data.labels[train_indices].copy()),
                torch.from_numpy(data.domains[train_indices].copy()),
            )
        write_json(output / "profile.json", profile.to_dict())
        model = DACS(data.input_shape, data.num_classes, profile, config["model"]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        best, best_epoch = float("-inf"), -1
        history = []
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(config["epochs"]):
            model.train()
            totals = np.zeros(4, dtype=np.float64)
            for _ in range(config["steps_per_epoch"]):
                batches = [next(source) for source in sources]
                inputs = torch.cat([batch[0] for batch in batches]).to(device)
                labels = torch.cat([batch[1] for batch in batches]).to(device)
                outputs = model(inputs)
                full = F.cross_entropy(outputs["full_logits"], labels)
                structural = F.cross_entropy(outputs["structural_logits"], labels)
                temporal = F.cross_entropy(outputs["temporal_logits"], labels)
                loss = full + config["lambda_s"] * structural + config["lambda_r"] * temporal
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("nonfinite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                totals += [float(value.detach()) for value in (loss, full, structural, temporal)]
            labels, probabilities = predict_loader(model, validation, device)
            scores = classification_metrics(labels, probabilities, data.num_classes)
            if scores["accuracy"] >= best:
                best, best_epoch = scores["accuracy"], epoch
                save_checkpoint(output / "best_model.pt", model, data, profile, effective_config, epoch, best)
            values = totals / config["steps_per_epoch"]
            row = dict(epoch=epoch, loss=values[0], full_loss=values[1], structural_loss=values[2], temporal_loss=values[3],
                       validation_accuracy=scores["accuracy"], validation_macro_f1=scores["macro_f1"], elapsed_seconds=time.monotonic()-started)
            history.append(row)
            with (output / "history.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(history)
            print(f"[epoch] {epoch+1}/{config['epochs']} loss={values[0]:.6f} source_val_acc={scores['accuracy']:.6f} source_val_mf1={scores['macro_f1']:.6f} elapsed={time.monotonic()-started:.0f}s", flush=True)
        selected, _ = load_checkpoint(output / "best_model.pt", str(device))
        labels, probabilities = predict_loader(selected, finite_loader(data, data.target_indices, config["eval_batch_size"]), device)
        metrics = classification_metrics(labels, probabilities, data.num_classes)
        np.savez_compressed(output / "predictions.npz", indices=data.target_indices, labels=labels, probabilities=probabilities)
        result = dict(setting=setting, target=int(target), seed=int(seed), inference_head="full", best_epoch=best_epoch,
                      source_validation_accuracy=best, metrics=metrics, elapsed_seconds=time.monotonic()-started,
                      parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                      peak_gpu_memory_mb=torch.cuda.max_memory_allocated(device)/1024**2 if device.type=="cuda" else None)
        write_json(output / "metrics.json", result)
        write_json(output / "status.json", {"status": "complete", "inference_head": "full", "artifact_hashes": {
            name: file_hash(output / name) for name in ("best_model.pt", "configuration.json", "profile.json", "metrics.json")
        }})
        print(f"[complete] {setting} target={target} seed={seed} MF1={100*metrics['macro_f1']:.2f} BACC={100*metrics['balanced_accuracy']:.2f} AUPRC={100*metrics['auprc']:.2f}", flush=True)
        return result
    except BaseException as exc:
        write_json(output / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error_type": type(exc).__name__, "inference_head": "full"})
        raise
    finally:
        lock.unlink(missing_ok=True)
