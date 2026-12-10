import argparse

import numpy as np

from dacs.data import load_data
from dacs.metrics import classification_metrics
from dacs.training import data_identity, finite_loader, load_checkpoint, predict_loader, resolve_device, write_json


def main():
    parser = argparse.ArgumentParser(description="Evaluate the full prediction head of a trained DACS checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root")
    parser.add_argument("--output", default="evaluation.json")
    parser.add_argument("--predictions")
    args = parser.parse_args()
    model, payload = load_checkpoint(args.checkpoint, args.device)
    identity = payload["configuration"]
    if (identity["setting"], identity["target"], identity["seed"]) != (args.setting, args.target, args.seed):
        raise ValueError("setting, target, and seed must match the checkpoint identity")
    if data_identity(args.setting, args.data_root) != identity["data_identity"]:
        raise ValueError("data files or dataset configuration differ from the checkpoint identity")
    data = load_data(args.setting, data_root=args.data_root, seed=args.seed, target=args.target,
                     validation_ratio=payload["configuration"]["validation_ratio"])
    if tuple(data.input_shape) != tuple(payload["input_shape"]) or data.num_classes != payload["num_classes"]:
        raise ValueError("checkpoint and dataset dimensions differ")
    labels, probabilities = predict_loader(model, finite_loader(data, data.target_indices, payload["configuration"]["eval_batch_size"]), resolve_device(args.device))
    metrics = classification_metrics(labels, probabilities, data.num_classes)
    write_json(args.output, dict(setting=args.setting, target=args.target, seed=args.seed, inference_head="full", metrics=metrics))
    if args.predictions:
        np.savez_compressed(args.predictions, indices=data.target_indices, labels=labels, probabilities=probabilities)
    print(metrics)


if __name__ == "__main__":
    main()
