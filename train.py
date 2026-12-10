import argparse
import json

from dacs.data import list_settings
from dacs.training import ROOT, train


def main():
    parser = argparse.ArgumentParser(description="Train DACS using source-only profiling and full-head inference.")
    parser.add_argument("--setting", choices=list_settings(), required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root")
    parser.add_argument("--output-root")
    parser.add_argument("--config", default=str(ROOT / "configs/training.json"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lambda-s", type=float)
    parser.add_argument("--lambda-r", type=float)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    for name in ("epochs", "steps_per_epoch", "batch_size", "lambda_s", "lambda_r"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    train(args.setting, args.target, args.seed, args.device, args.output_root, args.data_root, config, args.overwrite)


if __name__ == "__main__":
    main()
