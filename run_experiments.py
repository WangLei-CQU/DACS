import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from dacs.data import list_settings
from dacs.training import data_identity, file_hash


ROOT = Path(__file__).resolve().parent


def resolve_paths(args):
    for name in ("config", "output_root", "data_root"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, str(Path(value).expanduser().resolve()))


def main():
    parser = argparse.ArgumentParser(description="Run every requested target and seed, skipping completed full-head runs.")
    parser.add_argument("--settings", nargs="+", choices=list_settings(), default=list_settings())
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-root")
    parser.add_argument("--output-root", default=str(ROOT / "results"))
    parser.add_argument("--config", default=str(ROOT / "configs/training.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    resolve_paths(args)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.settings)) != len(args.settings) or min(args.seeds) < 0:
        raise ValueError("settings and nonnegative seeds must not be repeated")
    training_config = json.loads((ROOT / "configs/training.json").read_text(encoding="utf-8"))
    training_config.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    tasks = []
    for seed in args.seeds:
        for setting in args.settings:
            config = json.loads((ROOT / "configs/datasets" / f"{setting}.json").read_text(encoding="utf-8"))
            tasks.extend((setting, target, seed) for target in config["target_domains"])
    started = time.monotonic()
    success, failed, reused = 0, 0, 0
    for setting, target, seed in tasks:
        destination = Path(args.output_root) / setting / f"target_{target}" / f"seed_{seed}"
        status = destination / "status.json"
        if status.is_file():
            record = json.loads(status.read_text(encoding="utf-8"))
            expected = dict(training_config, setting=setting, target=int(target), seed=int(seed), data_identity=data_identity(setting, args.data_root))
            intact = all((destination / name).is_file() and file_hash(destination / name) == checksum for name, checksum in record.get("artifact_hashes", {}).items())
            same = (destination / "configuration.json").is_file() and json.loads((destination / "configuration.json").read_text(encoding="utf-8")) == expected
            if record.get("status") == "complete" and record.get("inference_head") == "full" and intact and same and len(record.get("artifact_hashes", {})) == 4:
                reused += 1
                print(f"[reused] {setting} target={target} seed={seed}", flush=True)
                continue
        command = [sys.executable, "-B", str(ROOT / "train.py"), "--setting", setting, "--target", str(target), "--seed", str(seed),
                   "--device", args.device, "--config", args.config, "--output-root", args.output_root]
        if args.data_root:
            command.extend(["--data-root", args.data_root])
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue
        if (destination / ".running").exists():
            failed += 1
            print(f"[locked] {setting} target={target} seed={seed}; no duplicate process launched", flush=True)
            continue
        if destination.exists() and any(destination.iterdir()):
            command.append("--overwrite")
        elapsed = time.monotonic() - started
        print(f"[started] {setting} target={target} seed={seed} total={len(tasks)} success={success} reused={reused} failed={failed} elapsed={elapsed/3600:.2f}h", flush=True)
        try:
            result = subprocess.run(command, cwd=ROOT, check=False)
        except KeyboardInterrupt:
            print("[interrupted] no further tasks will start", flush=True)
            raise SystemExit(130)
        if result.returncode:
            failed += 1
        else:
            success += 1
        elapsed = time.monotonic() - started
        attempts = success + failed
        remaining = len(tasks) - success - failed - reused
        eta = elapsed * remaining / max(1, attempts)
        print(f"[progress] total={len(tasks)} success={success} reused={reused} failed={failed} elapsed={elapsed/3600:.2f}h eta={eta/3600:.2f}h", flush=True)
    print(f"[final] total={len(tasks)} success={success} reused={reused} failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
