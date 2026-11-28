"""Evaluate all four scenarios (Scenarios 1-4)."""

import argparse
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from evaluate import CONFIGS, ROOT, evaluate, load_policy

from rlc4aircraft.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--scenario", type=int, choices=(1, 2, 3, 4))
    choice.add_argument("--all", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()
    if not args.checkpoint and not args.dry_run and not args.random_policy:
        parser.error("a checkpoint, --random-policy, or --dry-run is required")
    policy = load_policy(args.checkpoint, args.random_policy, args.dry_run, seed=0)
    for number in sorted(CONFIGS) if args.all else [args.scenario]:
        raw = load_config(ROOT / "configs" / CONFIGS[number])
        evaluate(
            raw,
            policy,
            dry_run=args.dry_run,
            seed=raw.get("seed") or 0,
            out=args.out / f"scenario{number}",
        )


if __name__ == "__main__":
    main()
