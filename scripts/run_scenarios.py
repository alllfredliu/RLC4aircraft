"""Evaluate the fixed heading, waypoint and step-response scenarios."""

import argparse
from pathlib import Path

from evaluate import CONFIGS, ROOT, evaluate, load_policy

from rlc4aircraft.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--scenario", type=int, choices=(1, 2, 3, 4))
    choice.add_argument("--all", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/runs"))
    args = parser.parse_args()
    if args.scenario == 4:
        parser.error("scenario 4 air-combat pursuit is unavailable")
    if not args.checkpoint and not args.dry_run:
        parser.error("a checkpoint is required for simulation")
    policy = load_policy(args.checkpoint, False, args.dry_run, seed=0)
    for number in CONFIGS if args.all else [args.scenario]:
        raw = load_config(ROOT / "configs" / CONFIGS[number])
        evaluate(
            raw, policy, dry_run=args.dry_run, seed=raw.get("seed") or 0, out=args.out / f"scenario{number}"
        )
    if args.all:
        parser.exit(2, "Completed scenarios 1–3. Scenario 4 air-combat pursuit is unavailable.\n")


if __name__ == "__main__":
    main()
