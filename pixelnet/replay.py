"""Evaluate a student against verified Laya decisions from a local iPhone log."""

import argparse
import json
from pathlib import Path

from pilot.laya_probe import DIRECTIONS
from .generate import ROOT
from .train import load, metrics, split, tensors


def verified(path):
    pending = {}
    seen = set()
    for line in path.read_text().splitlines():
        event = json.loads(line)
        key = event["run"], event["step"]
        if event["event"] == "prediction":
            pending[key] = event
        elif event["event"] == "verified" and key in pending:
            record = pending.pop(key)
            board = record["grid"]
            if str(board) in seen:
                continue
            seen.add(str(board))
            yield dict(board=board, probabilities=[record["probabilities"][d] for d in DIRECTIONS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    parser.add_argument("--exclude-training", type=Path, help="Exclude exact boards from this training split")
    args = parser.parse_args()
    model = load(args.output)
    rows = list(verified(args.log))
    if args.exclude_training:
        train, _ = split(args.exclude_training)
        seen = {str(r["board"]) for r in train}
        rows = [r for r in rows if str(r["board"]) not in seen]
    for name, group in [("all", rows), ("late", [r for r in rows if max(map(max, r["board"])) >= 512])]:
        if group:
            print(name, len(group), metrics(model, *tensors(group)))
