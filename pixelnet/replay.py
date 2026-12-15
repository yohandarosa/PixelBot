"""Evaluate a student against verified Laya decisions from a local iPhone log."""

import argparse
import json
from pathlib import Path

from pilot.laya_probe import DIRECTIONS
from .generate import ROOT
from .train import load, metrics, tensors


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
    args = parser.parse_args()
    model = load(args.output)
    rows = list(verified(args.log))
    for name, group in [("all", rows), ("late", [r for r in rows if max(map(max, r["board"])) >= 512])]:
        if group:
            print(name, len(group), metrics(model, *tensors(group)))
