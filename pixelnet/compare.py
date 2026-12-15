"""Compare the saved teacher trajectories and the exported student on held-out seeds."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from .coreml import CoreMLPolicy, features
from .evaluate import random_legal, rollout
from .generate import ROOT


def game_files(folder, test):
    """Keep the original validation split and the 20 benchmark seeds separate."""
    if test:
        return [folder / f"{seed}.json" for seed in range(100000, 100020)]
    return [path for path in sorted(folder.glob("*.json")) if int(path.stem) % 8 == 7]


def compare(folder, output, limit, test=False):
    policy = CoreMLPolicy(output / "PixelNet.mlpackage")
    report = []
    latency = []

    def rank(board):
        started = perf_counter()
        values = policy.model.predict({"board": features(board)})["logits"].reshape(-1).tolist()
        latency.append((perf_counter() - started) * 1000)
        return values

    for path in game_files(folder, test):
        seed = int(path.stem)
        rows = json.loads(path.read_text())[:limit]
        if not rows:
            raise ValueError(f"No valid teacher moves for seed {seed}")
        rank(rows[0]["board"])
        teacher = dict(score=sum(row["gain"] for row in rows), moves=len(rows))
        baseline = random_legal(seed, limit)
        report.append(dict(seed=seed, teacher=teacher, random_legal=baseline,
                           raw=rollout(rank, seed, limit, False),
                           masked=rollout(rank, seed, limit, True)))
    if not report:
        raise ValueError("No validation seeds found")
    for mode in ("teacher", "random_legal", "raw", "masked"):
        print(mode, {key: median(r[mode][key] for r in report) for key in ("moves", "score")})
    data = dict(limit=limit, coreml_median_ms=median(latency), games=report)
    print("Core ML median (ms)", round(median(latency), 4))
    filename = "paired.json" if test else "comparison.json"
    (output / filename).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moves", type=int, default=160)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    parser.add_argument("--paired", action="store_true", help="Use test trajectories for seeds 100000–100019")
    args = parser.parse_args()
    folder = ROOT / f"test-{args.moves}" if args.paired else ROOT / f"games-{args.moves}"
    compare(folder, args.output, args.moves, args.paired)
