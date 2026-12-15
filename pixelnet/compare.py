"""Compare the saved teacher trajectories and the exported student on held-out seeds."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

from .coreml import CoreMLPolicy, features
from .evaluate import rollout
from .generate import ROOT


def compare(folder, output, limit):
    policy = CoreMLPolicy(output / "PixelNet.mlpackage")
    report = []
    latency = []

    def rank(board):
        started = perf_counter()
        values = policy.model.predict({"board": features(board)})["logits"].reshape(-1).tolist()
        latency.append((perf_counter() - started) * 1000)
        return values

    for path in sorted(folder.glob("*.json")):
        seed = int(path.stem)
        if seed % 8 != 7:
            continue
        rows = json.loads(path.read_text())[:limit]
        if not rows:
            raise ValueError(f"No valid teacher moves for seed {seed}")
        rank(rows[0]["board"])
        teacher = dict(score=sum(row["gain"] for row in rows), moves=len(rows))
        rng = random.Random(seed + 500000)
        baseline = rollout(lambda _: [rng.random() for _ in range(4)], seed, limit, True)
        report.append(dict(seed=seed, teacher=teacher, random_legal=baseline,
                           raw=rollout(rank, seed, limit, False),
                           masked=rollout(rank, seed, limit, True)))
    if not report:
        raise ValueError("No validation seeds found")
    for mode in ("teacher", "random_legal", "raw", "masked"):
        print(mode, {key: median(r[mode][key] for r in report) for key in ("moves", "score")})
    data = dict(limit=limit, coreml_median_ms=median(latency), games=report)
    print("Core ML median (ms)", round(median(latency), 4))
    (output / "comparison.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moves", type=int, default=160)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    args = parser.parse_args()
    compare(ROOT / f"games-{args.moves}", args.output, args.moves)
