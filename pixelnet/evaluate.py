"""Measure policy latency and autonomous scores on independent game seeds."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from pilot.laya_game import slide
from pilot.laya_probe import DIRECTIONS
from .generate import ROOT, initial, spawn
from .train import encode, load


def rollout(policy, seed, limit, mask):
    rng = random.Random(seed)
    board = initial(rng)
    score = 0
    elapsed = []
    rejected = 0
    for _ in range(limit):
        moves = [slide(board, d) for d in DIRECTIONS]
        legal = [i for i, (after, _) in enumerate(moves) if after != board]
        if not legal:
            break
        start = perf_counter()
        values = policy(board)
        elapsed.append((perf_counter() - start) * 1000)
        if max(range(4), key=values.__getitem__) not in legal:
            rejected += 1
            if not mask:
                break
        after, gain = moves[max(legal, key=values.__getitem__)]
        board = spawn(after, rng)
        score += gain
    return dict(seed=seed, score=score, largest=max(map(max, board)), invalid_top=rejected,
                moves=len(elapsed) - (0 if mask else rejected), median_ms=round(median(elapsed), 4))


def random_legal(seed, limit):
    """Use a separate RNG for the policy so tile spawns keep their seed."""
    rng = random.Random(seed + 500000)
    return rollout(lambda _: [rng.random() for _ in DIRECTIONS], seed, limit, True)


@torch.inference_mode()
def evaluate(output, limit, games):
    torch.set_num_threads(1)
    model = load(output)

    def student(board):
        return model(encode([board]))[0].tolist()

    seeds = range(100000, 100000 + games)
    report = {"random_legal": [random_legal(s, limit) for s in seeds]}
    for mask in (False, True):
        runs = [rollout(student, seed, limit, mask) for seed in seeds]
        name = "legal_mask" if mask else "raw"
        report[name] = runs
    for name, runs in report.items():
        print(name, {k: median(r[k] for r in runs) for k in ("score", "moves", "largest")})
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    parser.add_argument("--moves", type=int, default=1000)
    parser.add_argument("--games", type=int, default=20)
    args = parser.parse_args()
    evaluate(args.output, args.moves, args.games)
