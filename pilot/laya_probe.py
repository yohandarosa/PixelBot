"""Measure the raw Laya policy without a solver, device or legal-move filter."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".local/laya-2048"
DIRECTIONS = ("up", "down", "left", "right")
# Match the training schema and choice order from linpanda/laya-2048 (Apache-2.0).
QUESTIONS = {"move": {
    "type": "choice",
    "instructions": (
        "You are playing 2048. Tiles with equal numbers merge when they slide into each other. "
        "Keep the largest tile in a corner and keep empty cells. Which move is best?"
    ),
    "criteria": {key: f"slide all tiles {key}" for key in DIRECTIONS},
}}
CASES = {
    "vertical_pair": ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 2, 0), (0, 0, 2, 0)),
    "blocked_left": ((0, 0, 0, 0), (0, 0, 0, 0), (2, 0, 0, 0), (8, 0, 0, 0)),
}


def state(grid):
    if len(grid) != 4 or any(len(row) != 4 for row in grid):
        raise ValueError("Expected a 4x4 grid")
    for row in grid:
        for tile in row:
            if type(tile) is not int or tile < 0 or tile == 1 or tile & (tile - 1):
                raise ValueError("Expected zero or a power of two greater than one")
    lines = ["row%d: %s" % (i, " ".join(str(t) if t else "." for t in row))
             for i, row in enumerate(grid, 1)]
    return {"game": "2048 puzzle, 4x4 board, '.' is empty", "board": "\n".join(lines)}


def predict(agent, grid):
    start = perf_counter()
    response = agent.predict(state(grid), QUESTIONS)
    raw = response["answers"]["move"]["probabilities"]
    if set(raw) != set(DIRECTIONS):
        raise ValueError("Unexpected move labels")
    probs = {key: float(raw[key]) for key in DIRECTIONS}
    if not all(0 <= p <= 1 for p in probs.values()) or not math.isclose(sum(probs.values()), 1, abs_tol=.01):
        raise ValueError("Invalid move probabilities")
    return dict(move=max(probs, key=probs.get), probabilities=probs,
                ms=round(1000 * (perf_counter() - start), 2))


def main():
    import laya
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--moves", type=int, default=0, help="Simulate up to N moves per starting board")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.moves < 0:
        parser.error("--moves must be non-negative")
    device = "mps" if not args.cpu and torch.backends.mps.is_available() else "cpu"
    print(f"Loading Laya-2048 on {device} · no device input", flush=True)
    agent = laya.load(str(MODEL), device=device)
    print(json.dumps({"warmup_ms": predict(agent, CASES["vertical_pair"])["ms"]}), flush=True)
    if args.moves:
        from .laya_game import play
        for case in CASES:
            print(json.dumps(play(agent, args.moves, args.seed, case)), flush=True)
        return
    times = []
    for case, grid in CASES.items():
        for rotation in range(4):
            result = predict(agent, grid)
            times.append(result["ms"])
            # Score the unmodified prediction only after inference.
            target = ("up", "down") if case == "vertical_pair" else ("up", "right")
            ring = ("up", "right", "down", "left")
            expected = {ring[(ring.index(key) + rotation) % 4] for key in target}
            metric = "merges" if case == "vertical_pair" else "changes_board"
            print(json.dumps({"case": case, "degrees": 90 * rotation, **result,
                              metric: result["move"] in expected}), flush=True)
            grid = tuple(zip(*grid[::-1]))
    print(json.dumps(dict(median_ms=round(median(times), 2), max_ms=max(times))))


if __name__ == "__main__":
    main()
