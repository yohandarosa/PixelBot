"""Generate reproducible teacher trajectories, one atomic file per game."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

from pilot.laya_game import slide
from pilot.laya_probe import DIRECTIONS, MODEL, QUESTIONS, state

ROOT = Path(".local/pixelnet")


def spawn(grid, rng):
    empty = [(r, c) for r in range(4) for c in range(4) if not grid[r][c]]
    r, c = rng.choice(empty)
    rows = list(map(list, grid))
    rows[r][c] = 2 if rng.random() < .9 else 4
    return tuple(map(tuple, rows))


def initial(rng):
    return spawn(spawn(((0,) * 4,) * 4, rng), rng)


def trajectory(agent, seeds, limit):
    streams = {s: random.Random(s) for s in seeds}
    boards = {s: initial(rng) for s, rng in streams.items()}
    records = {s: [] for s in seeds}
    for _ in range(limit):
        if not boards:
            break
        predictions = agent.predict_batch([state(b) for b in boards.values()], QUESTIONS)
        for (seed, board), prediction in zip(list(boards.items()), predictions, strict=True):
            raw = prediction["answers"]["move"]["probabilities"]
            probs = [float(raw[d]) for d in DIRECTIONS]
            if not all(0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > .01:
                raise ValueError("Invalid teacher distribution")
            move = max(DIRECTIONS, key=raw.get)
            after, gain = slide(board, move)
            if after == board:
                del boards[seed]
                continue
            records[seed].append(dict(board=board, probabilities=probs, move=move, gain=gain))
            boards[seed] = spawn(after, streams[seed])
    return records


def main():
    import laya
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--moves", type=int, default=160)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--output", type=Path, help="Separate directory for benchmark trajectories")
    args = parser.parse_args()
    if min(args.games, args.moves, args.batch) < 1:
        parser.error("Expected positive games, moves and batch size")
    folder = args.output or ROOT / f"games-{args.moves}"
    folder.mkdir(parents=True, exist_ok=True)
    seeds = [s for s in range(args.start, args.start + args.games) if not (folder / f"{s}.json").exists()]
    if not seeds:
        return
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(6)
    agent = laya.load(str(MODEL), device=device)
    total = 0
    start = perf_counter()
    for i in range(0, len(seeds), args.batch):
        batch = trajectory(agent, seeds[i:i+args.batch], args.moves)
        for seed, rows in batch.items():
            dest = folder / f"{seed}.json"
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False))
            tmp.replace(dest)
            total += len(rows)
        print(f"{device} · {total} new examples · {total/(perf_counter()-start):.1f} boards/s", flush=True)


if __name__ == "__main__":
    main()
