"""Offline 2048 environment. Only the model selects actions."""

import random
from statistics import median

from .laya_probe import CASES, DIRECTIONS, predict


def merge(row):
    values = [value for value in row if value]
    result = []
    reward = 0
    while values:
        value = values.pop(0)
        if values and values[0] == value:
            value += values.pop(0)
            reward += value
        result.append(value)
    return tuple(result + [0] * (4 - len(result))), reward


def slide(grid, move):
    if move not in DIRECTIONS:
        raise ValueError("Invalid direction")
    vertical = move in ("up", "down")
    reverse = move in ("right", "down")
    rows = zip(*grid) if vertical else grid
    result = []
    score = 0
    for row in rows:
        updated, reward = merge(row[::-1] if reverse else row)
        result.append(updated[::-1] if reverse else updated)
        score += reward
    return (tuple(zip(*result)) if vertical else tuple(result)), score


def play(agent, limit, seed, case="blocked_left"):
    rng = random.Random(seed)
    grid = CASES[case]
    timings = []
    score = 0
    moves = 0
    outcome = "limit"
    while moves < limit:
        prediction = predict(agent, grid)
        timings.append(prediction["ms"])
        updated, reward = slide(grid, prediction["move"])
        if updated == grid:
            outcome = "invalid_move" if any(slide(grid, d)[0] != grid for d in DIRECTIONS) else "game_over"
            break
        score += reward
        moves += 1
        empty = [(r, c) for r in range(4) for c in range(4) if not updated[r][c]]
        r, c = rng.choice(empty)
        cells = list(map(list, updated))
        cells[r][c] = 2 if rng.random() < .9 else 4
        grid = tuple(map(tuple, cells))
    return dict(case=case, seed=seed, moves=moves, outcome=outcome, score_gained=score,
                largest=max(map(max, grid)), median_ms=median(timings), last_move=prediction["move"],
                board=grid)
