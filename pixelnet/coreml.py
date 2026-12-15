"""Run the distilled policy on the Mac through Core ML."""

from time import perf_counter

import numpy as np

from pilot.laya_game import slide
from pilot.laya_probe import DIRECTIONS
from .generate import ROOT


def features(grid):
    board = np.zeros((1, 16, 4, 4), dtype=np.float32)
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            channel = min(15, int(value).bit_length() - 1) if value else 0
            board[0, channel, r, c] = 1
    return board


def decision(logits, grid):
    """Mask only no-op directions. Relative scores always come from PixelNet."""
    values = np.asarray(logits).reshape(-1)
    if values.size != 4 or not np.isfinite(values).all():
        raise ValueError("Invalid PixelNet scores")
    legal = [slide(grid, direction)[0] != grid for direction in DIRECTIONS]
    if not any(legal):
        raise ValueError("No legal move left")
    scores = np.where(legal, values, -np.inf)
    weights = np.exp(scores - scores.max())
    probabilities = dict(zip(DIRECTIONS, (weights / weights.sum()).tolist()))
    return dict(move=DIRECTIONS[int(scores.argmax())], probabilities=probabilities,
                raw_move=DIRECTIONS[int(values.argmax())])


class CoreMLPolicy:
    def __init__(self, path=ROOT / "run/PixelNet.mlpackage"):
        import coremltools as ct

        self.model = ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_ONLY)

    def predict_grid(self, grid):
        start = perf_counter()
        logits = self.model.predict({"board": features(grid)})["logits"]
        result = decision(logits, grid)
        return dict(**result, ms=round((perf_counter() - start) * 1000, 3))
