"""Export a single-board policy and compare its scores against PyTorch."""

import argparse
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from pilot.laya_probe import CASES, DIRECTIONS
from .generate import ROOT
from .train import encode, load


def export(output):
    model = load(output)
    sample = encode([CASES["vertical_pair"]])
    traced = torch.jit.trace(model, sample)
    package = ct.convert(
        traced, convert_to="mlprogram", compute_precision=ct.precision.FLOAT32,
        inputs=[ct.TensorType(name="board", shape=sample.shape)],
        outputs=[ct.TensorType(name="logits")], compute_units=ct.ComputeUnit.CPU_ONLY,
    )
    package.input_description["board"] = "One-hot tile exponents, shape [1,16,4,4], channel 0 empty"
    package.output_description["logits"] = ", ".join(DIRECTIONS)
    package.save(str(output / "PixelNet.mlpackage"))
    for grid in CASES.values():
        x = encode([grid])
        result = package.predict({"board": x.numpy()})["logits"]
        np.testing.assert_allclose(result, model(x).detach().numpy(), atol=1e-4, rtol=1e-4)
    print("Core ML parity passed on both reference boards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    export(parser.parse_args().output)
