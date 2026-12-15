"""Distill Laya's direction distribution into a small convolutional policy."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .generate import ROOT

# Channels encode empty, 2, 4, ..., 32768. Keep preprocessing outside Core ML.
CHANNELS = 16


def encode(boards):
    powers = torch.tensor([[[min(CHANNELS - 1, v.bit_length() - 1) if v else 0
                             for v in row] for row in board] for board in boards])
    return F.one_hot(powers, CHANNELS).permute(0, 3, 1, 2).float().contiguous()


def network(width):
    return nn.Sequential(
        nn.Conv2d(CHANNELS, width, 3, padding=1), nn.ReLU(),
        nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(16 * width, width * 2), nn.ReLU(),
        nn.Linear(width * 2, 4),
    )


def split(folder):
    """Split by game and exclude exact training boards from validation."""
    train, valid = [], []
    for path in sorted(folder.glob("*.json")):
        rows = json.loads(path.read_text())
        (valid if int(path.stem) % 8 == 7 else train).extend(rows)
    seen = {str(r["board"]) for r in train}
    valid = [r for r in valid if str(r["board"]) not in seen]
    if not train or not valid:
        raise ValueError("Generate at least eight games before training")
    return train, valid


def tensors(rows):
    x = encode([r["board"] for r in rows])
    y = torch.tensor([r["probabilities"] for r in rows])
    return x, y / y.sum(1, keepdim=True)


@torch.no_grad()
def metrics(model, x, y):
    logits = model(x)
    return dict(kl=round(F.kl_div(logits.log_softmax(1), y, reduction="batchmean").item(), 5),
                agreement=round((logits.argmax(1) == y.argmax(1)).float().mean().item(), 4))


def fit(folder, width, epochs, output):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    train, valid = split(folder)
    x, y = tensors(train)
    vx, vy = tensors(valid)
    model = network(width)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    history = [metrics(model, vx, vy)]
    info = dict(width=width, parameters=sum(p.numel() for p in model.parameters()),
                train=len(train), validation=len(valid), history=history)
    print(json.dumps(info))
    best = float("inf")
    output.mkdir(exist_ok=True, parents=True)
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(x)).split(128):
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        result = metrics(model, vx, vy)
        history.append(result)
        print(epoch, result, flush=True)
        if result["kl"] < best:
            best = result["kl"]
            info["best_epoch"] = epoch
            torch.save(model.state_dict(), output / "student.pt")
    (output / "training.json").write_text(json.dumps(info, indent=2))


def load(output):
    info = json.loads((output / "training.json").read_text())
    model = network(info["width"])
    model.load_state_dict(torch.load(output / "student.pt", weights_only=True, map_location="cpu"))
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "games-160")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "run")
    args = parser.parse_args()
    if min(args.width, args.epochs) < 1:
        parser.error("Expected positive width and epochs")
    fit(args.data, args.width, args.epochs, args.output)
