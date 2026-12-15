"""Local Block Blast policy distillation. All artifacts stay under .local."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch import nn

from pilot.block_policy import BlockPolicy

ROOT = Path(".local/pixelnet/blocks")


def environment(limit):
    # BlockPolicy validates the pinned checkpoint and registers the simulator.
    from blockblast.env.blockblast_env import BlockBlastEnv
    return BlockBlastEnv(max_steps=limit)


@torch.no_grad()
def collect(actor, games, limit):
    env = environment(limit)
    rows = []
    rng = np.random.default_rng(42)
    for seed in range(games):
        obs, _ = env.reset(seed=seed)
        while True:
            mask = env.action_masks()
            x = torch.from_numpy(obs)[None]
            scores = actor.action_logits(x)[0].numpy()
            rows.append((obs.copy(), mask, scores, seed))
            action = int(np.where(mask, scores, -np.inf).argmax())
            if rng.random() < .08:
                action = int(rng.choice(np.flatnonzero(mask)))
            obs, _, done, capped, _ = env.step(action)
            if done or capped:
                break
    data = dict(zip(("obs", "mask", "scores", "seed"), map(np.stack, zip(*rows))))
    np.savez_compressed(ROOT / "games.npz", **data)
    print(f"Collected {len(rows)} positions across {games} games")


def features(rules, x):
    """Describe each candidate using simulator rules only, without PPO scores."""
    after, lines, delta, combo = rules.afterstates(x)
    pieces = x[:, 1:4].reshape(-1, 3, 64)
    rest = pieces[:, rules.other_slots].repeat_interleave(64, dim=1)
    dead = rules.n_dead(after, rest)
    board = after.reshape(-1, 192, 8, 8)
    horizontal = board.diff(dim=3).abs().sum((2, 3))
    vertical = board.diff(dim=2).abs().sum((2, 3))
    stats = torch.stack((lines, delta, combo / 8, dead, after.sum(-1) / 8,
                         horizontal / 8, vertical / 8, rest.sum((-1, -2)) / 8), -1)
    return torch.cat((after, stats), -1)


def student():
    return nn.Sequential(nn.Linear(72, 96), nn.ReLU(), nn.Linear(96, 48),
                         nn.ReLU(), nn.Linear(48, 1), nn.Flatten(start_dim=1))


def train(actor, epochs):
    torch.manual_seed(42)
    model = student()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    with np.load(ROOT / "games.npz") as data:
        obs, mask, scores, seeds = (torch.from_numpy(data[k]) for k in ("obs", "mask", "scores", "seed"))
    # Split complete games to avoid leaking consecutive boards into validation.
    validation = seeds % 10 == 0
    inputs = torch.cat([features(actor, x) for x in obs.split(64)])
    targets = (scores.masked_fill(~mask, -torch.inf) / 2).softmax(-1)
    indices = torch.where(~validation)[0]
    for epoch in range(epochs):
        for batch in indices[torch.randperm(len(indices))].split(128):
            valid = mask[batch]
            logits = model(inputs[batch][valid].unsqueeze(0)).flatten()
            dense = scores.new_full(valid.shape, -1e9).masked_scatter(valid, logits)
            loss = -(targets[batch] * (dense / 2).log_softmax(-1)).sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred = model(inputs[validation]).masked_fill(~mask[validation], -torch.inf)
            agreement = (pred.argmax(1) == targets[validation].argmax(1)).float().mean()
            print(f"Epoch {epoch+1}: agreement {agreement.item():.3f}", flush=True)
    torch.save(model.state_dict(), ROOT / "student.pt")
    print("Training and validation positions:", len(indices), int(validation.sum()))


def load(path=ROOT / "student.pt"):
    model = student()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def export(actor):
    import coremltools as ct

    model = load()
    with np.load(ROOT / "games.npz") as data:
        samples = torch.from_numpy(data["obs"][data["seed"] % 10 == 0][:32])
    boards = features(actor, samples)
    sample = boards[:1]
    package = ct.convert(
        torch.jit.trace(model, sample), convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32, compute_units=ct.ComputeUnit.CPU_ONLY,
        inputs=[ct.TensorType(name="candidates", shape=sample.shape)],
        outputs=[ct.TensorType(name="logits")],
    )
    for x in boards.split(1):
        output = package.predict({"candidates": x.numpy()})["logits"]
        np.testing.assert_allclose(output, model(x).numpy(), atol=1e-4, rtol=1e-4)
    package.save(str(ROOT / "PixelNetBlocks.mlpackage"))
    print("Core ML parity passed:", len(samples), "boards")


@torch.no_grad()
def evaluate(actor, games, limit, first_seed, report):
    import coremltools as ct

    model = ct.models.MLModel(str(ROOT / "PixelNetBlocks.mlpackage"),
                              compute_units=ct.ComputeUnit.CPU_ONLY)
    env = environment(limit)
    results = {}
    for name in ("random", "teacher", "student"):
        records, times = [], []
        for seed in range(first_seed, first_seed + games):
            rng = np.random.default_rng(seed)
            obs, _ = env.reset(seed=seed)
            while True:
                mask = env.action_masks()
                start = perf_counter()
                x = torch.from_numpy(obs)[None]
                if name == "random":
                    scores = rng.random(192)
                elif name == "teacher":
                    scores = actor.action_logits(x)[0].numpy()
                else:
                    inputs = features(actor, x).numpy()
                    scores = model.predict({"candidates": inputs})["logits"][0]
                if not np.isfinite(scores[mask]).all():
                    raise ValueError("Non-finite action score")
                action = int(np.where(mask, scores, -np.inf).argmax())
                times.append(1000 * (perf_counter() - start))
                obs, _, done, capped, info = env.step(action)
                if done or capped:
                    records.append(dict(seed=seed, score=info["score"], moves=info["moves"], capped=capped))
                    break
        summary = dict(score=median(r["score"] for r in records),
                       moves=median(r["moves"] for r in records),
                       capped=sum(r["capped"] for r in records), ms=round(median(times), 3))
        results[name] = dict(medians=summary, games=records)
        print(name, summary, flush=True)
    (ROOT / report).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("collect", "train", "export", "evaluate", "confirm", "all"))
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    actor = BlockPolicy().actor
    if args.task in ("collect", "all"):
        collect(actor, 160, 150)
    if args.task in ("train", "all"):
        train(actor, 16)
    if args.task in ("export", "all"):
        export(actor)
    if args.task in ("evaluate", "all"):
        evaluate(actor, 50, 300, 100000, "evaluation.json")
    if args.task == "confirm":
        evaluate(actor, 100, 600, 200000, "confirmation.json")
