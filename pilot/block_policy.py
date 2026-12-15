"""Inference-only adapter for Botkraker's pinned PPO v3 actor."""

import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1] / ".local"
STUDENT = ROOT / "pixelnet/blocks/PixelNetBlocks.mlpackage"
CHECKPOINT = ROOT / "blockblast/models/ppo_safe/final.zip"
DIGEST = "56bb8401e49de087b97bef1541be2c71d03401ba78c561e7cf855f5952200f44"


class BlockPolicy:
    def __init__(self):
        if not CHECKPOINT.exists() or not (ROOT / "block-libs").exists():
            raise ValueError("Install the PPO model with ./scripts/blockblast.sh")
        archive = CHECKPOINT.read_bytes()
        if hashlib.sha256(archive).hexdigest() != DIGEST:
            raise ValueError("Unexpected Block Blast checkpoint digest")
        os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "mpl"))
        sys.path.extend(map(str, (ROOT / "block-libs", ROOT / "blockblast/src")))
        import torch
        from blockblast.agents.networks import AfterstateExtractor
        from blockblast.env.observation import observation_space

        self.torch = torch
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            state = torch.load(io.BytesIO(bundle.read("policy.pth")), map_location="cpu", weights_only=True)
        self.actor = AfterstateExtractor(observation_space(), prior="lookahead")
        prefix = "features_extractor."
        self.actor.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        self.actor.eval()

    def scores(self, obs):
        return self.actor.action_logits(obs)[0]

    def choose(self, board, pieces, combo=0):
        """Return the tray index, top-left anchor and expected grid after clears."""
        torch = self.torch
        with torch.inference_mode():
            obs = torch.zeros(1, 5, 8, 8)
            obs[0, 0] = torch.tensor(board)
            for slot, cells in enumerate(pieces):
                for row, col in cells:
                    obs[0, slot + 1, row, col] = 1
            obs[0, 4].fill_(min(combo, 8) / 8)
            legal = self.actor.legal(obs)[0]
            if not legal.any():
                raise ValueError("No legal placement detected")
            logits = self.scores(obs).masked_fill(~legal, -torch.inf)
            index = int(logits.argmax())
            if not torch.isfinite(logits[index]):
                raise ValueError("Invalid policy output")
            slot, anchor = divmod(index, 64)
            row, col = divmod(anchor, 8)
            after, lines, _, streak = self.actor.afterstates(obs)
            grid = after[0, index].int().reshape(8, 8).tolist()
            return dict(slot=slot, row=row, col=col, grid=grid, lines=int(lines[0, index]),
                        combo=int(streak[0, index]))


class PixelNetBlocks(BlockPolicy):
    """Reuse the simulator and move decoder. Only Core ML ranks placements."""

    def __init__(self, teacher):
        if not (STUDENT / "Manifest.json").is_file():
            raise ValueError("Missing local PixelNet Blocks export")
        import coremltools as ct
        from pixelnet.blocks import features

        self.torch = teacher.torch
        self.actor = teacher.actor
        self.features = features
        self.network = ct.models.MLModel(str(STUDENT), compute_units=ct.ComputeUnit.CPU_ONLY)

    def scores(self, obs):
        inputs = self.features(self.actor, obs).numpy()
        logits = self.network.predict({"candidates": inputs})["logits"]
        if logits.shape != (1, 192):
            raise ValueError("Unexpected PixelNet Blocks output shape")
        return self.torch.tensor(logits[0])


if __name__ == "__main__":
    model = BlockPolicy()
    times = []
    for _ in range(31):
        start = perf_counter()
        move = model.choose([[0]*8 for _ in range(8)], [[(0, 0)], [(0, 0), (1, 0)], []])
        times.append((perf_counter()-start)*1000)
    print(f"PPO v3 · CPU · {median(times[1:]):.2f} ms median · {move}")
