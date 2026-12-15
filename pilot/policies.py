"""Discover local 2048 exports once and cache each policy on first use."""

from functools import partial
from pathlib import Path

from .laya_live import load_agent
from .laya_probe import CASES, predict


class Policies:
    def __init__(self, root=Path(".local/pixelnet")):
        self.paths = {}
        self.retrained = set()
        for key, width in (("s", 32), ("m", 76), ("l", 156)):
            package = root / "long" / f"w{width}" / "PixelNet.mlpackage"
            if (package / "Manifest.json").is_file():
                self.retrained.add(key)
            else:
                # The first S experiment used the training script's default folder.
                package = root / ("run" if width == 32 else f"w{width}") / "PixelNet.mlpackage"
                if not (package / "Manifest.json").is_file():
                    continue
            self.paths[key] = package
        self.cache = {}

    @property
    def default(self):
        return "m" if "m" in self.paths else "laya"

    def get(self, key):
        if key not in self.cache:
            if key == "laya":
                policy = partial(predict, load_agent())
            elif key in self.paths:
                from pixelnet.coreml import CoreMLPolicy
                policy = CoreMLPolicy(self.paths[key]).predict_grid
                policy(CASES["vertical_pair"])
            else:
                raise ValueError("Unknown or unavailable 2048 policy")
            self.cache[key] = policy
        return self.cache[key]
