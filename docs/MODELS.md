# PixelBot teachers and students

[Back to the demo](../README.md) · [Installation](../README.md#run-it-locally)

A policy maps an observation to an action. All policies run on the Mac.
Each receives a board representation. PixelBot reads the screen, builds a compact
description of the board and translates the policy's answer into a gesture.
The simulation uses a synthetic cursor and needs no model.

## PixelNet · local students

I trained [PixelNet](PIXELNET.md) from teacher predictions on simulated boards.
The 2048 variants use Core ML on the Mac. PixelNet Blocks uses PyTorch for live
play and Core ML for offline evaluation. It still requires the upstream simulator
and PPO installation for rule helpers. Training code is included. Generated
checkpoints, datasets and exports stay local.

## 2048 · Laya

[Model card at the pinned revision](https://huggingface.co/linpanda/laya-2048/blob/39f7c6f02f4caabfbac527354725ad28f5e07d2b/README.md)
· [Base model](https://huggingface.co/convaiinnovations/laya)
· [Training project](https://github.com/ctfpanda17/laya-2048)
· [PixelBot adapter](../pilot/laya_probe.py)

**How it learned.** Linpanda fine-tuned a 421 million parameter ModernBERT-large
backbone. An expectimax search algorithm demonstrated 200 games. Over five
rounds of dataset aggregation (DAgger), the model then played its own games
and a stronger teacher labeled the positions it encountered. This gives
the student examples of what to do after its own mistakes.

**One decision.** PixelBot serializes 16 tile values as text. A single forward
pass ranks up, down, left and right. The teacher search does not run on the
Mac. The model may prefer a move that leaves the board unchanged. The runtime
also warns about a clipped temperature in this checkpoint. Treat the displayed
scores as rankings, never as the chance of winning.

**Try it without an iPhone.** Run `./scripts/laya.sh --moves 200 --seed 42`.
The [installer](../scripts/laya.sh) creates a Python 3.12 environment, installs
`laya==0.3.22` and downloads the pinned Hugging Face snapshot to
`.local/laya-2048/` (about 846 MB before runtime dependencies). PyTorch
uses MPS when available and falls back to CPU. Compare the selected move
with the resulting grid over several turns.

**Terms.** The model card and the installed Laya package declare
[Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). This permits
commercial use too. When redistributing covered material, include the
license, preserve applicable notices, identify modified files and carry
forward relevant NOTICE attributions where provided. The license grants
no general trademark rights. PixelBot's educational purpose is separate
from the permissions granted by the model author.

## Block Blast · PPO v3

[Botkraker's pinned repository](https://github.com/Botkraker/block-blast-AI/tree/b8f710d319d6f2065feb52ccaeca97d90bcbf9f0)
· [PixelBot adapter](../pilot/block_policy.py)

**Check permission first.** I found no explicit license for the code or
checkpoint in this revision. Public access alone does not grant general
reuse or redistribution rights. See [GitHub's licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).
Confirm permission with the rights holder before using or sharing these
assets. If unsure, choose Simulation or the 2048-only setup.

**How it learned.** The upstream project trained a policy in a puzzle
simulator with proximal policy optimization (PPO). It evaluates the board
that would remain after each candidate placement and line clear. The
upstream network combines learned scores with a lookahead prior.

**One decision.** A CPU tensor holds five 8 × 8 planes. One records occupied
cells, three encode the tray pieces and one carries the estimated combo
capped at eight and divided by eight. Three slots times 64 anchors give
192 candidates. The adapter excludes illegal moves, selects the highest
remaining score and predicts the resulting grid. A missed piece or an
incorrectly read cell can invalidate that prediction on the phone.

**Installation and trust.** With permission, run `./scripts/blockblast.sh`
to benchmark a synthetic board. The [installer](../scripts/blockblast.sh)
fetches the upstream repository into `.local/blockblast/` and installs
dependencies in `.local/block-libs/`. It also runs the Laya installer if
the shared environment is missing. This path imports and executes upstream
Python code. The 15.8 MB figure covers only `models/ppo_safe/final.zip`.
PixelBot checks its SHA-256 digest before loading the feature extractor
parameters from `policy.pth` with PyTorch's weights-only loader.

```text
56bb8401e49de087b97bef1541be2c71d03401ba78c561e7cf855f5952200f44
```

## Other components and boundaries

[WebDriverAgent](https://github.com/appium/WebDriverAgent/tree/30aac069ecf7891fe1673482d3e962b181e714b5)
is a separately downloaded BSD-licensed test runner. Apple Vision is an
optional system OCR service for 2048. Neither chooses a move. The source
archive contains no third-party checkpoints. Each dependency retains its
own terms. Model licenses grant no permission to automate a particular
game. Check the rules for the exact app and mode before connecting a phone.
