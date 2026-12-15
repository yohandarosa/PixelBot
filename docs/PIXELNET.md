# PixelNet · Distilling game policies on a Mac

[2048 results](#first-experiment) · [Block Blast results](#pixelnet-blocks--local-experiment) · [Setup](SETUP.md)

Can a small network learn useful moves from Laya's four direction scores?
This is a supervised distillation experiment. The student starts from
random weights. It never sees a screenshot or a human demonstration.

## First experiment

Laya generated 11,133 valid decisions across 72 simulated games capped
at 160 moves. The split kept 9,842 examples for training and 1,251 for
validation after removing 40 overlapping validation rows.

| Width | Parameters | Core ML size | Median CPU inference | Validation agreement | iPhone log agreement |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 46,980 | 193 KB | 0.029 ms | 67.2% | 40.7% |
| 76 | 248,676 | 1.00 MB | 0.043 ms | 69.1% | 41.8% |
| 156 | 1,022,116 | 4.09 MB | 0.065 ms | 70.9% | 42.7% |

Size is the sum of package files in decimal units. Latency covers single-board
encoding, Core ML prediction and logit extraction on the Mac. It excludes
model loading, vision, choosing a legal direction and sending touches.

### Does better imitation produce better games?

| Policy | Median score on 9 validation seeds, up to 160 moves | Median score on 20 new seeds, up to 1,000 moves |
| --- | ---: | ---: |
| Laya (recorded teacher) | 2,100 | Unmeasured |
| Random legal move | 748 | 794 |
| PixelNet 32, raw | 408 | 448 |
| PixelNet 32, legal mask | 1,528 | **2,550** |
| PixelNet 76, raw | 1,220 | 726 |
| PixelNet 76, legal mask | 1,656 | 2,040 |
| PixelNet 156, raw | 508 | 514 |
| PixelNet 156, legal mask | 1,780 | 2,142 |

The short runs use Core ML for the students and the longer runs use
PyTorch. The two columns have different seeds and budgets. Compare policies
within a column. I initially picked width 32 because
it was smallest and had the best masked median on the longer runs. That
selection makes these runs exploratory. A fresh test set is needed to
estimate performance after model selection.

Two limitations stand out. Without the legal mask, every student's median
fell below random legal play. Also, the largest tile in the generated
inputs was 256. Of 919 distinct verified decisions in earlier iPhone logs,
684 involved tiles worth at least 512. The 32-channel student agreed with
Laya on just 34.8% of those late boards. Longer teacher games are the next
experiment. The live logs contain private session data and stay local.

### Learning curve for width 32

Lower validation KL means a closer match to Laya's direction distribution.
Epoch zero is the untrained model.

```mermaid
xychart-beta
    x-axis "Epoch" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    y-axis "Validation KL" 0 --> 0.9
    line [0.817, 0.534, 0.462, 0.432, 0.398, 0.381, 0.375, 0.382, 0.350, 0.341, 0.339, 0.335, 0.331, 0.332, 0.330, 0.345, 0.330, 0.324, 0.344, 0.322, 0.321]
```

## Reproduce the experiment

Use the [2048 setup](../README.md#run-it-locally) first. These commands
run from the repository root without a phone.

```sh
./scripts/pixelnet.sh generate --games 64 --moves 160 --batch 16
./scripts/pixelnet.sh generate --start 64 --games 8 --moves 160 --batch 8
./scripts/pixelnet.sh train
./scripts/pixelnet.sh evaluate
./scripts/pixelnet.sh export
./scripts/pixelnet.sh compare
.local/laya-env/bin/python -m unittest pixelnet.test_policy
```

[Generation](../pixelnet/generate.py) starts each game with two random
tiles and a dedicated random seed. Laya receives the same text and
question as in live play. Each record stores the board, the four teacher
probabilities in up/down/left/right order, the chosen move and the score
gain. A game stops at a no-op or the move limit. Only moves that changed
the grid enter the dataset. This omits the teacher's failures. Laya's
temperature warning also means its scores may be poorly calibrated.

The generator writes completed games under `.local/pixelnet/games-160/`
and skips existing seeds on restart. Training reads every game in that
folder. Use a fresh folder for a different teacher. For longer trajectories,
use a new move limit and pass its folder to `train --data`.

## What the student learns

Each tile becomes a one-hot vector of length 16. Zero represents an empty
cell. Powers of two use their base-2 exponent, capped at 15. Two 3 × 3
convolutions capture local patterns. A dense layer sees all 16 positions
so it can distinguish corners. The final layer produces four logits.

[Training](../pixelnet/train.py) minimizes cross-entropy against the full
teacher distribution. AdamW uses a learning rate of 0.002, batches of 128
and a fixed initialization seed of 42. Every eighth game (seeds 7, 15, 23 and so on) goes
to validation. Exact matches with training boards are removed from validation.
The checkpoint with the lowest validation KL divergence wins within each run.

Try other capacities with `train --width 76 --output .local/pixelnet/w76`.
Pass the same output path to evaluate, export and compare. Keep the default
`.local/pixelnet/run/` for the live launcher.

## What to measure

- **Imitation.** The learning curve in `training.json` starts before the
  first update. Lower KL means the student better matches the full teacher
  distribution. Agreement counts matching top choices.
- **Autonomous play.** `evaluate` runs the PyTorch student on 20 new seeds
  starting at 100000, up to 1,000 moves each. Raw play stops at the first
  ineffective swipe. Masked play excludes impossible moves and keeps the
  model's ranking among the remaining directions. A random legal policy
  gives a baseline on those same seeds.
- **Matched starts.** `compare` runs Core ML against recorded teacher
  trajectories and random legal play on the validation seeds. Randomness
  is seeded, but different actions can put the next tile in different cells.
  These short runs are development checks. They do not measure win rate.
- **Device observations.** If you have Laya logs, run
  `./scripts/pixelnet.sh replay .local/logs/laya.jsonl`. This measures
  agreement on distinct boards with verified teacher actions. PixelNet
  never controlled the phone during this evaluation.

## Try it in PixelBot

The optional export step installs coremltools in an isolated folder.
It writes a float32 ML Program to `.local/pixelnet/run/PixelNet.mlpackage`
and compares its logits with PyTorch on two reference boards. The current
adapter calls Core ML on the Mac CPU from Python. It does not install a
model on the phone. PyTorch 2.15 is newer than the versions tested by
coremltools 9, so check the export parity result.

With WebDriverAgent running and 2048 visible, use
`./scripts/live.sh`. Enable **Debug → Preview only** before
pressing Start. Check the reconstructed grid and inspect the direction.
Live mode uses legal masking and logs the original choice as `raw_move`
in `.local/logs/pixelnet.jsonl`. Choose **Debug → Model → Laya-2048** for the
teacher. PixelBot defaults to PixelNet M when available and Laya otherwise.

All generated games, weights and logs stay local. See the [teacher model
and terms](MODELS.md) before considering redistribution.

## Switching models during a game

Launch `./scripts/live.sh`, select 2048 and open Debug (⌘D).
Use **Model** while playing. PixelBot finishes verifying the current swipe
before the next decision. The score and move count stay intact. **Last decision**
identifies the model behind the displayed probabilities and inference time.

The menu discovers local `PixelNet.mlpackage` exports at launch under
`.local/pixelnet/` in `run` (S), `w76` (M) and `w156` (L). Each model loads
once per server session. To compare decisions on an unchanged board, enable
**Preview only** before starting and press Start once per model.

## PixelNet Blocks — local experiment

With the authorized Block Blast setup already installed, run
`./scripts/pixelnet.sh blocks all` to regenerate the dataset, train, export
and evaluate. Run `./scripts/pixelnet.sh blocks confirm` for fresh seeds.
These commands overwrite local experiment outputs in `.local/pixelnet/blocks/`.
Keep the datasets, checkpoints and Core ML packages private.

The PPO teacher labeled 12,566 positions across 160 simulated games with
8% random legal exploration. Entire games were held out for validation
(1,098 positions). A shared 72 → 96 → 48 → 1 network learns to rank the
192 candidate placements using the teacher's masked distribution at
temperature 2. After 16 epochs, top-choice agreement was 66.8%.

The student sees the simulated board after each placement, clear and
combo information, occupancy, edge transitions and remaining piece fit.
The simulator supplies legal moves. Core ML runs the scorer only.
The local experiment still loads the upstream actor for its rule helpers.
To test the student, restart `./scripts/live.sh`, select Block Blast, then
choose **Debug → Model → PixelNet Blocks**. PPO v3 remains the default.
Both policies use the same local simulator helpers and require the PPO
installation. Live PixelNet Blocks uses the local PyTorch checkpoint
(`.local/pixelnet/blocks/student.pt`) on CPU. The Python Core ML bridge
crashed while releasing input arrays between requests. The Core ML
export remains available for offline benchmarks only.
For a side-by-side comparison, enable **Preview only** and press Start
once per model on the same board.

| Test seeds | Move cap | Random median score | PPO | Core ML student |
|---|---:|---:|---:|---:|
| 100000–100049 | 300 | 49 | 1,062 | 2,023.5 |
| 200000–200099 | 600 | 56.5 | 1,632.5 | 1,597 |

On the second set, the student scored higher in 54 of 100 paired games.
Three student games and two teacher games reached the cap. The first
set's apparent advantage did not persist. Median decision time including
feature preparation was 0.303 ms for the student and 0.278 ms for PPO,
excluding simulator mask generation, screen capture and device gestures.
The main reduction was in learned parameters (11,713 vs 1,167,362).
