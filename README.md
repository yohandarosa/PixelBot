<div align="center">
  <img src="App/Assets.xcassets/Robot.imageset/robot.png" width="104" alt="PixelBot, a white robot with a tilted black visor and a red joystick">
  <h1>PixelBot</h1>
  <p><strong>I trained two families of neural networks to play mobile games, then built a macOS agent to test them on a real iPhone.</strong></p>
  <p>Knowledge distillation · Computer vision · Core ML · PyTorch · SwiftUI · XCTest</p>
  <p><a href="#training-pixelnet">PixelNet</a> · <a href="#on-a-real-iphone">Device results</a> · <a href="#run-it-locally">Quick start</a> · <a href="docs/SETUP.md#set-up-with-a-coding-agent">Setup prompt</a> · <a href="docs/MODELS.md">Models &amp; licenses</a></p>
</div>

<p align="center">
  <a href="docs/media/block-blast.gif"><img src="docs/media/block-blast.gif" width="48%" alt="PixelNet Blocks placing gold pieces on the iPhone. The mint cells in Debug show the proposed placement."></a>
  <a href="docs/media/2048.gif"><img src="docs/media/2048.gif" width="48%" alt="PixelNet M merging two 128 tiles into 256 while Debug displays the probabilities for each swipe."></a>
</p>
<p align="center"><strong>Block Blast · PixelNet Blocks</strong> &nbsp; / &nbsp; <strong>2048 · PixelNet M</strong><br>
Real-time playback. Each clip pairs the iPhone mirror with the model’s decision. Click to enlarge.</p>

| Experiment | Key result |
| --- | --- |
| 2048 · model compression | PixelNet M uses **~1,700× fewer parameters** than Laya. |
| Block Blast · simulated games | PixelNet Blocks reached **97.8% of PPO’s median score** with **~100× fewer parameters**. |
| Block Blast · real iPhone | PixelBot verified **29 placements in 60 seconds** using PPO. |

## Training PixelNet

A vision model correctly located two **2** tiles in the same column of a 2048
board, then suggested swiping right to merge them. That would leave the tiles
in separate rows. I wanted to know where a move went wrong, so I built a
[SwiftUI app](App/PixelBot.swift) that lets me inspect the reconstructed board,
compare decisions and verify the resulting gesture independently.

I used **policy distillation** to train PixelNet. For each simulated board,
a pretrained model scored the available moves. I trained a smaller network
from scratch to reproduce those preferences, then measured how well it played
when its own decisions shaped the next board.

| Game | Teacher parameters | Student parameters | Validation move agreement | Median score (student / teacher) |
| --- | ---: | ---: | ---: | ---: |
| 2048 | Laya · 421M | PixelNet M · 248,676 | 69.1% | 1,656 / 2,100 |
| Block Blast | PPO v3 · 1,167,362 | PixelNet Blocks · 11,713 | 66.8% | 1,597 / 1,632.5 |

Scores compare paired simulator runs with illegal moves masked. The 2048 benchmark used 9 validation
seeds capped at 160 moves. Block Blast used 100 fresh seeds capped at 600 moves.
Move agreement measures how often the student picked the teacher’s first choice.

### What changed outside training

**The 2048 boards on the phone were harder to imitate.** PixelNet M’s agreement
with Laya fell from 69.1% on validation boards to **41.8% on recorded iPhone boards**.
The largest tile in the training inputs was 256. Of 919 distinct boards from
verified phone moves, 684 already contained a tile worth 512 or more. That gap
in coverage prompted me to generate longer training games.

**The best imitator didn’t get the highest score.** On 20 new 2048 seeds,
the smallest student beat both larger variants. Action masking, which excludes
swipes that leave the board unchanged, raised its median score from 448 to 2,550.

**A second benchmark changed the conclusion.** PixelNet Blocks nearly doubled
PPO’s median score in the first 50 games. With fresh seeds and a higher move cap,
the scores converged. The smaller model also took slightly longer to decide
in the offline benchmark (0.303 ms vs 0.278 ms).

[Training code](pixelnet/) · [Data splits, baselines and Core ML benchmarks](docs/PIXELNET.md)

## On a real iPhone

**The Mac runs inference. The iPhone runs the game.** PixelNet uses Core ML
for 2048 and PyTorch on CPU for live Block Blast. The [agent harness](pilot/)
reads the board from USB video, requests a move and checks a fresh frame
and the foreground app before sending a gesture through WebDriverAgent.

For Block Blast, I count a placement only when the screen confirms **where
the piece landed, which lines cleared and what remains in the tray**.

PPO chose a move in about **1 ms**. The first live run averaged **913 ms**
for the gesture and **662 ms** for visual confirmation. Preparing the next
move during animations saved 124 ms on average across 17 recordings.
On the phone, both runs still finished with 29 verified placements in a minute.

For a **hyper-casual game team**, I’d use this to test a change like a longer
line-clear animation. Run both builds on the same phone with the same starting
board and policy, then compare confirmation time, missed placements and moves
per minute. Debug shows the board, decision and timings beside the live mirror.

[Engineering notes, failure cases and device benchmarks](docs/ENGINEERING.md)

## Run it locally

**Preview the UI** by opening [PixelBot.xcodeproj](PixelBot.xcodeproj) in Xcode,
pressing Run and selecting **Simulation**. This uses a synthetic cursor and needs no phone.

**For live play**, use an Apple Silicon Mac with macOS 15+, Xcode and an
unlocked iPhone over USB. Install 2048 on the phone and open the classic light
board. PixelBot runs on the Mac. Xcode installs WebDriverAgentRunner on the phone.

```sh
brew install uv libusbmuxd
./scripts/setup.sh --laya
open .local/wda/WebDriverAgent.xcodeproj
```

1. [Sign WebDriverAgentRunner](docs/SETUP.md#2-connect-the-phone) with your Apple team, choose the physical iPhone and press **⌘U**. Leave the runner active.
2. Run `./scripts/live.sh` and select **2048**. Open **Debug** with **⌘D**.
3. Enable **Preview only** before pressing **Start** to inspect one decision. **Live input is on by default.** Click **Stop** or hold **Esc** for one second to cancel future gestures.

Use **Debug → Model** to switch policies during play. A fresh 2048 setup uses
Laya. Locally trained [PixelNet models](docs/PIXELNET.md) appear at launch.
Weights and training data stay outside Git. Block Blast requires a separate
setup. Its upstream checkpoint has no explicit license at the pinned revision.
Confirm permission before installing it.

[Full setup and troubleshooting](docs/SETUP.md) · [Copy a setup prompt](docs/SETUP.md#set-up-with-a-coding-agent) · [Model credits and terms](docs/MODELS.md)

## Explore the code

[Train the 2048 CNN](pixelnet/train.py) · [Distill the Block Blast policy](pixelnet/blocks.py) · [Inspect the Swift control loop](App/Run.swift) · [Verify placements](pilot/block_live.py)

## Next experiments

- Compare PPO and PixelNet Blocks over repeated 60-second runs on the same iPhone.
- Resume after permitted ad dismissals, with checks for ambiguous controls.
- Measure placement accuracy on a second iPhone screen size.
- Replay recorded sessions to catch regressions in verification time and accuracy.

PixelBot is a **non-commercial learning project**. Only use it where automation
is permitted. Keep it out of competitions, leaderboards and reward systems.
Supervise live sessions. Ads, overlays and unfamiliar layouts can interrupt play.

I used Astra as a coding assistant. [Contributing](CONTRIBUTING.md) covers the development workflow.
