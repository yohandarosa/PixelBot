<div align="center">
  <img src="App/Assets.xcassets/Robot.imageset/robot.png" width="104" alt="PixelBot, a white robot with a tilted black visor and a red joystick">
  <h1>PixelBot</h1>
  <p><strong>I trained two families of neural networks and built a macOS agent that autonomously plays games on a real iPhone.</strong></p>
  <p>Knowledge distillation · Computer vision · On-device inference · Core ML · PyTorch · SwiftUI · XCTest</p>
  <p><a href="#training-pixelnet">PixelNet</a> · <a href="#on-a-real-iphone">Device results</a> · <a href="#run-it-locally">Quick start</a> · <a href="docs/SETUP.md#set-up-with-a-coding-agent">Setup prompt</a> · <a href="docs/MODELS.md">Models &amp; licenses</a></p>
</div>

<p align="center">
  <a href="docs/media/block-blast.gif"><img src="docs/media/block-blast.gif" width="48%" alt="PixelNet Blocks placing gold pieces on the iPhone. The mint cells in Debug show the proposed placement."></a>
  <a href="docs/media/2048.gif"><img src="docs/media/2048.gif" width="48%" alt="PixelNet M merging two 64 tiles into 128 while Debug displays the probabilities for each swipe."></a>
</p>
<p align="center"><strong>PixelNet Blocks</strong> plays Block Blast (left) &nbsp; · &nbsp; <strong>PixelNet M</strong> plays 2048 (right)<br>
PixelBot reads the iPhone screen, chooses each move locally on my Mac and sends swipes and drags to the phone over USB.<br>
Both clips show the App Store games at actual speed, without cloud inference, game APIs or human input. Click to enlarge.</p>

| Experiment | Key result |
| --- | --- |
| 2048 · recorded iPhone boards | With **~1,700× fewer parameters** than Laya, PixelNet M improved from **41.8% to 70.0%** move agreement after retraining. |
| Block Blast · simulated games | PixelNet Blocks reached **97.8% of PPO’s median score** with **~100× fewer parameters**. |
| Block Blast · real iPhone | PixelNet Blocks made **24 visually confirmed placements in 60 seconds**. |

## Why casual games?

I wanted to understand what it takes to build an AI agent that can operate
a real iPhone.

I chose 2048 and Block Blast because their rules are simple enough to
simulate. I could generate training examples, compare each student with
its teacher on the same boards and use game scores to see how those
decisions added up over hundreds of moves.

On the phone, the agent has to reconstruct the board from compressed video.
After a drag, it has to tell whether a piece landed, a combo is still playing
or the game is ready for the next move. That same challenge comes up in
other mobile apps. How do you know a gesture had the intended effect?

For a **hyper-casual game studio**, that ability to verify each action
could turn the agent into a playtesting tool for spotting regressions
across builds.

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

| Game | Teacher | Student | Median score (student / teacher) |
| --- | --- | --- | ---: |
| 2048 | Laya · 421M parameters | PixelNet M · 248,676 | 2,000 / 2,108 |
| Block Blast | PPO v3 · 1,167,362 parameters | PixelNet Blocks · 11,713 | 1,597 / 1,632.5 |

For 2048, I evaluated the retrained PixelNet M on 20 paired seeds capped
at 160 moves per game.
For Block Blast, I used 100 paired seeds capped at 600 moves per game.

### What changed outside training

**The phone exposed a gap in my training data.** The largest tile in the
original 2048 training inputs was 256. On the iPhone, 684 of 919 recorded
boards already contained a tile worth 512 or more.

I added 16 longer teacher games and retrained all three networks. On the
same recorded boards, PixelNet M went from matching Laya’s first choice
**41.8%** of the time to **70.0%**. Its median score rose from **1,644 to
2,000** on the 20 paired seeds. On a separate 1,000-move test using the
same seeds, **PixelNet L** earned the highest student median at **7,340**.

**I repeated the Block Blast benchmark.** PixelNet Blocks nearly doubled
PPO’s median score in the first 50 games. With fresh seeds and a higher move cap,
the scores converged. The smaller model also took slightly longer to decide
in the offline benchmark (0.303 ms vs 0.278 ms).

[Training code](pixelnet/) · [Data splits, baselines and Core ML benchmarks](docs/PIXELNET.md)

## On a real iPhone

**The Mac runs inference. The iPhone runs the game.** Retrained PixelNet M
took **38 µs** per board in a Core ML CPU benchmark on the Mac, including
encoding and reading the output. Live Block Blast uses PyTorch on CPU.

The [agent harness](pilot/)
reads the board from USB video, requests a move and checks a fresh frame
and the foreground app before sending a gesture through WebDriverAgent.

For Block Blast, I count a placement only when the screen confirms **where
the piece landed, which lines cleared and what remains in the tray**.

In a 60-second run, PixelNet Blocks sent 25 gestures. I counted **24**.
The final gesture returned after 46.66 seconds, but the reader kept waiting
for a line clear. I included the stall in the timing. On confirmed placements,
the model averaged 2.19 ms, the gesture 882 ms and visual confirmation 870 ms.

### A playtesting scenario

What happens if a designer makes a line-clear animation **300 ms longer**?

I’d run both builds on the same iPhone with the same starting board, piece
sequence and policy, then compare verified moves per minute, missed placements
and time to the next move after each clear.

[Engineering notes, failure cases and device benchmarks](docs/ENGINEERING.md)

## Run it locally

**Preview the UI** by opening [PixelBot.xcodeproj](PixelBot.xcodeproj) in Xcode,
pressing Run and selecting **Simulation**. This uses a synthetic cursor and needs no phone.

**For live play**, connect an unlocked iPhone over USB to an Apple Silicon
Mac with macOS 15+ and Xcode. Install one of these games from the App Store.

- **[2048](https://apps.apple.com/us/app/2048/id840919914)** by Ketchapp — open the classic light 4 × 4 board in portrait.
- **[Block Blast!](https://apps.apple.com/us/app/block-blast/id1617391485)** by Hungry Studio — open Classic mode and follow the [Block Blast setup](docs/SETUP.md#1-prepare-the-mac).

The commands below are for **2048**. PixelBot runs on the Mac.
Xcode installs WebDriverAgentRunner on the iPhone.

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
