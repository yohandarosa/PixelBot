<div align="center">
  <img src="App/Assets.xcassets/Robot.imageset/robot.png" width="104" alt="PixelBot, a white robot with a tilted black visor and a red joystick">
  <h1>PixelBot</h1>
  <p><strong>A macOS app that watches a real iPhone, plays puzzle games and checks every move.</strong></p>
  <p><a href="#training-pixelnet">PixelNet</a> · <a href="#on-a-real-iphone">Device results</a> · <a href="#run-it-locally">Quick start</a> · <a href="docs/SETUP.md#set-up-with-a-coding-agent">Setup prompt</a> · <a href="docs/MODELS.md">Models &amp; licenses</a></p>
</div>

A vision model correctly read two **2** tiles in the same column of a 2048 board.
Then it told me to swipe right to merge them. A right swipe would leave them in separate rows.

I built PixelBot to find out **where an agent gets a move wrong**. I separated
screen reading, decision-making and touch execution so I could test each one independently.
I trained two families of small neural networks called **PixelNet** and built a
SwiftUI app to compare them with their teachers on the same board.

## Training PixelNet

I used **policy distillation**. For each game, a pretrained model scored the available moves
in simulated games. I trained a smaller network from scratch to reproduce those
preferences, then let it play entire games on unseen seeds.

| Experiment | Teacher | My student | What I measured |
| --- | --- | --- | --- |
| 2048 | Laya · 421M parameters | PixelNet M · 248,676 | 69.1% move agreement on validation boards, 41.8% on recorded iPhone boards |
| Block Blast | PPO v3 · 1,167,362 parameters | PixelNet Blocks · 11,713 | 1,597 median score vs 1,632.5 for PPO across 100 paired simulations |

**Block Blast taught me to repeat the benchmark.** The student scored almost twice
as high as PPO in the first 50 games. On 100 fresh seeds with a higher move cap,
the gap nearly disappeared. The student retained **97.8% of the teacher’s median
score with about 100× fewer learned parameters**. Both used the same game rules
to exclude illegal placements. The smaller network still took slightly longer
to decide (0.303 vs 0.278 ms in the offline benchmark).

**In 2048, the best imitator didn’t play the best games.** The largest student matched
Laya most often, yet the smallest earned the highest median score among students
on 20 new seeds. Filtering out swipes that would leave the board unchanged
raised that student’s median score from 448 to 2,550.

[Training code](pixelnet/) · [Data splits, baselines and Core ML benchmarks](docs/PIXELNET.md)

## On a real iPhone

The Mac gets its game state entirely from pixels. The [agent harness](pilot/)
reads the latest USB video frame, reconstructs the board and asks the selected
model for a move. Before sending a gesture through WebDriverAgent, it checks
a newer frame and the foreground app. After the gesture, it compares the
visible result with the expected board.

In Block Blast, that means checking **where the piece landed, which lines
cleared and what remains in the tray**. A successful HTTP response alone
doesn’t count as a placement.

| Block Blast on iPhone, PPO baseline | Before early inference | With early inference |
| --- | ---: | ---: |
| Verified placements in 60 seconds | 29 | 29 |
| Mean gesture request | 913 ms | 915 ms |
| Mean visual confirmation | 662 ms | 896 ms |

The policy took about **1 ms**. Preparing the next move during animations saved
124 ms on average across 17 recordings. Live throughput stayed flat on two
different boards. Gesture execution and visual confirmation dominated the time per move.

For a **hyper-casual game team**, I’d use this to test a change like a longer
line-clear animation. Run both builds on the same phone with the same starting
board and policy, then compare confirmation time, missed placements and moves
per minute. The [SwiftUI Debug panel](App/PixelBot.swift) shows the reconstructed
board, last decision and timings alongside the live screen.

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

- Resume after permitted ad dismissals, with checks for ambiguous controls.
- Measure placement accuracy on a second iPhone screen size.
- Replay recorded sessions to catch regressions in verification time and accuracy.

PixelBot is a **non-commercial learning project**. Only use it where automation
is permitted. Keep it out of competitions, leaderboards and reward systems.
Supervise live sessions. Ads, overlays and unfamiliar layouts can interrupt play.

I used Astra as a coding assistant. [Contributing](CONTRIBUTING.md) covers the development workflow.
