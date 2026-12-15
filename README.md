<div align="center">
  <img src="App/Assets.xcassets/Robot.imageset/robot.png" width="104" alt="PixelBot, a white robot with a tilted black visor and a red joystick">
  <h1>PixelBot</h1>
  <p><strong>A local AI agent that plays puzzle games on a real iPhone.</strong></p>
  <p>Computer vision · Imitation learning · Reinforcement learning · SwiftUI · XCTest</p>
  <p><a href="#designing-the-agent">Agent design</a> · <a href="#evaluating-the-agent">Evaluation</a> · <a href="#playtesting-a-game-build">Playtesting</a> · <a href="#run-it-locally">Quick start</a> · <a href="#set-up-with-a-coding-agent">Agent setup</a> · <a href="docs/MODELS.md">Models &amp; licenses</a></p>
</div>

**In Block Blast, the model picked a move in about 1 ms. PixelBot verified 29 placements in a minute on a real iPhone.**
Where did the other two seconds per move go?

I built PixelBot to study the gap between a model picking an action and an
agent getting it right on a physical device. A SwiftUI app on the Mac
receives a live video feed from the iPhone over USB. A local Python service reads the board
and runs a policy, a model that chooses a move from the board state. The Mac then sends a swipe or drag to the phone
and watches the game respond. The screen is the only source of game state.

**My contribution is the agent harness.** I designed the board readers,
integrated two pretrained policies, built the gesture and verification loop,
and measured where it failed. I built the Mac app so I could inspect a
decision before letting the agent touch the phone. I used Astra as a coding
assistant. The [model guide](docs/MODELS.md) credits the authors who trained
the policies.

> **Educational use only.** This is a non-commercial experiment in building
> and evaluating agents. Use it only where automation is permitted. Keep it
> out of competitions, leaderboards and reward systems.

**Training a smaller policy.** [PixelNet](docs/PIXELNET.md) is my experiment
in distilling Laya into a convolutional network and exporting it to Core ML.
The Debug model picker keeps Laya and PPO available as baselines.

## Designing the agent

### Can a model read the board and still get the move wrong?

My first 2048 experiments asked a vision model to read a 2048 screenshot and choose
a swipe. It correctly placed two 2s in the same column, then claimed a right
swipe would merge them. That move slides both tiles sideways. They stay in
separate rows.

I split the problem into three questions I could test independently.

| Question | How I test it |
| --- | --- |
| Did the agent see the right board? | Compare the phone mirror with the reconstructed grid in Debug. |
| Did it choose a useful action? | Give the policy a known board and evaluate its moves in a simulator. |
| Did the phone execute that action? | Compare a fresh frame with the expected grid and tray after the gesture. |

```mermaid
flowchart TD
    A["iPhone · latest frame"] --> B["Vision · reconstruct the board"]
    B --> C["Policy · rank possible moves"]
    C --> D{"Does a newer frame still match?"}
    D -->|No| A
    D -->|Yes| E["XCTest · send one gesture"]
    E --> F{"Does the observed outcome match?"}
    F -->|Yes| A
    F -->|Still animating| G["Read another frame"]
    G --> F
```

### Two policies, two ways to represent a game

**2048 · Imitation learning.** [Laya-2048](pilot/laya_probe.py) learned
from games labeled by an expectimax search algorithm. I serialize the 16
tile values as four lines of text. One inference pass ranks four directions.
PixelBot takes the highest-ranked direction, even if it is a poor move.
The [game rules](pilot/laya_game.py) let me replay the chosen swipe and
check that the observed board contains the expected merges and one new tile.
The reader learns digit templates from verified boards, which helps it
recognize tiles when colors change.

**Block Blast · Reinforcement learning.** The [PPO adapter](pilot/block_policy.py)
encodes the board as five 8 × 8 planes. One records occupancy, three describe
the available pieces and one carries the estimated combo. Three tray slots
times 64 anchors give **192 candidate placements**. The adapter masks illegal
placements and takes the highest remaining score from the upstream actor,
which combines learned scores with a lookahead prior. It also computes the
grid that should remain after any completed lines disappear.

That predicted grid gives the agent a way to check its own work. If the
last piece was played, the next three shapes are unknown. PixelBot waits
for two matching reads of the new tray at least 120 ms apart before
accepting the refill. It can prepare the next move early and reuse it only
if the grid, pieces and combo match.

### A failure I could reproduce

On a wood-themed board, the agent placed a blue 3 × 3 square in the lower
right corner. The score rose by nine. PixelBot kept reporting
`Waiting for lines to clear` even though the move completed no lines.

The compressed stream made the lower shadow look like part of the board.
The reader sampled the rim and classified the bottom row as full. I changed
the [reader](pilot/block_vision.py) to locate the upper and lower edges
independently when the first read fails. The corrected reader recovered the
grid and all three tray shapes on **15 of 15 frames from that scene**.
I added a [synthetic regression test](tests/test_block_live.py) for the
asymmetric shadow.

## Evaluating the agent

### How much does the first move tell us?

In the [2048 probe](pilot/laya_probe.py), I rotated two starting boards
through four orientations. On the board with an adjacent pair of 2s, Laya
passed up the immediate merge **four times out of four**. On the board
with a blocked direction, all four choices moved tiles.

Should I reject the model for missing that first merge? I ran the same
two starting positions for up to 3,000 moves each, with seed 42 and no
solver correcting the policy.

| Starting position | First choice at 0° | Moves completed | Largest tile | Score gained |
| --- | --- | ---: | ---: | ---: |
| Vertical pair | Left | 3,000 | 4,096 | 66,784 |
| Left blocked | Right | 3,000 | 4,096 | 66,936 |

Both **simulations** reached the move limit. An immediate merge turned out
to be a poor acceptance test for this policy. Two runs with one seed are
too few to estimate a win rate. To repeat the experiment after setup,
run `./scripts/laya.sh` for the rotations, then
`./scripts/laya.sh --moves 3000 --seed 42` for the longer runs.

### What limits throughput on a real iPhone?

I counted a placement only when the screen matched the expected result.
A successful WebDriverAgent (WDA) response just tells me the gesture was sent.

| Experiment | Observation | Decision |
| --- | --- | --- |
| Three 15-second stream profiles | 18.5 FPS with a 77 ms worst gap versus 20 FPS with a 228 ms gap | Request 20 FPS, 50% scale and 50% JPEG quality |
| WDA animation wait | Calls near 3.2 s fell to about 1.25 s in one trial | Disable the extra wait for the Block Blast launcher and verify visually |
| Two drag transports | Median 910 ms for W3C and 975 ms for native, with 10/10 placements confirmed for each | Keep W3C as the default |
| Fresh-frame verification | Mean confirmation fell from 1,144 to 1,033 ms on 17 recordings | Consume new frames immediately during ordinary animations |
| Preparing the next move early | On the same recordings, the next drag was ready 124 ms earlier on average | Reuse the proposal only after verification |

#### Where did the time go?

In the first live run below, a confirmed placement took about **2.07 seconds**
on average (60 seconds divided by 29 placements). About **0.91 seconds**
went to the device call and **0.66 seconds** to visual confirmation.
The remaining time includes work between moves. With inference around
1 ms, even eliminating it entirely would barely change the pace.

Two optimizations targeted those delays. I replaced an extra wait in the
device driver with a check of the actual board, then prepared the next
proposal while the screen was still settling. Only a matching observation
lets the harness reuse that work.

#### Did the faster replay improve live play?

| 60-second run | Confirmed placements | Mean WDA time | Mean visual confirmation |
| --- | ---: | ---: | ---: |
| Before early inference | 29 | 913 ms | 662 ms |
| With early inference | 29 | 915 ms | 896 ms |

**Throughput stayed flat.** The second run prepared 28 of 31 proposals
early, but spent more time waiting for the board to settle. The live trials
used different boards. The replay comparison used identical recorded frames,
local inference and mocked touch dispatch. An additional recording ended on
an ad. Neither replay path authorized a gesture on that screen.

### Run the probes and measure a session

After [setup](#run-it-locally), run the stream comparison with WDA active
and the live app closed. The policy benchmarks run without a phone.
Review [permissions](docs/MODELS.md) before running the Block Blast installer.

```sh
./scripts/stream.sh --compare
./scripts/laya.sh --moves 200 --seed 42
./scripts/blockblast.sh
```

For a live measurement, start a timer and count only new
`verify` entries with `changed: true` and `stepMS` over 60 seconds in
`.local/logs/blocks.jsonl`. This excludes replay taps and proposed moves.
The 2048 log is `.local/logs/laya.jsonl`.

<details>
<summary>Timing fields and calibration</summary>

- `foregroundMS`, `windowMS` and `actionsMS` break down the WDA calls.
  `wdaMS` covers the entire dispatch, including device checks.
- `verifyMS` measures time from WDA return to visual confirmation.
  `stepMS` covers proposal preparation through confirmation. Gaps between
  steps also count toward wall-clock throughput.
- The default drag uses an 80 ms pickup, a 200 ms linear movement and a
  140 ms hold. Set `PIXELBOT_BLOCK_SLOW=1` for the original 640 ms gesture
  or `PIXELBOT_BLOCK_NATIVE=1` to try native velocity-based dragging. Slow
  mode takes precedence. A transport failure never triggers a second touch.
- The reference phone measured 393 × 852 points. Its Classic board used
  1.5× finger travel and a 2.25-cell lift. Set `PIXELBOT_BLOCK_LIFT` between
  0 and 3 to adjust the lift. Preview first.
- The shared launcher disables the WDA animation wait until the
  launcher exits, including game switches. Normal exit and Ctrl+C restore
  the original settings.

</details>

## Playtesting a game build

Hyper-casual games are a useful place to test an agent. The controls are
simple enough to describe in a sentence, but a single move can trigger a
combo, a celebration and a new set of pieces. A team working on its own
game could use the same approach to investigate a release question.

**Suppose a designer lengthens the line-clear animation. Can the agent
still place the next piece at the same pace?**

1. Start from a known board with a nearly full row and one piece left.
   Repeat on the previous build using the same phone, policy, capture
   settings and, if the game supports it, random seed.
2. Check that the selected piece landed, the row disappeared and the tray
   refilled. Record time to confirmation, retries and confirmed moves per
   minute. Review any stalls against the reconstructed board.
3. Compare several runs. If gesture time stays flat but confirmation time
   rises, inspect the animation and the reader before attributing the
   difference to the game.

This is a proposed QA workflow. PixelBot currently logs moves and timings
for two supported layouts. A new game needs its own reader, policy adapter
and outcome checks. These timings include USB, XCTest and image processing.
Use them to identify a scenario worth profiling in Instruments. Stream FPS
alone cannot tell you the game's rendering frame rate.

## Controlling a physical iPhone

The [SwiftUI app](App/PixelBot.swift) keeps the phone mirror clear while
**Debug** (⌘D) shows what the policy sees. In **Preview only**, a developer
can compare the proposed placement or swipe with the real board before
enabling input. Two details mattered on hardware.

- **Where should the finger go?** In Block Blast, the piece floats above
  the finger and travels about 1.5 times as far on the reference phone.
  I [invert that motion](pilot/block_vision.py) around the pickup point
  and convert the result to iPhone points. Dragging directly to the target
  cell can overshoot it.
- **Is the decision still valid?** The [Mac controller](App/Run.swift)
  requests a newer frame before dispatch. The [Block Blast session](pilot/block_live.py)
  rejects frames aged 200 ms or more and expires a drag ticket after one
  second. The [device layer](pilot/device.py) checks the foreground app.
  Stop cancels future submissions. A gesture already in XCTest can finish.

## Models and downloads

| Experiment | Local policy | Download | Upstream terms |
| --- | --- | --- | --- |
| Simulation | Synthetic cursor | None | No model required |
| 2048 | Laya-2048 · 421M parameters | [laya.sh](scripts/laya.sh) · ~846 MB snapshot | Apache 2.0 |
| Block Blast | Botkraker PPO v3 · CPU | [blockblast.sh](scripts/blockblast.sh) · 15.8 MB checkpoint plus upstream code | No explicit license found at the pinned revision |

Read the [model guide](docs/MODELS.md) for training methods, inputs, limitations,
source revisions and redistribution conditions. **Confirm permission before
installing Block Blast assets.** The full setup fetches and runs third-party
code. The 2048-only path skips that download.

## Run it locally

**Just want to see the interface?** Open [PixelBot.xcodeproj](PixelBot.xcodeproj)
in Xcode and press Run. Select **Simulation** and click **Start**. The cursor
is synthetic and the phone stays untouched. For live play, use the launcher below.

### What goes on each device?

| Device | Install | What it does |
| --- | --- | --- |
| Mac | PixelBot from this repository, Xcode and the Python environment | Displays the mirror, reads the board and runs the policy locally |
| iPhone | One supported puzzle game from the App Store | Provides the board you see and play |
| iPhone | WebDriverAgentRunner, installed by Xcode over USB | Streams the screen and executes gestures requested by the Mac |

**PixelBot runs on the Mac.** You do not need to find PixelBot or
WebDriverAgent in the App Store. Download or clone this repository on the
Mac, then open its root folder (the one containing `PixelBot.xcodeproj`).

Choose one game before setup.

- **2048** is the simplest first test. Use a portrait 4 × 4 board with
  the classic light theme. The app name or bundle identifier must contain
  `2048`. Different editions use different layouts. Verify all 16 cells
  in Preview before enabling input.
- **[Block Blast!](https://apps.apple.com/us/app/block-blast/id1617391485)**
  uses Classic mode, an 8 × 8 grid and a tray with up to three pieces.
  Live input checks for `com.blockpuzzle.us.ios`. Review the
  [upstream permissions](docs/MODELS.md) before choosing this option.

### Set up with a coding agent

Open the repository in a coding agent on your Mac. Copy the entire prompt
below. It defaults to 2048. For an authorized Block Blast setup, change
the game on the first line. You handle account sign-in, device trust and
signing in Xcode. The agent should finish with the mirror ready.

```text
Set up PixelBot for 2048 on this Mac and my USB-connected iPhone.
Read README.md, docs/MODELS.md and the scripts before running anything.
Work from the repository root. Preserve my changes and existing local
assets. Do not edit tracked files, commit, push or publish anything.

1. Check Apple Silicon, macOS 15+, full Xcode with iOS support, Git,
   Homebrew, uv and iproxy. Install missing uv or libusbmuxd with Homebrew.
   Explain any remaining prerequisites and how I can complete them.
2. For 2048 run ./scripts/setup.sh --laya. Never omit the flag.
   For Block Blast, explain the missing upstream license and confirm I
   have permission before running ./scripts/setup.sh --all.
   Run ./scripts/check.sh. Stop on failure and report the failing command.
3. Tell me which game and mode to open. Open the WDA Xcode project at
   .local/wda/WebDriverAgent.xcodeproj and guide me through USB pairing,
   Developer Mode, signing WebDriverAgentRunner and Product > Test on
   my physical phone. Let me enter credentials only in Apple's UI.
   Wait for me to confirm ServerURLHere and a visible game board.
4. Start ./scripts/live.sh and select the requested game in PixelBot. Use
   a dedicated terminal. Leave it running. Verify WDA status on localhost
   port 8100 and confirm that the mirror shows the game. Do not save
   screenshots, print device identifiers or expose ports on the network.
5. Do not click Start or send touches. Tell me how to enable Debug >
   Preview only, inspect one prediction, stop and quit. Report what you
   verified and what still needs my attention.
```

### 1. Prepare the Mac

Use Apple Silicon, macOS 15 or later, Xcode with iOS support, Git and Homebrew.
For the manual 2048 setup, run the following from the repository root.

```sh
brew install uv libusbmuxd
./scripts/setup.sh --laya
open .local/wda/WebDriverAgent.xcodeproj
```

The 2048 setup prepares Python 3.12, downloads Laya and WebDriverAgent,
runs offline inference checks and executes the Python tests. The initial
download needs an internet connection. Dependencies, weights and logs
stay under the ignored `.local/` directory.

To inspect a decision before connecting a phone, run
`./scripts/laya.sh --moves 200 --seed 42`. Compare the final scores and largest
tiles after up to 200 moves per starting position.

For both games, use `./scripts/setup.sh --all` (also the default with no
arguments). If 2048 is already installed, add the second policy with
`./scripts/blockblast.sh`. Models load on first use.

### 2. Connect the phone

1. Connect an unlocked iPhone over USB. Trust the Mac when prompted and
   select the iPhone in Xcode to start pairing. Enable **Settings → Privacy
   & Security → Developer Mode** on the phone and follow the restart prompts.
   Add your Apple account in Xcode settings if your team is missing.
2. In the WebDriverAgent project, select **WebDriverAgentRunner**. Under
   **Signing & Capabilities**, choose your team, automatic signing and a
   unique bundle identifier.
3. Choose the **WebDriverAgentRunner** scheme and the physical iPhone
   as the destination. Choose **Product → Test** (⌘U). Xcode installs
   and starts the test runner on the phone.
   Leave the runner active after Xcode prints `ServerURLHere`.
4. Open a supported game in portrait. For the first preview, use a stable
   Classic board with visible pieces or a light-theme 2048 board.

### 3. Preview a move

```sh
./scripts/live.sh
```

Select **2048** or **Block Blast** in the game picker. For 2048, open
**Debug → Model** to switch between installed policies during a session.
[PixelNet M](docs/PIXELNET.md) is the default when exported locally.
Fresh installs use Laya until the M export is available.

For **Block Blast**, the default is PPO v3. If a local
[PixelNet Blocks PyTorch checkpoint](docs/PIXELNET.md#pixelnet-blocks--local-experiment)
is present at launch, **Debug → Model** also offers PixelNet Blocks.
Switching preserves the current game. A queued drag finishes before the
new policy takes over. **Last decision** identifies the active prediction.
The launcher
does not download the optional Block Blast checkpoint.

Run one launcher at a time. It builds PixelBot, forwards ports 8100 and
9100 over USB and starts the Python service on `127.0.0.1:8766`.

Open **Debug** (⌘D) and enable **Preview only** before pressing **Start**
to inspect one decision without sending a gesture. The panel shows the
reconstructed board, the proposed move and live timings. The mirror stays
clear of gesture overlays.

**Live input is the default for both games.** With Preview only off,
clicking **Start** authorizes continuous gestures on the connected iPhone.
**Stop** or holding **Esc** for one second cancels future
submissions. An input already sent to the phone can still finish. Switching
games disarms input. Quit the app or press Ctrl+C to end the session.

### If the first preview stalls

- **Connection refused or reset** — check that Xcode is still running
  the test. While the launcher is active, run
  `curl -fsS http://127.0.0.1:8100/status` locally. Expect a JSON response.
  Keep the response private because it may contain device details.
- **No mirror** — check the USB cable and port 9100. Run one launcher at
  a time. Stop it with Ctrl+C before retrying.
- **Waiting for a board** — dismiss any overlay yourself, return to the
  selected game and wait for animations to finish. If Debug shows an
  incorrect grid, leave Preview only enabled.

When finished, stop PixelBot, quit the launcher and stop the test in
Xcode (⌘.). Disconnect the phone when the test runner has stopped.

## Inside the repository

| Start here | Responsibility |
| --- | --- |
| [PixelBot.swift](App/PixelBot.swift) | SwiftUI mirror, Debug panel and controls |
| [Run.swift](App/Run.swift) · [MJPEG.swift](App/MJPEG.swift) | Cancellation, fresh frames and verification cadence |
| [LiveAPI.swift](App/LiveAPI.swift) · [live.py](pilot/live.py) | Loopback protocol and session routing |
| [block_vision.py](pilot/block_vision.py) · [block_policy.py](pilot/block_policy.py) | Grid extraction and PPO inference |
| [block_live.py](pilot/block_live.py) · [laya_live.py](pilot/laya_live.py) | Game-specific confirmation and recovery |
| [device.py](pilot/device.py) | Foreground checks and WDA input |

Run `./scripts/check.sh` after setup to exercise the Python suite, Swift
simulation and MJPEG decoder without sending touches. The generated Xcode
project is tracked. After changing [project.yml](project.yml), regenerate it
with `xcodegen generate`. See [Contributing](CONTRIBUTING.md).

## Roadmap

- [ ] **Resume after ads.** Where permitted, wait for a genuine close control
  to become available, confirm it across fresh frames and tap it once.
  Leave ad content, reward buttons and store links untouched. Resume only
  after the game is foregrounded and the board is stable. Pause on ambiguity.
- [ ] **Calibrate on a second iPhone.** Detect the grid and tray bounds,
  then measure placement accuracy across two screen sizes without manual
  changes to the drag offset.
- [ ] **Make performance regressions reproducible.** Replay the same local
  frame sequences before and after each change. Report missed placements,
  false confirmations and median and p95 verification times alongside
  confirmed moves per minute on hardware.

## Limits and credits

The demo targets specific portrait layouts. Low contrast, unfamiliar board
themes, overlays and placement offsets can interrupt play. PixelBot recognizes
one purple results screen and can tap Play after two matching observations.
The current demo pauses on ads and does not handle purchases. Supervise live input and check the
rules of the game you use. Keep the USB tunnels local.

See [Models and third-party terms](docs/MODELS.md) for credits and licensing.
PixelBot supplies the screen reader, gesture translation and verification
loop. The model authors supply the trained policies.
