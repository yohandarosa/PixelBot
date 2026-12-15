<div align="center">
  <img src="App/Assets.xcassets/Robot.imageset/robot.png" width="104" alt="PixelBot, a white robot with a tilted black visor and a red joystick">
  <h1>PixelBot</h1>
  <p><strong>A Mac watches a real iPhone, chooses a move and plays it over USB.</strong></p>
  <p>SwiftUI · Python · Local inference · WebDriverAgent</p>
  <p><a href="#one-move-up-close">How it works</a> · <a href="docs/MODELS.md">Models &amp; licenses</a> · <a href="#run-it-locally">Quick start</a> · <a href="#set-up-with-a-coding-agent">Agent setup</a> · <a href="#what-made-it-faster">Benchmarks</a> · <a href="#inside-the-repository">Code map</a></p>
</div>

**29 confirmed placements in 60 seconds** on a physical iPhone playing Block Blast.
The model took about a millisecond to choose a move. So why did playing it take
about two seconds?

A puzzle simulator can hand an agent the exact board after every move.
An iPhone shows an animation. Blocks flash, rows disappear, new pieces grow
into place, and sometimes the entire color scheme changes. Sending the next
gesture too early can pick up the wrong piece.

I built PixelBot to find out how far two small, specialized agents could
get with screen pixels as their only source of game state. The Mac handles
vision and inference locally. The phone runs the game and a signed test
runner. This is a developer demo for macOS 15+, with no App Store release planned.

> **Educational use.** I built PixelBot as a strictly non-commercial experiment
> to learn how agents observe, decide and recover from mistakes. I earn no
> money from it. Please keep experiments out of competitive play, leaderboards
> and reward systems. Use live input only where automation is allowed.
> Educational intent alone grants no permission to automate a game.

## Why hyper-casual games?

In a hyper-casual puzzle, you can often explain a move in one sentence.
Drag a piece into a gap. Swipe two matching tiles together. The interesting
engineering question is how a machine knows when the screen is ready for
the next move. A line clear, a new theme or a full-screen ad can each
change thousands of pixels. Only some of those changes mean the move worked.

### What I built

I built the **agent harness** with Astra as my coding assistant. The harness
is the software around the trained policies. It turns video frames into
observations, asks a policy for a move, translates that move into a touch
and checks what happened on the phone. It also handles cancellation,
recovery and timing. The SwiftUI dashboard makes that loop visible.

You can see the boundary in the [Block Blast session](pilot/block_live.py).
The [policy adapter](pilot/block_policy.py) returns a piece, an anchor and
an expected grid. The harness decides whether that proposal is still safe
to send and whether the next frame confirms it.

## One move up close

Imagine dragging the last piece in the tray into a gap that completes a row.
The game accepts the move and starts a celebration. For a moment every cell
looks occupied. What should the agent do?

```mermaid
flowchart LR
    A["iPhone screen"] -->|MJPEG| B["Read grid and pieces"]
    B --> C["Local policy"]
    C --> D["Check fresh frame"]
    D -->|Same board| E["Send one gesture"]
    D -->|Changed| B
    E --> F["Verify result"]
    F -->|Confirmed| B
    F -->|Animating| F
```

1. **Read the scene.** The Mac converts the latest frame into an 8 × 8 grid
   and up to three piece shapes. On a settled board every row and column
   has at least one gap. That constraint helps identify the empty surface
   even when the game switches from navy to lilac.
2. **Choose a placement.** The PPO actor scores legal combinations of piece
   and position. The Debug panel highlights its choice in mint. The line
   count is a prediction until the iPhone shows the result.
3. **Translate the move.** A piece floats above the finger and travels
   farther than the finger does. PixelBot compensates for that offset,
   maps the path into iPhone points and checks a newer frame before sending
   one drag. A stale board invalidates the single-use ticket.
4. **Wait for evidence.** The grid must match the predicted result. On a
   refill, two matching observations at least 120 ms apart must confirm the
   new tray. PixelBot can prepare a move during the animation. It discards
   that choice if the grid, pieces or combo differ.

The same loop drives two games. Each policy chooses its own moves. The
surrounding code reads pixels, checks state transitions and executes input.

| Game | What the model sees | What it chooses | What confirms the move |
| --- | --- | --- | --- |
| Block Blast Classic | Occupancy, tray shapes and combo estimate | Piece and anchor cell | Expected grid and remaining pieces |
| 2048 | A 4 × 4 grid of tile values | One of four directions | Expected slide and merges plus one new tile |

For 2048, the reader combines a color palette with digit masks learned
from verified boards. Apple Vision can help identify unfamiliar tiles.
If its time budget expires, the other readers keep working. The score
counter estimates points gained during the current run.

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
4. Start ./scripts/live.sh --laya or ./scripts/live.sh --blockblast in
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
`./scripts/laya.sh --moves 200 --seed 42`. Watch how the largest tile
changes over 200 simulated moves.

For both games, use `./scripts/setup.sh --all` (also the default with no
arguments). If 2048 is already installed, add the second policy with
`./scripts/blockblast.sh`. Both live modes initialize Laya for the selector.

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
./scripts/live.sh --laya
# With permission, launch Block Blast and install any missing assets
./scripts/live.sh --blockblast
```

Without a flag the launcher defaults to Block Blast. Run one launcher at a time. It builds PixelBot, forwards ports 8100 and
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

## What made it faster

I measured the time from choosing a move to seeing it confirmed. A successful
HTTP response alone says nothing about whether the piece landed correctly.

| Experiment | Observation | Decision |
| --- | --- | --- |
| Three 15-second stream profiles | 18.5 FPS with a 77 ms worst gap versus 20 FPS with a 228 ms gap | Request 20 FPS, 50% scale and 50% JPEG quality |
| WDA animation wait | Calls near 3.2 s fell to about 1.25 s in one trial | Disable the extra wait for the Block Blast launcher and verify visually |
| Two drag transports | Median 910 ms for W3C and 975 ms for native, with 10/10 placements confirmed for each | Keep W3C as the default |
| Fresh-frame verification | Mean confirmation fell from 1,144 to 1,033 ms on 17 recordings | Consume new frames immediately during ordinary animations |
| Preparing the next move early | On the same recordings, the next drag was ready 124 ms earlier on average | Reuse the proposal only after verification |

### Where did the time go?

In the first live run below, a confirmed placement took about **2.07 seconds**
on average (60 seconds divided by 29 placements). About **0.91 seconds**
went to the device call and **0.66 seconds** to visual confirmation.
The remaining time includes work between moves. With inference around
1 ms, even eliminating it entirely would barely change the pace.

Two optimizations targeted those delays. I replaced an extra wait in the
device driver with a check of the actual board, then prepared the next
proposal while the screen was still settling. Only a matching observation
lets the harness reuse that work.

### Did the faster replay improve live play?

| 60-second run | Confirmed placements | Mean WDA time | Mean visual confirmation |
| --- | ---: | ---: | ---: |
| Before lookahead | 29 | 913 ms | 662 ms |
| With lookahead | 29 | 915 ms | 896 ms |

**Throughput stayed flat.** The second run prepared 28 of 31 proposals
early, but spent more time waiting for the board to settle. The live trials
used different boards. The replay comparison used identical recorded frames,
local inference and mocked touch dispatch. An additional recording ended on
an ad. Neither replay path authorized a gesture on that screen.

### Reproduce the measurements

```sh
./scripts/stream.sh --compare
./scripts/laya.sh --moves 200 --seed 42
./scripts/blockblast.sh
```

Run the stream comparison with WDA active and the live app closed. The
policy benchmarks run without a phone. To measure live throughput, count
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
- Launching with `--blockblast` disables the WDA animation wait until the
  launcher exits, including game switches. Normal exit and Ctrl+C restore
  the original settings.

</details>

## Inside the repository

| Start here | Responsibility |
| --- | --- |
| [PixelBot.swift](App/PixelBot.swift) | SwiftUI mirror, placement overlay and controls |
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
