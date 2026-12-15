# PixelBot engineering notes

[Overview](../README.md) · [PixelNet experiments](PIXELNET.md) · [Setup](SETUP.md)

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

**2048 · Imitation learning.** [Laya-2048](../pilot/laya_probe.py) learned
from games labeled by an expectimax search algorithm. I serialize the 16
tile values as four lines of text. One inference pass ranks four directions.
PixelBot takes the highest-ranked direction, even if it is a poor move.
The [game rules](../pilot/laya_game.py) let me replay the chosen swipe and
check that the observed board contains the expected merges and one new tile.
The reader learns digit templates from verified boards, which helps it
recognize tiles when colors change.

**Block Blast · Reinforcement learning.** The [PPO adapter](../pilot/block_policy.py)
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
the [reader](../pilot/block_vision.py) to locate the upper and lower edges
independently when the first read fails. The corrected reader recovered the
grid and all three tray shapes on **15 of 15 frames from that scene**.
I added a [synthetic regression test](../tests/test_block_live.py) for the
asymmetric shadow.

## Evaluating the agent

### How much does the first move tell us?

In the [2048 probe](../pilot/laya_probe.py), I rotated two starting boards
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
| WDA animation wait | Calls near 3.2 s fell to about 1.25 s in one trial | Disable the extra wait during live play and verify visually |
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

### PixelNet Blocks on the physical phone

I ran a timed client against the local PixelBot service with the SwiftUI
controller stopped. The client read the MJPEG feed, selected PixelNet
Blocks and used the same proposal, commit and verification endpoints.
The 60-second clock started after session creation and included the first
prediction. Training jobs were also running on the Mac.

| Measurement | Result |
| --- | ---: |
| Proposals | 32 |
| Gestures sent | 25 |
| Placements visually confirmed within 60 seconds | **24** |
| Mean inference on confirmed placements | 2.19 ms |
| Mean WDA request on confirmed placements | 882 ms |
| Mean verification on confirmed placements | 870 ms |

An initial attempt ended after 10 confirmations when the timing client
exited on a transient HTTP 409. I restarted the clock for a full run with
fresh observations after rejected proposals. Six proposals failed the
board-change check and one encountered an unstable cell. The last gesture
returned at 46.66 seconds. The reader kept reporting a pending line clear
and never confirmed that placement before timeout.

This single run measures the complete loop, including the stall. The PPO
runs used different boards and a different client. They cannot establish
a speed difference between policies.

### Run the probes and measure a session

After [setup](SETUP.md), run the stream comparison with WDA active
and the live app closed. The policy benchmarks run without a phone.
Review [permissions](MODELS.md) before running the Block Blast installer.

```sh
./scripts/stream.sh --compare
./scripts/laya.sh --moves 200 --seed 42
./scripts/blockblast.sh
```

For a live measurement, start a timer and count only new
`verify` entries with `changed: true` and `stepMS` over 60 seconds in
`.local/logs/blocks.jsonl`. This excludes replay taps and proposed moves.
2048 predictions go to `.local/logs/laya.jsonl` or `.local/logs/pixelnet.jsonl` by model.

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

The [SwiftUI app](../App/PixelBot.swift) keeps the phone mirror clear while
**Debug** (⌘D) shows what the policy sees. In **Preview only**, a developer
can compare the proposed placement or swipe with the real board before
enabling input. Two details mattered on hardware.

- **Where should the finger go?** In Block Blast, the piece floats above
  the finger and travels about 1.5 times as far on the reference phone.
  I [invert that motion](../pilot/block_vision.py) around the pickup point
  and convert the result to iPhone points. Dragging directly to the target
  cell can overshoot it.
- **Is the decision still valid?** The [Mac controller](../App/Run.swift)
  requests a newer frame before dispatch. The [Block Blast session](../pilot/block_live.py)
  rejects frames aged 200 ms or more and expires a drag ticket after one
  second. The [device layer](../pilot/device.py) checks the foreground app.
  Stop cancels future submissions. A gesture already in XCTest can finish.

## Inside the repository

| Start here | Responsibility |
| --- | --- |
| [PixelBot.swift](../App/PixelBot.swift) | SwiftUI mirror, Debug panel and controls |
| [Run.swift](../App/Run.swift) · [MJPEG.swift](../App/MJPEG.swift) | Cancellation, fresh frames and verification cadence |
| [LiveAPI.swift](../App/LiveAPI.swift) · [live.py](../pilot/live.py) | Loopback protocol and session routing |
| [block_vision.py](../pilot/block_vision.py) · [block_policy.py](../pilot/block_policy.py) | Grid extraction and PPO or PixelNet inference |
| [block_live.py](../pilot/block_live.py) · [laya_live.py](../pilot/laya_live.py) | Game-specific confirmation and recovery |
| [device.py](../pilot/device.py) | Foreground checks and WDA input |

Run `./scripts/check.sh` after setup to exercise the Python suite, Swift
simulation and MJPEG decoder without sending touches. The generated Xcode
project is tracked. After changing [project.yml](../project.yml), regenerate it
with `xcodegen generate`. See [Contributing](../CONTRIBUTING.md).
