# Run PixelBot on a real iPhone

**Just want to see the interface?** Open [PixelBot.xcodeproj](../PixelBot.xcodeproj)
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
  [upstream permissions](MODELS.md) before choosing this option.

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
[PixelNet M](PIXELNET.md) is the default when exported locally.
Debug shows **PixelNet M v2** for the retrained export and **PixelNet M v1**
when only the original is available.
Fresh installs use Laya until the M export is available.

For **Block Blast**, the default is PPO v3. If a local
[PixelNet Blocks PyTorch checkpoint](PIXELNET.md#pixelnet-blocks--local-experiment)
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
