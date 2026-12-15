"""One model-selected drag per verified Block Blast Classic board."""

import os
import secrets
from dataclasses import asdict
from time import monotonic

from .block_policy import BlockPolicy, PixelNetBlocks
from .block_vision import read_board, replay_button
from .device import GameNotForeground, perform, portrait, request
from .tiles import UnreadableBoard
from .geometry import Viewport

BUNDLE = "com.blockpuzzle.us.ios"


class BlockSession:
    def __init__(self, device, model=None):
        self.device = device
        self.teacher = self.model = model
        self.student = None
        self.policy = "ppo"
        self.run = None
        self.pending = self.sent = None

    def require_foreground(self):
        info = request(f"/session/{self.device}/wda/activeAppInfo")
        if info.get("bundleId") != BUNDLE:
            state = "different app" if info.get("bundleId") else "no app identified"
            raise UnreadableBoard(f"Waiting for Block Blast ({state})")

    def start(self, armed, mode):
        self.run = self.pending = self.sent = self.expected = None
        if mode != "blocks" or type(armed) is not bool:
            raise ValueError("Select Block Blast")
        self.plan = None
        self.waiting_for_game = False
        self.refilled = False
        self.candidate = None
        if armed:
            self.require_foreground()
        if self.teacher is None:
            self.teacher = self.model = BlockPolicy()
        self.lift = float(os.getenv("PIXELBOT_BLOCK_LIFT", "2.25"))
        if not 0 <= self.lift <= 3:
            raise ValueError("Drag lift must be between zero and three cells")
        self.run = secrets.token_hex(16)
        self.armed = armed
        self.combo = self.step = self.previous = 0
        return {"run": self.run}

    def stable_tray(self, board, received):
        """A new hand scales into place. Require two separated, matching reads."""
        if self.candidate is None or not self.candidate[0].agrees_with(board):
            self.candidate = board, received
            return False
        return received - self.candidate[1] >= .12

    def select_policy(self, key):
        if key is None or key == self.policy:
            return
        if key not in ("ppo", "pixelnet-blocks"):
            raise ValueError("Unknown Block Blast model")
        if key == "pixelnet-blocks" and self.student is None:
            self.student = PixelNetBlocks(self.teacher)
        self.model = self.teacher if key == "ppo" else self.student
        self.policy = key
        self.plan = None

    def observe(self, run, current, received, age, model=None):
        if not self.run or run != self.run or self.pending or self.sent:
            raise ValueError("Inactive run or unverified drag")
        if not (received > self.previous and 0 <= age < .2):
            raise ValueError("Stale board")
        self.previous = received
        if self.waiting_for_game:
            self.require_foreground()
        self.select_policy(model)
        start = self.step_started = monotonic()
        image = portrait(current)
        view = Viewport.fit(image.size, portrait=True)
        try:
            board = read_board(image)
        except UnreadableBoard:
            self.candidate = None
            button = replay_button(image)
            if not button:
                raise
            x, y = button
            point = [view.left + round(x*(view.width-1)), view.top + round(y*(view.height-1))]
            ticket = secrets.token_hex(16) if self.armed else None
            if ticket:
                self.pending = ticket, [point], view, None, None, monotonic()
            return dict(point=point, paths=[[point]], viewport=asdict(view), step=self.step,
                        captureMS=round(age*1000), inferenceMS=0, timestamp=str(received),
                        ticket=ticket, finished=not self.armed, reason="play_again")
        if self.expected and board.grid != self.expected[0]:
            self.candidate = None
            raise UnreadableBoard("Board changed after verification")
        if self.expected and board.pieces != self.expected[1]:
            if not self.refilled or not all(board.pieces):
                self.candidate = None
                raise UnreadableBoard("Waiting for the verified tray")
            if not self.stable_tray(board, received):
                raise UnreadableBoard("Confirming new tray shapes")
            self.expected = board.grid, board.pieces
        self.candidate = None
        self.waiting_for_game = False
        ready = monotonic()
        move = self.model.choose(board.grid, board.pieces, self.combo)
        ms = (monotonic()-ready)*1000
        return self.proposal(board, move, view, received, age, ms, (ready-start)*1000)

    def proposal(self, board, move, view, received, age, ms, read_ms):
        path = board.path(move, view, self.lift)
        cells = [[move["row"]+r, move["col"]+c] for r, c in board.pieces[move["slot"]]]
        self.step += 1
        ticket = None
        if self.armed:
            ticket = secrets.token_hex(16)
            self.pending = ticket, path, view, board, move, monotonic()
        placement = {key: move[key] for key in ("slot", "row", "col", "lines")}
        return dict(point=path[-1], paths=[path], viewport=asdict(view), step=self.step,
                    grid=board.grid, placement=dict(**placement, cells=cells),
                    captureMS=round(age*1000), model=self.policy, inferenceMS=round(ms, 3), readMS=read_ms,
                    timestamp=str(received), ticket=ticket, finished=not self.armed)

    def commit(self, ticket, current, received, age):
        pending, self.pending = self.pending, None
        if not pending or pending[0] != ticket or monotonic()-pending[-1] > 1:
            raise ValueError("Expired drag")
        _, path, view, board, move, _ = pending
        image = portrait(current)
        if not (received > self.previous and 0 <= age < .2) or Viewport.fit(image.size, portrait=True) != view:
            raise UnreadableBoard("Stale gesture frame")
        if board is None:
            if not replay_button(image):
                raise UnreadableBoard("Play button disappeared")
        else:
            self.expected = board.grid, board.pieces
            if not board.agrees_with(read_board(image)):
                raise UnreadableBoard("Board changed before drag")
        self.previous = received
        try:
            timing = {}
            if board is not None and os.getenv("PIXELBOT_BLOCK_SLOW") != "1":
                # The Classic path is linear. XCTest interpolates between endpoints.
                path = [path[0], path[-1]]
                timing = dict(pickup_ms=80, segment_ms=200, release_ms=140,
                              native=os.getenv("PIXELBOT_BLOCK_NATIVE") == "1")
            elif board is not None:
                timing = dict(pickup_ms=80, release_ms=230)
            started = monotonic()
            metrics = perform([path], self.device, view, portrait=True, bundle=BUNDLE, **timing)
        except GameNotForeground as error:
            # The foreground check runs before WDA receives any touch.
            self.waiting_for_game = True
            raise UnreadableBoard("Waiting for Block Blast before drag") from error
        self.candidate = None
        self.plan = None
        self.sent = board, move
        self.sent_at = monotonic()
        return {**metrics, "sent": True, "wdaMS": round((self.sent_at-started)*1000, 1)}

    def anticipate(self, grid, pieces, combo):
        """Cache a policy decision only. A prediction never authorizes input."""
        if self.plan is not None or not any(pieces):
            return
        started = monotonic()
        try:
            choice = self.model.choose(grid, pieces, combo)
        except ValueError:
            # There may be no legal placement. Keep verifying the previous move.
            choice = None
        self.plan = (grid, pieces, combo), choice, (monotonic()-started)*1000

    def verify(self, run, current, received, lookahead=False, model=None):
        if not self.sent or run != self.run or received <= self.previous:
            raise ValueError("No matching drag")
        self.previous = received
        before, move = self.sent
        planning = lookahead is True and self.armed and before is not None
        if planning:
            self.select_policy(model)
        if before is not None:
            remaining = list(before.pieces)
            remaining[move["slot"]] = ()
            expected_grid = tuple(map(tuple, move["grid"]))
            if planning:
                self.anticipate(expected_grid, tuple(remaining), move["combo"])
        try:
            image = portrait(current)
            board = read_board(image)
        except UnreadableBoard as error:
            self.candidate = None
            if self.sent[0] is not None and replay_button(image):
                self.sent = self.expected = self.plan = None
                return {"changed": True, "reason": "results_screen"}
            return {"changed": False, "unsettled": True, "reason": str(error)}
        if before is None:
            if not all(board.pieces) or not self.stable_tray(board, received):
                return {"changed": False, "unsettled": True, "reason": "waiting_for_new_game"}
            self.combo = 0
            self.refilled = True
            self.expected = board.grid, board.pieces
            self.candidate = self.sent = None
            return {"changed": True, "grid": board.grid, "reason": "new_game"}
        tray_ok = tuple(remaining) == board.pieces if any(remaining) else all(board.pieces)
        if not tray_ok or board.grid != expected_grid:
            self.candidate = None
            return {"changed": False, "reason": "tray mismatch" if not tray_ok else "grid mismatch"}
        if planning and not any(remaining):
            self.anticipate(board.grid, board.pieces, move["combo"])
        if not any(remaining) and not self.stable_tray(board, received):
            return {"changed": False, "unsettled": True, "reason": "confirming new tray"}
        self.refilled = not any(remaining)
        self.candidate = None
        self.combo = move["combo"]
        self.expected = board.grid, board.pieces
        self.sent = None
        now = monotonic()
        result = {"changed": True, "grid": board.grid,
                "verifyMS": round((now-self.sent_at)*1000, 1),
                "stepMS": round((now-self.step_started)*1000, 1)}

        plan, self.plan = self.plan, None
        if planning and plan and plan[0] == (*self.expected, self.combo) and plan[1] is not None:
            self.step_started = now
            view = Viewport.fit(image.size, portrait=True)
            result["nextStep"] = self.proposal(board, plan[1], view, received, 0, plan[2], 0)
        return result
