"""One policy prediction per verified grid, with opt-in iPhone input."""

import json
import secrets
from dataclasses import asdict
from datetime import datetime, timezone
from time import monotonic

from .digits import Labels
from .device import GameNotForeground, perform, portrait, request
from .geometry import Viewport
from .laya_game import slide
from .laya_probe import CASES, MODEL, predict
from .puzzle import centered_swipe
from .tiles import PALETTE, UnreadableBoard, classify, plausible_shade, play_prompt, read_grid


def interrupted_board(path):
    """Use a previous swipe as a read-only hint, never as a pending action."""
    if not path.is_file():
        return None
    prediction = sent = hint = None
    with path.open("rb") as events:
        for line in events:
            try:
                event = json.loads(line)
                key = event["run"], event["step"]
                if event["event"] == "prediction":
                    prediction = key, event["grid"], event["move"]
                    sent = hint = None
                elif event["event"] == "sent":
                    sent = key
                elif event["event"] == "verified":
                    hint = None
                elif event["event"] == "unsettled" and prediction and key == sent == prediction[0]:
                    expected, _ = slide(prediction[1], prediction[2])
                    if event.get("reason") == "Unexpected high tile" or "grid" in event:
                        hint = expected
            except (TypeError, KeyError, ValueError, IndexError):
                continue
    return hint


def has_one_spawn(expected, grid):
    differences = [(a, b) for old, new in zip(expected, grid)
                   for a, b in zip(old, new) if a != b]
    return differences in ([(0, 2)], [(0, 4)])


def restored_colors(path):
    """Recover confirmed shades only, ignoring incomplete log writes."""
    colors = {}
    if not path.is_file():
        return colors
    with path.open("rb") as events:
        for line in events:
            if b'"calibrated"' not in line:
                continue
            try:
                event = json.loads(line)
                if event.get("event") != "calibrated":
                    continue
                for key, rgb in event["colors"].items():
                    value = int(key)
                    if (value >= 128 and value in PALETTE and isinstance(rgb, list)
                            and len(rgb) == 3 and all(type(c) is int and 0 <= c <= 255 for c in rgb)
                            and plausible_shade(value, rgb)
                            and classify(rgb, {value: rgb}) == value):
                        colors[value] = tuple(rgb)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return colors


def load_agent():
    import laya
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    agent = laya.load(str(MODEL), device=device)
    warmup = predict(agent, CASES["vertical_pair"])
    print(f"Laya · {device} · warm-up {warmup['ms']} ms", flush=True)
    return agent


def score_gain(before, after):
    """Merges preserve mass. Subtract the new tile's contribution to v*log2(v)."""
    old = [v for row in before for v in row]
    new = [v for row in after for v in row]
    spawn = sum(new) - sum(old)
    if spawn not in (2, 4):
        return None

    def potential(values):
        return sum(v * (v.bit_length() - 1) for v in values)

    gain = potential(new) - potential(old + [spawn])
    return gain if gain >= 0 else None


class LayaSession:
    def __init__(self, agent, device, log, *, predictor=predict, policies=None, model="laya"):
        self.policies = policies
        self.model = model
        self.predictor = predictor
        self.labels = Labels()
        self.colors = {}
        self.resume_hint = None
        self.agent, self.device, self.log = agent, device, log
        self.run = self.pending = self.sent = None

    def record(self, event, **fields):
        self.log(dict(time=datetime.now(timezone.utc).isoformat(), run=self.run,
                      step=self.step, event=event, model=self.model, **fields))

    def start(self, armed, mode):
        self.run = self.pending = self.sent = self.expected = None
        if mode != "laya" or type(armed) is not bool:
            raise ValueError("Expected Laya mode")
        if armed:
            info = request(f"/session/{self.device}/wda/activeAppInfo")
            self.bundle = info.get("bundleId")
            if not self.bundle or "2048" not in f"{info.get('name', '')} {self.bundle}":
                raise ValueError("Open 2048 before enabling touches")
        self.waiting_for_game = False
        self.candidate = None
        self.opening = False
        self.step = self.previous = self.score = 0
        self.run = secrets.token_hex(16)
        self.armed = armed
        self.record("start", armed=armed)
        return dict(run=self.run)

    def observe(self, run, current, received, age, model=None):
        try:
            return self._observe(run, current, received, age, model)
        except Exception as error:
            if self.run:
                self.record("step_failed", error=type(error).__name__, reason=str(error))
            raise

    def _observe(self, run, current, received, age, model):
        if not self.run or run != self.run or self.pending or self.sent:
            raise ValueError("Inactive run or unverified swipe")
        if not (received > self.previous and 0 <= age < .2):
            raise ValueError("Stale observation")
        self.previous = received
        start = monotonic()
        image = portrait(current)
        view = Viewport.fit(image.size, portrait=True)
        if self.armed and self.bundle == "com.ketchapp.2048" and play_prompt(image):
            if self.opening:
                raise UnreadableBoard("Waiting for 2048 to open")
            point = (view.left + view.width // 2, view.top + round(view.height * 478 / 640))
            ticket = secrets.token_hex(16)
            self.pending = ticket, [point], view, None, monotonic()
            self.move = "resume"
            return dict(point=point, paths=[[point]], viewport=asdict(view), step=self.step,
                        captureMS=round(age * 1000), inferenceMS=0, resume=True,
                        timestamp=str(received), ticket=ticket)
        grid = None
        if not self.step and self.resume_hint:
            candidates = {}
            try:
                restored = read_grid(image, self.colors, expected=self.resume_hint,
                                     candidates=candidates, labels=self.labels)
            except UnreadableBoard:
                self.candidate = None
            else:
                if has_one_spawn(self.resume_hint, restored):
                    if candidates and not self.confirm_colors(restored, candidates):
                        raise UnreadableBoard("Confirming restored board")
                    grid = restored
            self.resume_hint = None
        if grid is None:
            grid = read_grid(image, self.colors, labels=self.labels)
        if self.expected and self.expected != grid:
            raise UnreadableBoard("Grid changed after verification")
        self.opening = False
        read_ms = round((monotonic() - start) * 1000, 2)
        if self.waiting_for_game:
            info = request(f"/session/{self.device}/wda/activeAppInfo")
            if info.get("bundleId") != self.bundle:
                raise UnreadableBoard("Waiting for 2048 to return")
            self.waiting_for_game = False
            self.record("foreground_restored")
        # A previous swipe must be verified before this observation can select
        # another policy. Keep the same board reader, score and run identity.
        if self.policies is not None:
            key = self.model if model is None else model
            policy = self.policies.get(key)
            self.model = key
            result = policy(grid)
        else:
            result = self.predictor(self.agent, grid)
        self.step += 1
        self.record("prediction", grid=grid, read_ms=read_ms, **result)
        path = centered_swipe(result["move"].title(), view)
        ticket = None
        if self.armed:
            ticket = secrets.token_hex(16)
            self.move = result["move"]
            self.pending = ticket, path, view, grid, monotonic()
        return dict(point=path[-1], paths=[path], viewport=asdict(view), step=self.step,
                    captureMS=round(age * 1000), inferenceMS=result["ms"], model=self.model,
                    grid=grid, probabilities=result["probabilities"], readMS=read_ms,
                    timestamp=str(received), ticket=ticket, finished=not self.armed)

    def commit(self, ticket, current, received, age):
        try:
            return self._commit(ticket, current, received, age)
        except Exception as error:
            if self.run:
                self.record("commit_failed", error=type(error).__name__, reason=str(error))
            raise

    def _commit(self, ticket, current, received, age):
        pending, self.pending = self.pending, None
        if not pending or pending[0] != ticket or monotonic() - pending[-1] > 1:
            raise ValueError("Expired swipe")
        _, path, view, grid, _ = pending
        self.expected = grid
        image = portrait(current)
        if (not (received > self.previous and 0 <= age < .2)
                or Viewport.fit(image.size, portrait=True) != view):
            raise ValueError("Grid changed or stalled. No swipe sent.")
        if grid is None:
            if not self.armed or self.opening or not play_prompt(image):
                raise UnreadableBoard("Rechecking 2048 before resuming")
        elif read_grid(image, self.colors, labels=self.labels) != grid:
            raise ValueError("Grid changed or stalled. No swipe sent.")
        self.previous = received
        start = monotonic()
        self.record("dispatch", move=self.move)
        try:
            perform([path[::2]], self.device, view, portrait=True, bundle=self.bundle)
        except GameNotForeground as error:
            # Only a pre-dispatch failure is safe to retry with a new ticket.
            self.waiting_for_game = True
            self.record("foreground_lost")
            raise UnreadableBoard("Waiting for 2048 to return") from error
        self.opening = grid is None
        self.sent = grid
        self.expected = None
        self.record("resume_sent" if self.opening else "sent", wda_ms=round((monotonic() - start) * 1000, 2))
        return {"sent": True}

    def verify(self, run, current, received):
        if not self.run or run != self.run or not self.sent or not received > self.previous:
            raise ValueError("No matching swipe")
        self.previous = received
        try:
            # Replay only the move already sent, never use simulation to select one.
            expected, _ = slide(self.sent, self.move)
            candidates = {}
            samples = []
            grid = read_grid(portrait(current), self.colors, expected=expected, candidates=candidates,
                             labels=self.labels, samples=samples)
        except UnreadableBoard as error:
            self.candidate = None
            self.record("unsettled", reason=str(error))
            return {"changed": False}
        gain = score_gain(self.sent, grid)
        if gain is None or expected == self.sent or not has_one_spawn(expected, grid):
            self.candidate = None
            self.record("unsettled", grid=grid)
            return {"changed": False}
        if candidates and not self.confirm_colors(grid, candidates):
            return {"changed": False}
        self.candidate = None
        self.labels.learn(samples)
        self.score += gain
        self.sent = None
        self.expected = grid
        self.record("verified", grid=grid, gain=gain, score_gained=self.score, labels=sorted(self.labels.references))
        return dict(changed=True, scoreGained=self.score, grid=grid)


    def confirm_colors(self, grid, candidates):
        if self.candidate != (grid, candidates):
            self.candidate = grid, candidates
            self.record("calibrating", colors=candidates)
            return False
        self.colors.update(candidates)
        self.record("calibrated", colors=candidates)
        self.candidate = None
        return True
