"""Loopback-only WebDriverAgent transport. Never retry a touch automatically."""

import json
from math import hypot
from base64 import b64decode
from io import BytesIO
from time import monotonic
from urllib.request import Request, urlopen

from PIL import Image

from .geometry import Viewport


def portrait(encoded):
    with Image.open(BytesIO(b64decode(encoded, validate=True))) as raw:
        if raw.format != "JPEG" or not 0 < raw.width < raw.height <= 4096:
            raise ValueError("Expected a portrait JPEG")
        image = raw.convert("RGB")
    image.thumbnail((720, 1280), Image.Resampling.LANCZOS)
    return image


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request("http://127.0.0.1:8100" + path, data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=8) as response:
        result = json.load(response)["value"]
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(result["error"])
    return result


class GameNotForeground(RuntimeError):
    """Raised before any touch is submitted to WebDriverAgent."""


def perform(paths, session, viewport, *, bundle, portrait=False,
            pickup_ms=0, release_ms=50, segment_ms=33, native=False):
    """Submit the selected gesture in one WDA call."""
    prefix = f"/session/{session}"
    started = monotonic()
    info = request(prefix + "/wda/activeAppInfo")
    if not bundle or info["bundleId"] != bundle:
        raise GameNotForeground("The selected game must be in the foreground")
    foreground = monotonic()
    size = request(prefix + "/window/size")
    sized = monotonic()
    w, h = size["width"], size["height"]
    current = Viewport.fit((w, h), portrait=portrait)
    view = viewport or current
    if abs(current.width - view.width) > 2 or abs(current.height - view.height) > 2:
        raise ValueError("Window aspect changed after capture")
    if native:
        if len(paths) != 1 or len(paths[0]) != 2 or segment_ms <= 0:
            raise ValueError("Native drag requires one linear movement")
        (x, y), (u, v) = (view.project(point, (w, h)) for point in paths[0])
        distance = hypot(u-x, v-y)
        if not distance:
            raise ValueError("Empty native drag")
        route = "/wda/pressAndDragWithVelocity"
        payload = dict(fromX=x, fromY=y, toX=u, toY=v, pressDuration=pickup_ms/1000,
                       holdDuration=release_ms/1000, velocity=distance*1000/segment_ms)
    else:
        route = "/actions"
        payload = {"actions": _sources(paths, view, (w, h), pickup_ms, release_ms, segment_ms)}
    dispatched = monotonic()
    request(prefix + route, payload)
    return dict(foregroundMS=round((foreground-started)*1000, 1),
                windowMS=round((sized-foreground)*1000, 1),
                actionsMS=round((monotonic()-dispatched)*1000, 1))


def _sources(paths, view, size, pickup_ms, release_ms, segment_ms):
    events = []
    for path in paths:
        if events:
            events.append(dict(type="pause", duration=65))
        for tick, point in enumerate(path):
            x, y = view.project(point, size)
            events.append(dict(type="pointerMove", origin="viewport", x=x, y=y,
                               duration=0 if not tick else segment_ms))
            if not tick:
                events.append(dict(type="pointerDown", button=0))
                if pickup_ms:
                    events.append(dict(type="pause", duration=pickup_ms))
        events.extend([dict(type="pause", duration=release_ms), dict(type="pointerUp", button=0)])
    return [dict(type="pointer", id="finger0", parameters={"pointerType": "touch"}, actions=events)]
