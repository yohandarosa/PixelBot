"""Compare WDA stream profiles without launching a model or sending input."""

import json
import signal
import subprocess
import sys
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from time import monotonic, sleep
from urllib.request import urlopen

from .device import request

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / ".local/stream-comparison.json"
PROFILES = (("Baseline", 10, 100, 25), ("Balanced", 20, 50, 50), ("Fast", 30, 50, 30))
FPS = "mjpegServerFramerate"
SCALE = "mjpegScalingFactor"
QUALITY = "mjpegServerScreenshotQuality"
ROTATE = "mjpegFixOrientation"
KEYS = (FPS, SCALE, QUALITY, ROTATE)


def read_status():
    # WDA returns the active session ID outside the value envelope on /status.
    with urlopen("http://127.0.0.1:8100/status", timeout=5) as response:
        status = json.load(response)
    if not isinstance(status, dict) or status.get("value", {}).get("ready") is not True:
        raise ConnectionError("WDA is not ready")
    return status


def settings_path(timeout=45):
    # Retry only a read. Never replay a session creation or device input.
    deadline = monotonic() + timeout
    warned = False
    while True:
        try:
            status = read_status()
            break
        except (OSError, HTTPException, ValueError) as error:
            if monotonic() >= deadline:
                raise RuntimeError(
                    "WDA unavailable on port 8100. Run WebDriverAgentRunner with Cmd-U "
                    "on the unlocked phone and check the USB tunnel."
                ) from error
            if not warned:
                print("Waiting for WDA on port 8100. Press Cmd-U in Xcode to start WebDriverAgentRunner.",
                      flush=True)
                warned = True
            sleep(1)
    session = status.get("sessionId")
    if not session:
        session = request("/session", {"capabilities": {"alwaysMatch": {}}})["sessionId"]
    return f"/session/{session}/appium/settings"


def configure(path, values):
    actual = request(path, {"settings": values})
    if any(actual.get(key) != value for key, value in values.items()):
        raise RuntimeError(f"WDA did not confirm the requested settings: {values}")


@contextmanager
def temporary_settings(path, extra_keys=()):
    current = request(path)
    original = {key: current[key] for key in (*KEYS, *extra_keys)}
    try:
        yield original
    finally:
        try:
            configure(path, original)
        except Exception as error:
            raise RuntimeError(f"Could not restore WDA settings: {original}") from error
        print("Original WDA settings restored.", flush=True)


def measure():
    output = subprocess.check_output([ROOT / ".local/StreamProbe"], text=True, timeout=35)
    return json.loads(output)


def compare(path, report=REPORT):
    results = []
    with temporary_settings(path) as original:
        for name, fps, scale, quality in PROFILES:
            settings = {FPS: fps, SCALE: scale, QUALITY: quality, ROTATE: True}
            print(f"\n{name}: {fps} FPS, {scale}% scale, {quality}% quality", flush=True)
            configure(path, settings)
            data = measure()
            landscape = data["width"] > data["height"]
            results.append(dict(name=name, settings=settings, landscape=landscape, metrics=data))
            report.write_text(json.dumps(dict(original=original, profiles=results), indent=2) + "\n")
            if not landscape:
                print("Warning: still portrait after WDA orientation correction.", file=sys.stderr)
    return results


def summary(results):
    print("\nProfile      Size        FPS    Gap p95    Gap max    Decode p50   Decoded / received")
    for result in results:
        m = result["metrics"]
        size = f"{m['width']}x{m['height']}"
        gap = m["arrivalGapMS"]
        print(f"{result['name']:<12} {size:<10} {m['receivedFPS']:5.1f} "
              f"{gap['p95']:8.1f}ms {gap['maximum']:8.1f}ms "
              f"{m['decodeMS']['median']:9.1f}ms    {m['decoded']} / {m['received']}")


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        summary(compare(settings_path()))
        print(f"Report: {REPORT}")
    except KeyboardInterrupt:
        sys.exit("Benchmark stopped.")
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"Benchmark failed: {error}. Check WDA and USB ports 8100 and 9100.")
