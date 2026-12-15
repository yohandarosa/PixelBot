"""Loopback transport for local puzzle agents."""

import json
import signal
import subprocess
import sys
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from .tiles import UnreadableBoard
from .stream_benchmark import FPS, QUALITY, ROTATE, SCALE, configure, interrupt, settings_path, temporary_settings


def log_prediction(event, name):
    path = Path(f".local/logs/{name}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, allow_nan=False)
    with path.open("a") as log:
        print(line, file=log)
    print(line, flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            if self.headers.get("Origin") or self.headers.get("Host") != "127.0.0.1:8766":
                raise ValueError("Local app requests only")
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 8_388_608:
                raise ValueError("Invalid payload size")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/start":
                mode = payload.get("mode")
                if mode not in self.server.puzzles:
                    raise ValueError("Select a supported puzzle")
                self.server.live = self.server.puzzles[mode]
            session = self.server.live
            route = {"/start": session.start, "/step": session.observe, "/commit": session.commit, "/verify": session.verify}
            result = route[self.path](**payload)
            if session is self.server.puzzles["blocks"]:
                prepared = result.get("nextStep")
                completed = session.step - 1 if prepared else session.step
                log_prediction(dict(event=self.path[1:], step=completed,
                                    **{k: result[k] for k in ("model", "placement", "readMS", "inferenceMS", "changed", "sent", "reason",
                                                           "wdaMS", "foregroundMS", "windowMS", "actionsMS",
                                                           "verifyMS", "stepMS")
                                       if k in result}), "blocks")
                if prepared:
                    log_prediction(dict(event="step", step=session.step, prepared=True, model=prepared["model"],
                                        placement=prepared["placement"],
                                        inferenceMS=prepared["inferenceMS"]), "blocks")
            data = json.dumps(result).encode()
            status = 200
        except Exception as error:
            status = 409 if isinstance(error, UnreadableBoard) else 400
            print(f"{self.path} failed ({status}): {type(error).__name__}: {error}", flush=True)
            data = str(error).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # Switching games may cancel a request after dispatch. Never replay it.
            self.close_connection = True


def main():
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    with HTTPServer(("127.0.0.1", 8766), Handler) as server:
        path = settings_path()
        name = "PixelBot"
        device = path.split("/")[2]
        print(f"WDA ready. Loading {name} locally…", flush=True)
        from .laya_live import LayaSession, interrupted_board, restored_colors
        from .policies import Policies
        policies = Policies()
        initial = policies.default
        history_name = "pixelnet" if initial != "laya" else "laya"
        print(f"Default 2048 policy: {initial}", flush=True)
        for key, package in policies.paths.items():
            print(f"PixelNet {key.upper()} → {package}", flush=True)

        def record(event):
            if event["model"] in policies.paths:
                event["export"] = str(policies.paths[event["model"]])
            log_prediction(event, "laya" if event["model"] == "laya" else "pixelnet")

        server.live = LayaSession(None, device, record, policies=policies, model=initial)
        from .block_live import BlockSession
        server.puzzles = {"laya": server.live, "blocks": BlockSession(device)}
        from .tile_ocr import calibrated_reader
        server.live.labels.ocr = calibrated_reader(Path(".local/tile-ocr"))
        history = Path(f".local/logs/{history_name}.jsonl")
        server.live.colors.update(restored_colors(history))
        server.live.resume_hint = interrupted_board(history)
        print(f"Restored tile colors: {sorted(server.live.colors)}", flush=True)
        # Block Blast checks the actual placement on fresh frames after dispatch.
        extra = {"animationCoolOffTimeout": 0}
        with temporary_settings(path, extra):
            configure(path, {FPS: 20, SCALE: 50, QUALITY: 50, ROTATE: True, **extra})
            print(f"{name} ready · Balanced · 127.0.0.1:8766", flush=True)
            if len(sys.argv) == 1:
                server.serve_forever()
                return
            flag = f"--default-policy={initial}"
            models = [f"--policy-{key}" for key in policies.paths]
            models.extend(f"--retrained-{key}" for key in sorted(policies.retrained))
            from .block_policy import STUDENT
            if STUDENT.is_file():
                models.append("--policy-pixelnet-blocks")
            app = subprocess.Popen(["open", "-n", "-W", sys.argv[1], "--args", flag, *models])
            server.timeout = 0.25
            while app.poll() is None:
                server.handle_request()
            if app.returncode:
                raise RuntimeError("Could not launch PixelBot")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, HTTPException, RuntimeError) as error:
        sys.exit(f"PixelBot startup failed: {error}")
