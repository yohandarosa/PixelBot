"""Optional, latency-gated local Vision reader for unseen 2048 labels."""

import atexit
import base64
import io
import select
import subprocess
from time import monotonic

from PIL import Image, ImageDraw, ImageFont, ImageOps

VALUES = {str(2**i).encode(): 2**i for i in range(1, 12)}
BUDGET = .040


class VisionReader:
    def __init__(self, executable):
        self.disabled = False
        self.worker = subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        atexit.register(self.close)

    def close(self):
        self.disabled = True
        if self.worker.poll() is None:
            self.worker.kill()
        self.worker.wait()
        self.worker.stdin.close()
        self.worker.stdout.close()

    def read(self, tile, timeout=BUDGET):
        data = io.BytesIO()
        tile.save(data, format="PNG")
        self.worker.stdin.write(base64.b64encode(data.getvalue()) + b"\n")
        self.worker.stdin.flush()
        if not select.select([self.worker.stdout], [], [], timeout)[0]:
            raise TimeoutError("Vision exceeded its time budget")
        reply = self.worker.stdout.readline().strip()
        if reply in (b"", b"error"):
            raise OSError("Vision unavailable")
        return VALUES.get(reply)

    def __call__(self, image, x, y, background):
        if self.disabled or self.worker.poll() is not None:
            return None
        start = monotonic()
        w, h = image.size
        crop = image.crop((round((x-54)*w/590), round((y-35)*h/1280),
                           round((x+54)*w/590), round((y+35)*h/1280))).convert("L")
        crop = ImageOps.autocontrast(crop)
        if background[2] < 180:
            crop = ImageOps.invert(crop)
        try:
            value = self.read(crop.resize((324, 210)))
        except OSError as error:
            self.close()
            print(f"Vision disabled: {error}", flush=True)
            return None
        print(f"Vision tile={value} latency_ms={(monotonic()-start)*1000:.1f}", flush=True)
        return value


def calibrated_reader(path):
    """Warm up before play and reject slow or incorrect synthetic probes."""
    if not path.is_file():
        return None
    reader = None
    try:
        reader = VisionReader(path)
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 100, 1)
        for i, value in enumerate((512, 1024, 2048, 512)):
            tile = Image.new("L", (324, 210), 255)
            ImageDraw.Draw(tile).text((162, 105), str(value), font=font, anchor="mm", fill=0)
            start = monotonic()
            if reader.read(tile, BUDGET if i else 3) != value:
                raise OSError("OCR probe mismatch")
            print(f"Vision probe {value}: {(monotonic()-start)*1000:.1f} ms", flush=True)
        return reader
    except OSError as error:
        if reader:
            reader.close()
        print(f"Vision disabled: {error}. Using the existing reader.", flush=True)
        return None
