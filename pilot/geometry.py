"""One aspect-fit transform shared by the model, HUD and touch executor."""

from dataclasses import dataclass

Point = tuple[int, int]


@dataclass(frozen=True)
class Viewport:
    left: int
    top: int
    width: int
    height: int

    @classmethod
    def fit(cls, size: Point, *, portrait=False):
        w, h = size
        if portrait:
            if not h > w > 0:
                raise ValueError("Rotate the phone to portrait")
        elif not w > h > 0:
            raise ValueError("Rotate the phone to landscape")
        scale = min(1280 / w, 720 / h)
        width, height = round(w * scale), round(h * scale)
        if min(width, height) < 2:
            raise ValueError("Invalid screen aspect ratio")
        return cls((1280 - width) // 2, (720 - height) // 2, width, height)

    def project(self, point: Point, window: Point) -> Point:
        """Map visible pixel endpoints to inclusive WDA point bounds."""
        x, y = point[0] - self.left, point[1] - self.top
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("Gesture enters letterbox padding")
        w, h = window
        return round(x * (w - 1) / (self.width - 1)), round(y * (h - 1) / (self.height - 1))
