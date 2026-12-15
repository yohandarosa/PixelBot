"""Read the light 2048 theme from the calibrated iPhone portrait layout."""

from math import dist
from statistics import median

from .digits import label

# Empty and 2 sampled on device. Higher values use the classic palette.
PALETTE = {
    0: (204, 192, 180), 2: (238, 228, 217), 4: (237, 224, 200),
    8: (242, 177, 121), 16: (245, 149, 99), 32: (246, 124, 95),
    64: (246, 94, 59), 128: (237, 207, 114), 256: (237, 204, 97),
    512: (237, 200, 80), 1024: (237, 197, 63), 2048: (237, 194, 46),
}


class UnreadableBoard(ValueError):
    """No action should be taken on this frame."""


# Stable shades observed after merges on the reference iPhone.
DEVICE_COLORS = {16: (235, 142, 83), 64: (233, 89, 55)}


def plausible_shade(value, rgb):
    """High tiles share a gold ramp that varies across iOS themes."""
    if value not in PALETTE or value < 128:
        return False
    r, g, b = rgb
    return dist(rgb, PALETTE[value]) <= 30 or (
        value >= 512 and 215 <= r <= 255 and 170 <= g <= 225 and 0 <= b <= 100
        and r > g and dist(rgb, PALETTE[value]) <= 65
    )


def classify(rgb, learned=None):
    # Compare distinct tile values so two shades of one tile never compete.
    distances = {value: dist(rgb, color) for value, color in PALETTE.items()}
    for value, color in DEVICE_COLORS.items():
        distances[value] = min(distances[value], dist(rgb, color))
    if learned:
        # A confirmed device shade can coincide with a different stock shade.
        close = [value for value, color in learned.items() if dist(rgb, color) <= 6]
        if len(close) == 1:
            return close[0]
        for value, color in learned.items():
            distances[value] = min(distances[value], dist(rgb, color))
    first, second = sorted((d, value) for value, d in distances.items())[:2]
    if first[0] > 14 or second[0] - first[0] < 4:
        raise UnreadableBoard(f"Unrecognized tile color {rgb}")
    return first[1]


def play_prompt(image):
    """Match the miniature, selected Home tab and centered play caption."""
    w, h = image.size
    if abs(w / h - 590 / 1280) > .012:
        return False

    def sample(x, y):
        return image.getpixel((round(x*w/590), round(y*h/1280)))[:3]

    if not all(dist(sample(x, y), (187, 174, 160)) < 22
               for x, y in ((102, 560), (488, 560), (295, 421), (295, 802))):
        return False
    if dist(sample(295, 1000), (238, 228, 217)) > 22:
        return False
    r, g, b = sample(255, 1180)
    if not (r > g + 45 and g > b + 35):
        return False
    caption = image.crop((round(.19*w), round(.735*h), round(.81*w), round(.76*h)))
    dark = sum(caption.convert("L").histogram()[:171])
    return .1 < dark / (caption.width * caption.height) < .55


def read_grid(image, learned=None, *, expected=None, candidates=None, labels=None, samples=None):
    """Sample four patches away from text, scale from the 590 x 1280 reference."""
    w, h = image.size
    if abs(w / h - 590 / 1280) > .012:
        raise UnreadableBoard("Unexpected screen ratio")
    pixel = image.load()

    def sample(x, y):
        return pixel[round(x*w/590), round(y*h/1280)][:3]

    for x in (24, 159, 295, 430, 565):
        if dist(sample(x, 678), (187, 174, 160)) > 16:
            # The home screen shows a smaller board above the play prompt.
            if all(dist(sample(px, py), (187, 174, 160)) < 18
                   for px, py in ((102, 560), (488, 560), (295, 421), (295, 802))) and (
                    dist(sample(295, 1000), (238, 228, 217)) < 18):
                raise UnreadableBoard("Tap to play on your iPhone to resume 2048")
            raise UnreadableBoard("Open the full-size 2048 board in light mode")

    # Spend at most one Vision request per frame, even on a full board.
    vision = labels is not None and labels.ocr is not None and labels.ocr.disabled is False
    reader = labels.ocr if vision else None

    def cell(r, c):
        nonlocal reader
        x, y = 92 + c*135.5, 478 + r*135.5
        colors = [sample(x+dx, y+dy) for dx in (-38, 38) for dy in (-41, 41)]
        rgb = tuple(round(median(channel)) for channel in zip(*colors))
        if any(dist(color, rgb) > 16 for color in colors):
            raise UnreadableBoard("Tile in motion or obscured")
        mask = label(image, x, y, rgb) if labels is not None else None
        matched = labels.match(mask) if labels is not None else None
        target = expected[r][c] if expected else 0
        if reader and mask is not None and matched is None:
            try:
                guess = classify(rgb, learned)
            except UnreadableBoard:
                guess = None
            hint = target or guess
            if hint is None or (hint >= 128 and hint not in labels.references):
                number = reader(image, x, y, rgb)
                reader = None
                if number in PALETTE and number:
                    if target and target != number:
                        raise UnreadableBoard("Vision disagrees with the merge")
                    if samples is not None:
                        samples.append((number, mask))
                    return number
        if matched is not None and matched >= 128 and vision:
            return matched
        try:
            value = classify(rgb, learned)
            if (target >= 128 and value >= 128 and target != value
                    and target not in (learned or {}) and matched is None):
                # Adjacent gold shades can be confidently misclassified.
                raise UnreadableBoard("Unexpected high tile")
        except UnreadableBoard:
            if matched is not None:
                return matched
            # Only consider a new high tile at its predicted destination.
            value = expected[r][c] if expected else 0
            if (candidates is None or value < 128 or value not in PALETTE
                    or value in (learned or {}) or not plausible_shade(value, rgb)
                    or dist(rgb, candidates.setdefault(value, rgb)) > 4):
                raise
        if matched is not None and matched != value:
            raise UnreadableBoard("Tile number and color disagree")
        if samples is not None:
            samples.append((value, mask))
        return value

    grid = tuple(tuple(cell(r, c) for c in range(4)) for r in range(4))
    if sum(bool(value) for row in grid for value in row) < 2:
        raise UnreadableBoard("Incomplete board")
    return grid
