"""Match whole tile labels against verified examples from this game session."""

from PIL import ImageChops


def label(image, x, y, background):
    """Extract a contrast mask, independent of text polarity and tile hue."""
    w, h = image.size
    crop = image.crop((round((x-54)*w/590), round((y-35)*h/1280),
                       round((x+54)*w/590), round((y+35)*h/1280))).convert("L")
    level = round(sum(a*b for a, b in zip(background, (.299, .587, .114))))
    low, high = crop.getextrema()
    contrast = max(level-low, high-level)
    if contrast < 38:
        return None
    mask = crop.point([255 if abs(i-level) > contrast*.5 else 0 for i in range(256)])
    box = mask.getbbox()
    if not box:
        return None
    left, top, right, bottom = box
    if (bottom-top < crop.height*.25 or right-left < crop.width*.1
            or abs(left+right-crop.width) > crop.width*.18
            or abs(top+bottom-crop.height) > crop.height*.22):
        return None
    return mask.crop(box).resize((40, 24)).point([0]*128 + [255]*128, mode="1")


class Labels:
    def __init__(self):
        self.references = {}
        self.ocr = None

    def learn(self, samples):
        for value, mask in samples:
            if value and mask is not None:
                self.references.setdefault(value, mask)

    def match(self, mask):
        if mask is None or not self.references:
            return None
        distances = sorted((ImageChops.logical_xor(mask, ref).histogram()[255] / 960, value)
                           for value, ref in self.references.items())
        error, value = distances[0]
        if error > .06 or (len(distances) > 1 and distances[1][0] - error < .05):
            return None
        return value
