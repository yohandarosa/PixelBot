"""Read the Classic board. Geometry is normalized by screen width."""

from dataclasses import dataclass

import numpy as np

from .tiles import UnreadableBoard


@dataclass(frozen=True)
class Board:
    grid: tuple
    pieces: tuple
    centers: tuple
    left: int
    top: int
    side: int
    height: int

    def agrees_with(self, other):
        """Ignore JPEG boundary jitter, never a change in occupancy or pieces."""
        if (self.grid, self.pieces, self.height) != (other.grid, other.pieces, other.height):
            return False
        if abs(self.top-other.top) > 2 or abs(self.side-other.side) > 2:
            return False
        return all(max(abs(x-y) for x, y in zip(a, b)) <= 2
                   for a, b in zip(self.centers, other.centers) if a and b)

    def path(self, move, view, lift):
        cells = self.pieces[move["slot"]]
        rows, cols = zip(*cells)
        start = self.centers[move["slot"]]
        pitch = self.side / 8
        # Classic magnifies finger displacement and floats the piece above it.
        # Invert that transform about the pickup point, not the screen origin.
        target = (self.left + pitch*(move["col"] + (1+max(cols))/2),
                  self.top + pitch*(move["row"] + (1+max(rows))/2 + lift))
        end = tuple(a + (b-a)/1.5 for a, b in zip(start, target))
        points = []
        for i in range(11):
            x, y = (a + (b-a)*i/10 for a, b in zip(start, end))
            if not (0 <= x < 300 and 0 <= y < self.height):
                raise ValueError("Placement outside screen")
            points.append([view.left + round(x*(view.width-1)/300),
                           view.top + round(y*(view.height-1)/self.height)])
        return points


def piece(region, origin, pitch):
    # Reject isolated JPEG noise before estimating the piece bounds.
    _, xs = np.where(region)
    if len(xs) < 20:
        return (), None
    x = np.where(region.sum(0) >= 5)[0]
    y = np.where(region.sum(1) >= 5)[0]
    if not len(x) or not len(y):
        raise ValueError("Unclear tray")
    w, h = int(x[-1]-x[0]+1), int(y[-1]-y[0]+1)
    cols, rows = round(w/pitch), round(h/pitch)
    if not (1 <= cols <= 5 and 1 <= rows <= 5 and
            abs(cols*pitch-w) < pitch*.35 and abs(rows*pitch-h) < pitch*.35):
        raise ValueError("Unclear piece bounds")
    cells = []
    for r in range(rows):
        for c in range(cols):
            cx = round(x[0]+(c+.5)*w/cols)
            cy = round(y[0]+(r+.5)*h/rows)
            fraction = region[cy-4:cy+5, cx-4:cx+5].mean()
            # JPEG can blend the bevel into the background on small gold tiles.
            if .18 < fraction < .8 and pitch < 16:
                core = region[cy-3:cy+4, cx-3:cx+4].mean()
                if core >= .8:
                    fraction = core
            if .18 < fraction < .8:
                raise ValueError("Ambiguous piece")
            if fraction >= .8:
                cells.append((r, c))
    if not cells or len(cells) > 9:
        raise ValueError("Unsupported piece")
    return tuple(cells), (int(origin[0]+x[0]+w/2), int(origin[1]+y[0]+h/2))


def occupancy(rgb, left, top, side):
    """Infer the empty surface from flat cells spanning all rows and columns."""
    offsets = np.rint((np.arange(8) + .5) * side / 8).astype(int)
    x, y = np.meshgrid(left + offsets, top + offsets)
    delta = np.arange(-7, 7)
    patches = rgb[y[..., None, None] + delta[:, None], x[..., None, None] + delta]
    centers = np.median(patches, axis=(2, 3))
    # Beveled blocks have a highlight above and a shadow below their center.
    edge = round(side / 8 * .39)
    relief = np.max(abs(rgb[y-edge, x] - rgb[y+edge, x]), axis=2)
    flat = relief < 24
    colors = centers[flat]
    if not len(colors):
        raise UnreadableBoard("Waiting for lines to clear")
    # Every settled line has a gap, even on a nearly full board.
    matches = np.max(abs(colors[:, None, None] - centers), axis=3) < 20
    gaps = matches & flat
    valid = gaps.any(1).all(1) & gaps.any(2).all(1)
    if not valid.any():
        raise UnreadableBoard("Waiting for lines to clear")
    empty = np.median(colors[valid], axis=0)
    if np.max(abs(colors[valid] - empty)) > 20:
        raise UnreadableBoard("Ambiguous board surface")
    distance = np.max(abs(patches - empty), axis=4)
    blank = (distance < 24).mean((2, 3)) > .9
    occupied = (distance > 42).mean((2, 3)) > .9
    # An isolated flat fade can resemble a solid tile during transitions.
    uncertain = flat & (np.max(abs(centers - empty), axis=2) < 100)
    if not (blank | (occupied & ~uncertain)).all():
        raise UnreadableBoard("Unstable board cell")
    return tuple(map(tuple, occupied.astype(int).tolist()))


def read_board(image):
    height = round(image.height*300/image.width)
    if not 500 <= height <= 700:
        raise ValueError("Expected a portrait iPhone")
    rgb = np.asarray(image.convert("RGB").resize((300, height)), dtype=np.int16)
    # Locate the square using the contrast with the surrounding margin.
    bg = np.median(rgb[:, :6], axis=1)
    contrast = np.max(abs(rgb-bg[:, None, :]), axis=2)
    # Prefer strong boundaries, then admit low-contrast surfaces.
    for threshold in (28, 17, 10):
        foreground = contrast > threshold
        bands = foreground[:, 30:270].mean(1) > .85
        # Bridge narrow seams between rows without joining unrelated UI bands.
        bands = np.convolve(bands.astype(int), np.ones(7), mode="same") >= 4
        edges = np.flatnonzero(np.diff(np.r_[False, bands, False]))
        if threshold == 28:
            edges_strong = edges
        spans = [(a, b) for a, b in edges.reshape(-1, 2) if 242 <= b-a <= 296]
        if spans:
            break
    if len(spans) != 1:
        raise UnreadableBoard("Open Block Blast Classic on a stable board")
    top, bottom = map(int, spans[0])
    side = bottom-top
    left = (300-side)//2
    if top < 45 or bottom+110 >= height:
        raise UnreadableBoard("Tray not visible")
    # A glowing border can extend a low-contrast board on both sides.
    # Recover its inner edges from the two narrow high-contrast strips.
    if threshold < 28:
        starts = [int(b) for a, b in edges_strong.reshape(-1, 2)
                  if abs(a-top) <= 3 and 2 <= b-top <= 9]
        ends = [int(a) for a, b in edges_strong.reshape(-1, 2)
                if abs(b-bottom) <= 3 and 2 <= bottom-a <= 9]
        # Seven occupied cells can join a border in the contrast mask.
        # Infer the hidden inset from the opposite edge of the square.
        if len(starts) == 1 and not ends:
            ends = [bottom - (starts[0] - top)]
        elif len(ends) == 1 and not starts:
            starts = [top + (bottom - ends[0])]
        if len(starts) == len(ends) == 1 and ends[0]-starts[0] >= 242:
            top, bottom = starts[0], ends[0]
            side = bottom-top
            left = (300-side)//2
    try:
        grid = occupancy(rgb, left, top, side)
    except UnreadableBoard:
        # Compression can extend the measured frame by one pixel per edge.
        if not 273 <= side <= 278:
            raise
        # Shadows can extend one edge farther than the other. Locate the
        # strongest shared seam across the interior width of each border.
        def seam(start, stop):
            strip = rgb[start - 1:stop, 30:270]
            contrast = np.abs(np.diff(strip, axis=0)).max(axis=2)
            return start + int(np.median(contrast, axis=1).argmax())

        inner_top = seam(top + 2, top + 9)
        inner_bottom = seam(bottom - 8, bottom - 1)
        candidates = [(inner_top, inner_bottom), (top + 4, bottom - 4), (top + 5, bottom - 5)]
        for start, end in dict.fromkeys(candidates):
            width = end - start
            if not 262 <= width <= 270:
                continue
            try:
                grid = occupancy(rgb, (300 - width) // 2, start, width)
            except UnreadableBoard:
                continue
            top, bottom, side, left = start, end, width, (300 - width) // 2
            break
        else:
            raise
    regions = []
    y = bottom+18
    for a, b in ((15, 107), (107, 193), (193, 285)):
        region = rgb[y:y+128, a:b]
        # Shadows dim all channels proportionally to the local background.
        margin = bg[y:y+128, None, :]
        delta = region - margin
        mask = (delta.max(2) > 38) | (np.ptp(delta, axis=2) > (30 if threshold < 28 else 55))
        regions.append((mask, (a, y)))
    # Classic iOS uses smaller tray blocks than the promotional layout.
    for pitch in (side/18.2, side/13.5):
        try:
            shapes, centers = zip(*(piece(mask, origin, pitch) for mask, origin in regions))
            break
        except ValueError:
            continue
    else:
        raise UnreadableBoard("Unclear Block Blast tray")
    if not any(shapes):
        raise UnreadableBoard("No visible pieces")
    return Board(tuple(grid), shapes, centers, left, top, side, height)


def replay_button(image):
    """Recognize the crown, score heading and Play button on the purple results screen."""
    rgb = np.asarray(image.resize((295, 640)).convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    purple = (b > 115) & (b-r > 48) & (r-g > 18)
    gold = (r > 205) & (g > 118) & (g < 245) & (b < 110)
    white = rgb.min(2) > 225
    if not (purple[40:490, 8:28].mean() > .92 and purple[40:490, 267:287].mean() > .92
            and gold[134:178, 116:179].mean() > .35
            and gold[188:222, 42:253].mean() > .25):
        return None
    # The white triangle narrows to the right, with solid gold on both sides.
    if (gold[429:462, 66:229].mean() > .86
            and white[438:454, 137:143].mean() > .9
            and white[445:448, 151:157].mean() > .85
            and gold[433:439, 152:161].mean() > .88
            and gold[454:460, 152:161].mean() > .88):
        return (.5, 446/640)
    return None
