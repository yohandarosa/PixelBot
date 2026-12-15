"""Translate a model-selected 2048 direction into a single centered swipe."""

VECTORS = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}


def centered_swipe(direction, view):
    dx, dy = VECTORS[direction]
    x, y = view.left + view.width // 2, view.top + view.height // 2
    stride = view.width // 15
    return [(x + i * stride * dx, y + i * stride * dy) for i in range(-3, 4)]
