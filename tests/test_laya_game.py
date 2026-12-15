from unittest import TestCase
from unittest.mock import patch

from pilot.laya_game import CASES, merge, slide, play


class GameTests(TestCase):
    def test_merge_once(self):
        self.assertEqual(merge([2, 2, 4, 0]), ((4, 4, 0, 0), 4))
        self.assertEqual(merge([2, 2, 2, 2]), ((4, 4, 0, 0), 8))
        self.assertEqual(merge([2, 0, 0, 2]), ((4, 0, 0, 0), 4))

    def test_pair(self):
        for direction, row in (("up", 0), ("down", 3)):
            grid, points = slide(CASES["vertical_pair"], direction)
            self.assertEqual((grid[row][2], points), (4, 4))

    def test_blocked(self):
        grid = CASES["blocked_left"]
        for direction in ("left", "down"):
            self.assertEqual(slide(grid, direction), (grid, 0))
        self.assertEqual(slide(grid, "right")[0][3][3], 8)

    @patch("pilot.laya_game.predict", return_value={"move":"left", "ms":1})
    def test_stops_on_first_invalid_choice(self, predict):
        report = play(None, 20, 42)
        self.assertEqual((report["outcome"], report["moves"]), ("invalid_move", 0))
        predict.assert_called_once()
