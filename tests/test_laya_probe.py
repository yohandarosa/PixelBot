from unittest import TestCase
from unittest.mock import Mock

from pilot.laya_probe import CASES, predict, state


class LayaTests(TestCase):
    def test_training_format(self):
        self.assertEqual(state(CASES["blocked_left"])["board"],
                         "row1: . . . .\nrow2: . . . .\nrow3: 2 . . .\nrow4: 8 . . .")

    def test_malformed_grid(self):
        for grid in ([], [[0, 1, 2, 4]] * 4, [[0, 3, 4, 8]] * 4):
            with self.assertRaises(ValueError):
                state(grid)

    def test_no_hidden_move_correction(self):
        agent = Mock()
        probs = dict(left=.7, right=.2, up=.1, down=0)
        agent.predict.return_value = {"answers": {"move": {"probabilities": probs}}}
        self.assertEqual(predict(agent, CASES["blocked_left"])["move"], "left")
        probs["up"] = float("nan")
        with self.assertRaises(ValueError):
            predict(agent, CASES["blocked_left"])
