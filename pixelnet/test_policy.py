"""Offline checks for the optional PyTorch experiment."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from .compare import game_files
from .evaluate import rollout
from .generate import trajectory
from .train import encode, network, split


class Teacher:
    def predict_batch(self, states, questions):
        scores = dict(up=.1, down=.2, left=.4, right=.3)
        return [{"answers": {"move": {"probabilities": scores}}} for _ in states]


class PolicyTests(TestCase):
    def test_paired_benchmark_uses_all_twenty_fixed_seeds(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            for seed in (0, 7, 15, 100000):
                (folder / f"{seed}.json").touch()
            self.assertEqual({int(p.stem) for p in game_files(folder, False)}, {7, 15})
            self.assertEqual([int(p.stem) for p in game_files(folder, True)],
                             list(range(100000, 100020)))

    def test_batch_membership_does_not_change_seed(self):
        games = trajectory(Teacher(), [1, 2, 3], 12)
        self.assertEqual(games[1], trajectory(Teacher(), [1], 12)[1])
        self.assertEqual(games[1][0]["probabilities"], [.1, .2, .4, .3])

    def test_holdout_excludes_duplicate_states(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "0.json").write_text(json.dumps([{"board": [[2]]}]))
            (folder / "7.json").write_text(json.dumps([{"board": [[2]]}, {"board": [[4]]}]))
            _, valid = split(folder)
            self.assertEqual(valid, [{"board": [[4]]}])

    def test_channels_and_output(self):
        x = encode([[[0, 2, 4, 2048]] * 4])
        self.assertEqual(x.argmax(1)[0, 0].tolist(), [0, 1, 2, 11])
        self.assertEqual(tuple(network(32)(x).shape), (1, 4))

    def test_illegal_top_action_is_reported(self):
        def always_left(_):
            return [0, 1, 3, 2]
        raw = rollout(always_left, 51, 100, False)
        masked = rollout(always_left, 51, 100, True)
        self.assertEqual(raw["invalid_top"], 1)
        self.assertGreater(masked["moves"], raw["moves"])

    def test_coreml_input_matches_training(self):
        from .coreml import features
        from pilot.laya_probe import CASES

        for board in CASES.values():
            self.assertTrue(torch.equal(encode([board]), torch.from_numpy(features(board))))

    def test_live_mask_only_removes_impossible_moves(self):
        from .coreml import decision
        from pilot.laya_probe import CASES

        board = CASES["blocked_left"]
        result = decision([1, 0, 8, 3], board)
        self.assertEqual((result["raw_move"], result["move"]), ("left", "right"))
        self.assertEqual(result["probabilities"]["left"], 0)
        with self.assertRaises(ValueError):
            decision([1, 0, float("nan"), 3], board)
