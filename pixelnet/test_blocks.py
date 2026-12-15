"""Offline checks for the optional local Block Blast experiment."""

from unittest import TestCase, skipUnless

import torch

from pilot.block_policy import CHECKPOINT, ROOT, BlockPolicy
from .blocks import environment, features, student


class StudentTests(TestCase):
    def test_one_score_per_placement(self):
        net = student()
        self.assertLess(sum(p.numel() for p in net.parameters()), 100_000)
        self.assertEqual(net(torch.zeros(2, 192, 72)).shape, (2, 192))

    @skipUnless(CHECKPOINT.exists() and (ROOT / "block-libs").exists(), "Requires local PPO")
    def test_rule_features_do_not_depend_on_teacher_weights(self):
        actor = BlockPolicy().actor
        env = environment(20)
        obs, _ = env.reset(seed=999)
        x = torch.from_numpy(obs)[None]
        mask = torch.from_numpy(env.action_masks())
        self.assertTrue(torch.equal(actor.legal(x)[0], mask))
        before = features(actor, x)
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
        torch.testing.assert_close(features(actor, x), before)
        action = int(torch.where(mask)[0][0])
        next_obs, _, _, _, info = env.step(action)
        torch.testing.assert_close(before[0, action, :64], torch.from_numpy(next_obs[0]).flatten())
        self.assertEqual(before[0, action, 64].item(), info["n_lines"])
