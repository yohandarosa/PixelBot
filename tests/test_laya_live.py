import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from pilot.laya_live import LayaSession, interrupted_board, restored_colors, score_gain
from pilot.laya_probe import CASES
from pilot.policies import Policies
from pilot.tiles import PALETTE, read_grid, UnreadableBoard


def render(grid):
    image = Image.new("RGB", (590, 1280), (187, 174, 160))
    draw = ImageDraw.Draw(image)
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            x, y = 33 + c*135, 418 + r*135
            draw.rectangle((x, y, x+118, y+118), fill=PALETTE[value])
    return image


def jpeg(grid):
    data = BytesIO()
    render(grid).save(data, format="JPEG", quality=50)
    return b64encode(data.getvalue()).decode()


class LiveTests(TestCase):
    def setUp(self):
        agent = Mock()
        agent.predict.return_value = {"answers": {"move": {"probabilities":
            dict(up=.7, left=.1, right=.1, down=.1)}}}
        self.session = LayaSession(agent, "test", Mock())
        self.before = jpeg(CASES["vertical_pair"])
        self.after = jpeg(((0, 0, 4, 0), (0, 0, 0, 0), (0, 0, 2, 0), (0, 0, 0, 0)))
        self.perform = self.enterContext(patch("pilot.laya_live.perform"))
        self.info = self.enterContext(patch("pilot.laya_live.request", return_value={"bundleId":"test.2048"}))

    def test_policy_switch_waits_for_verified_swipe(self):
        policies = Mock()
        policies.get.return_value = lambda grid: dict(move="up", probabilities={"up": 1.0}, ms=.04)
        self.session.policies = policies
        run = self.session.start(True, "laya")["run"]
        first = self.session.observe(run, self.before, 1, .01, model="laya")
        with self.assertRaises(ValueError):
            self.session.observe(run, self.before, 2, .01, model="m")
        self.session.commit(first["ticket"], self.before, 3, .01)
        with self.assertRaises(ValueError):
            self.session.observe(run, self.before, 4, .01, model="m")
        policies.get.assert_called_once_with("laya")
        self.assertTrue(self.session.verify(run, self.after, 5)["changed"])
        second = self.session.observe(run, self.after, 6, .01, model="m")
        self.assertEqual((second["model"], second["step"], second["inferenceMS"]), ("m", 2, .04))
        self.assertEqual(self.session.score, 4)
        self.perform.assert_called_once()

    def test_default_policy_tracks_local_medium_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertEqual(Policies(root).default, "laya")
            package = root / "w76" / "PixelNet.mlpackage"
            package.mkdir(parents=True)
            (package / "Manifest.json").touch()
            self.assertEqual(Policies(root).default, "m")

    def test_retrained_exports_take_priority_per_size(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("run", "w76", "w156", "long/w32", "long/w76", "long/w156"):
                package = root / name / "PixelNet.mlpackage"
                package.mkdir(parents=True)
                (package / "Manifest.json").touch()
            policies = Policies(root)
            self.assertEqual(policies.default, "m")
            for key, width in (("s", 32), ("m", 76), ("l", 156)):
                self.assertEqual(policies.paths[key], root / "long" / f"w{width}" / "PixelNet.mlpackage")

            (policies.paths["m"] / "Manifest.json").unlink()
            mixed = Policies(root)
            self.assertEqual(mixed.paths["s"], policies.paths["s"])
            self.assertEqual(mixed.paths["l"], policies.paths["l"])
            self.assertEqual(mixed.paths["m"], root / "w76/PixelNet.mlpackage")

    def test_retrained_medium_can_run_without_original(self):
        with TemporaryDirectory() as folder:
            package = Path(folder) / "long/w76/PixelNet.mlpackage"
            package.mkdir(parents=True)
            (package / "Manifest.json").touch()
            policies = Policies(Path(folder))
            self.assertEqual(policies.default, "m")
            self.assertEqual(policies.paths, {"m": package})

    def test_policy_cache_rejects_missing_exports(self):
        with TemporaryDirectory() as folder, patch("pilot.policies.load_agent") as loader:
            policies = Policies(Path(folder))
            with self.assertRaises(ValueError):
                policies.get("m")
            self.assertIs(policies.get("laya"), policies.get("laya"))
            loader.assert_called_once()

    def test_home_thumbnail_is_not_a_playable_board(self):
        image = Image.new("RGB", (590, 1280), PALETTE[2])
        ImageDraw.Draw(image).rectangle((98, 416, 491, 807), fill=(187, 174, 160))
        with self.assertRaisesRegex(UnreadableBoard, "Tap to play"):
            read_grid(image)

    def test_home_tap_requires_two_frames_and_waits_for_play(self):
        image = Image.new("RGB", (590, 1280), PALETTE[2])
        draw = ImageDraw.Draw(image)
        draw.rectangle((98, 416, 491, 807), fill=(187, 174, 160))
        draw.rectangle((244, 1160, 344, 1279), fill=(235, 142, 83))
        for x in range(120, 470, 14):
            draw.rectangle((x, 945, x+6, 966), fill=(120, 110, 100))
        data = BytesIO()
        image.save(data, format="JPEG")
        home = b64encode(data.getvalue()).decode()
        self.info.return_value = {"bundleId": "com.ketchapp.2048"}
        preview = self.session.start(False, "laya")["run"]
        with self.assertRaises(UnreadableBoard):
            self.session.observe(preview, home, 1, .01)
        run = self.session.start(True, "laya")["run"]
        ticket = self.session.observe(run, home, 1, .01)["ticket"]
        with self.assertRaises(UnreadableBoard):
            self.session.commit(ticket, self.before, 2, .01)
        self.perform.assert_not_called()
        tap = self.session.observe(run, home, 3, .01)
        self.assertTrue(tap["resume"])
        self.session.commit(tap["ticket"], home, 4, .01)
        with self.assertRaises(UnreadableBoard):
            self.session.observe(run, home, 5, .01)
        self.assertEqual(self.session.observe(run, self.before, 6, .01)["step"], 1)
        self.perform.assert_called_once()
        self.assertEqual(len(self.perform.call_args.args[0][0]), 1)

    def test_colors(self):
        colors = list(PALETTE) + [2]*4
        grid = tuple(tuple(colors[i:i+4]) for i in range(0, 16, 4))
        self.assertEqual(read_grid(render(grid)), grid)
        with self.assertRaises(UnreadableBoard):
            read_grid(Image.new("RGB", (590, 1280), "black"))

    def test_first_sixteen_on_device(self):
        grid = ((16, 8, 2, 2), (2, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 2))
        frame = render(grid)
        ImageDraw.Draw(frame).rectangle((33, 418, 151, 536), fill=(235, 142, 83))
        self.assertEqual(read_grid(frame), grid)
        buffer = BytesIO()
        frame.save(buffer, format="JPEG", quality=50)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            self.assertEqual(read_grid(compressed), grid)

    def test_stable_sixty_four_after_left_swipe(self):
        before = ((32, 32, 8, 0), (4, 0, 0, 0), (0, 0, 4, 0), (2, 0, 0, 0))
        after = ((64, 8, 0, 0), (4, 0, 0, 0), (4, 0, 0, 0), (2, 0, 0, 2))
        frame = render(after)
        ImageDraw.Draw(frame).rectangle((33, 418, 151, 536), fill=(233, 89, 55))
        self.assertEqual(read_grid(frame), after)
        self.assertEqual(score_gain(before, read_grid(frame)), 64)

    def test_new_shade_needs_two_matching_frames_and_a_spawn(self):
        empty = (0, 0, 0, 0)
        before = jpeg(((64, 0, 0, 0), (64, 0, 0, 0), empty, empty))
        grid = ((128, 0, 0, 0), empty, empty, (0, 0, 0, 2))
        run = self.session.start(True, "laya")["run"]
        ticket = self.session.observe(run, before, 1, .01)["ticket"]
        self.session.commit(ticket, before, 2, .01)
        with patch.dict(PALETTE, {128: (218, 198, 108)}):
            after = jpeg(grid)
            invalid = jpeg((grid[0], empty, empty, (0, 0, 0, 8)))
        for time, frame in enumerate((invalid, invalid, after), 3):
            self.assertFalse(self.session.verify(run, frame, time)["changed"])
            self.assertFalse(self.session.colors)
        self.assertTrue(self.session.verify(run, after, 6)["changed"])
        self.assertEqual(self.session.observe(run, after, 7, .01)["grid"], grid)

    def test_resume_with_calibrated_128(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "laya.jsonl"
            self.assertEqual(restored_colors(path), {})
            path.write_text('{"event":"calibrated","colors":{"128":[243,217,107]}}\n'
                            '{"event":"calibrating","colors":{"128":[241,215,109]}}\n'
                            '{"event":"calibrated","colors":{"128":[0,0,0]}}\n'
                            '{"event":"calibrated",')
            self.session.colors.update(restored_colors(path))
        grid = ((128, 64, 8, 8), (2, 2, 16, 8), (0, 0, 0, 4), (0, 0, 0, 0))
        with patch.dict(PALETTE, {128: (243, 217, 107)}):
            frame = jpeg(grid)
        run = self.session.start(False, "laya")["run"]
        self.assertEqual(self.session.observe(run, frame, 1, .01)["grid"], grid)

    def test_step_error_is_logged(self):
        run = self.session.start(True, "laya")["run"]
        with self.assertRaises(ValueError):
            self.session.observe(run, self.before, 1, .5)
        event = self.session.log.call_args.args[0]
        self.assertEqual(event["event"], "step_failed")
        self.assertEqual(event["reason"], "Stale observation")
        self.perform.assert_not_called()

    def test_resume_interrupted_merge_without_replaying_swipe(self):
        before = ((128, 128, 8, 0), (4, 16, 4, 0), (0, 2, 0, 0), (0, 0, 2, 0))
        misread = ((512, 8, 0, 0), (4, 16, 4, 0), (2, 0, 0, 0), (2, 2, 0, 0))
        events = [dict(event="prediction", move="left", grid=before),
                  dict(event="sent"), dict(event="unsettled", grid=misread)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "laya.jsonl"
            path.write_text("\n".join(json.dumps(dict(run="old", step=23, **e)) for e in events))
            self.session.resume_hint = interrupted_board(path)
        run = self.session.start(True, "laya")["run"]
        with self.assertRaises(UnreadableBoard):
            self.session.observe(run, jpeg(misread), 1, .01)
        self.session.agent.predict.assert_not_called()
        result = self.session.observe(run, jpeg(misread), 2, .01)
        self.assertEqual(result["grid"][0], (256, 8, 0, 0))
        self.perform.assert_not_called()

    def test_delayed_merge_recovers_without_duplicate_input(self):
        empty = (0, 0, 0, 0)
        before = jpeg(((128, 0, 0, 0), (128, 0, 0, 0), empty, empty))
        after = jpeg(((512, 0, 0, 0), empty, empty, (0, 0, 0, 2)))
        run = self.session.start(True, "laya")["run"]
        ticket = self.session.observe(run, before, 1, .01)["ticket"]
        self.session.commit(ticket, before, 2, .01)
        for t in range(3, 12):
            self.assertFalse(self.session.verify(run, before, t)["changed"])
        self.assertFalse(self.session.verify(run, after, 12)["changed"])
        self.assertEqual(self.session.verify(run, after, 13)["scoreGained"], 256)
        self.assertEqual(self.session.observe(run, after, 14, .01)["grid"][0][0], 256)
        self.perform.assert_called_once()

    def test_foreground_recovery_requires_same_board_and_new_ticket(self):
        from pilot.device import GameNotForeground

        run = self.session.start(True, "laya")["run"]
        first = self.session.observe(run, self.before, 1, .01)["ticket"]
        self.perform.side_effect = GameNotForeground()
        with self.assertRaises(UnreadableBoard):
            self.session.commit(first, self.before, 2, .01)
        self.info.return_value = {"bundleId": "other"}
        with self.assertRaises(UnreadableBoard):
            self.session.observe(run, self.before, 3, .01)
        self.info.return_value = {"bundleId": "test.2048"}
        with self.assertRaises(UnreadableBoard):
            self.session.observe(run, self.after, 4, .01)
        self.perform.assert_called_once()
        self.perform.side_effect = None
        second = self.session.observe(run, self.before, 5, .01)["ticket"]
        self.assertNotEqual(first, second)
        self.assertTrue(self.session.commit(second, self.before, 6, .01)["sent"])

    def test_resume_512_when_log_only_contains_a_color_error(self):
        before = ((256, 256, 16, 0), (2, 8, 4, 0), (4, 4, 2, 0), (2, 0, 0, 0))
        after = ((512, 16, 0, 0), (2, 8, 4, 0), (8, 2, 0, 0), (2, 0, 2, 0))
        events = [dict(event="prediction", move="left", grid=before), dict(event="sent"),
                  dict(event="unsettled", reason="Unexpected high tile"),
                  dict(event="unsettled", reason="Expected the light 2048 board")]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "laya.jsonl"
            path.write_text("\n".join(json.dumps(dict(run="old", step=89, **e)) for e in events))
            self.session.resume_hint = interrupted_board(path)
        with patch.dict(PALETTE, {512: PALETTE[2048]}):
            frame = jpeg(after)
        run = self.session.start(True, "laya")["run"]
        with self.assertRaises(UnreadableBoard):
            self.session.observe(run, frame, 1, .01)
        self.assertEqual(self.session.observe(run, frame, 2, .01)["grid"], after)
        self.perform.assert_not_called()

    def test_preview(self):
        run = self.session.start(False, "laya")["run"]
        result = self.session.observe(run, self.before, 1, .01)
        self.assertIsNone(result["ticket"])
        self.assertEqual(result["grid"], CASES["vertical_pair"])
        self.perform.assert_not_called()

    def test_no_retry_on_changed_grid(self):
        run = self.session.start(True, "laya")["run"]
        ticket = self.session.observe(run, self.before, 1, .01)["ticket"]
        for image in (self.after, self.before):
            with self.assertRaises(ValueError):
                self.session.commit(ticket, image, 2, .01)
        self.perform.assert_not_called()

    def test_live_play_continues_after_twenty_verified_moves(self):
        run = self.session.start(True, "laya")["run"]
        self.session.step = 19
        step = self.session.observe(run, self.before, 1, .01)
        self.assertFalse(step["finished"])
        self.session.commit(step["ticket"], self.before, 2, .01)
        self.assertTrue(self.session.verify(run, self.after, 3)["changed"])
        following = self.session.observe(run, self.after, 4, .01)
        self.assertEqual(following["step"], 21)
        self.assertIsNotNone(following["ticket"])

    def test_verify(self):
        run = self.session.start(True, "laya")["run"]
        ticket = self.session.observe(run, self.before, 1, .01)["ticket"]
        self.session.commit(ticket, self.before, 2, .01)
        self.assertFalse(self.session.verify(run, self.before, 3)["changed"])
        self.assertEqual(self.session.verify(run, self.after, 4)["scoreGained"], 4)
        self.perform.assert_called_once()

    def test_four_spawn(self):
        self.assertEqual(score_gain(((2, 2),), ((4, 4),)), 4)
        self.assertEqual(score_gain(((4, 4),), ((8, 2),)), 8)

    def test_foreground_guard(self):
        self.info.return_value = {"bundleId":"other"}
        with self.assertRaises(ValueError):
            self.session.start(True, "laya")
