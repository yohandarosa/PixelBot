from base64 import b64encode, b64decode
from dataclasses import replace
from io import BytesIO
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from pilot.block_live import BUNDLE, BlockSession
from pilot.block_vision import read_board
from pilot.geometry import Viewport
from pilot.device import GameNotForeground
from pilot.tiles import UnreadableBoard


def frame(placed=False, tray=True, margin=(66, 94, 172), surface=(35, 44, 74)):
    image = Image.new("RGB", (300, 652), margin)
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 142, 281, 405), fill=surface)
    if placed == "animation":
        draw.rectangle((19, 143, 50, 174), fill=(120, 120, 130))
    elif placed:
        draw.rectangle((19, 143, 50, 174), fill="red")
    if tray:
        draw.rectangle((55, 475, 74, 494), fill="red")
    draw.rectangle((130, 475, 169, 494), fill="yellow")
    draw.rectangle((225, 465, 244, 504), fill="lime")
    data = BytesIO()
    image.save(data, format="JPEG", quality=75)
    return b64encode(data.getvalue()).decode()


def results(play=True):
    image = Image.new("RGB", (295, 640), (98, 50, 180))
    draw = ImageDraw.Draw(image)
    for box in ((120, 140, 175, 175), (50, 190, 245, 215), (62, 425, 233, 467)):
        draw.rectangle(box, fill=(245, 174, 28))
    if play:
        draw.polygon(((135, 431), (160, 446), (135, 461)), fill="white")
    data = BytesIO()
    image.save(data, format="JPEG", quality=80)
    return b64encode(data.getvalue()).decode()


class BlockTests(TestCase):
    def test_small_tray_tile_with_compressed_bevel(self):
        import numpy as np
        from pilot.block_vision import piece

        mask = np.zeros((32, 32), dtype=bool)
        mask[8:23, 8:23] = True
        mask[11:21, 11:21] = False
        mask[13:20, 13:20] = True
        self.assertEqual(piece(mask, (0, 0), 15)[0], ((0, 0),))
        mask[13:16, 13:20] = False
        with self.assertRaisesRegex(ValueError, "Ambiguous piece"):
            piece(mask, (0, 0), 15)

    def test_asymmetric_shadow_after_tray_refill(self):
        image = Image.new("RGB", (300, 651), (194, 130, 60))
        draw = ImageDraw.Draw(image)
        draw.rectangle((11, 150, 288, 427), fill=(250, 189, 104))
        draw.rectangle((16, 153, 283, 419), fill=(70, 32, 16))
        draw.rectangle((183, 320, 282, 418), fill=(0, 175, 245))
        draw.rectangle((216, 475, 259, 518), fill=(0, 175, 245))
        board = read_board(image)
        self.assertEqual((board.top, board.side), (153, 267))
        self.assertEqual(list(map(sum, board.grid)), [0, 0, 0, 0, 0, 3, 3, 3])

    def test_thick_frame_does_not_fill_last_row(self):
        image = Image.new("RGB", (300, 651), (194, 130, 60))
        draw = ImageDraw.Draw(image)
        draw.rectangle((11, 150, 288, 427), fill=(250, 189, 104))
        draw.rectangle((16, 155, 283, 419), fill=(70, 32, 16))
        draw.rectangle((116, 155, 215, 252), fill=(100, 200, 30))
        draw.rectangle((216, 475, 259, 518), fill=(0, 175, 245))
        board = read_board(image)
        self.assertEqual(list(map(sum, board.grid)), [3, 3, 3, 0, 0, 0, 0, 0])
        self.assertEqual(tuple(map(len, board.pieces)), (0, 0, 9))

    def test_lilac_board_with_two_remaining_pieces(self):
        image = Image.new("RGB", (300, 651), (159, 134, 214))
        draw = ImageDraw.Draw(image)
        draw.rectangle((18, 154, 281, 417), fill=(198, 178, 247))
        pink = (206, 63, 205)
        draw.rectangle((18, 187, 83, 351), fill=pink)
        draw.rectangle((183, 187, 281, 285), fill=pink)
        draw.rectangle((249, 286, 281, 351), fill=pink)
        draw.rectangle((138, 478, 168, 523), fill=(120, 100, 160))
        for box in ((135, 475, 149, 518), (150, 504, 163, 518), (230, 468, 244, 526)):
            draw.rectangle(box, fill=pink)
        board = read_board(image)
        self.assertEqual(list(map(sum, board.grid)), [0, 5, 5, 5, 3, 3, 0, 0])
        self.assertEqual(board.pieces, ((), ((0, 0), (1, 0), (2, 0), (2, 1)),
                                        ((0, 0), (1, 0), (2, 0), (3, 0))))

    def test_glowing_border_does_not_shift_low_contrast_grid(self):
        image = Image.new("RGB", (300, 651), (200, 248, 238))
        draw = ImageDraw.Draw(image)
        draw.rectangle((12, 148, 287, 424), fill=(120, 185, 180))
        draw.rectangle((16, 153, 283, 419), fill=(220, 251, 246))
        draw.rectangle((42, 475, 85, 489), fill=(100, 195, 188))
        draw.rectangle((72, 490, 85, 518), fill=(100, 195, 188))
        board = read_board(image)
        self.assertEqual((board.top, board.side), (153, 267))
        self.assertEqual(board.pieces[0], ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2)))

    def test_seven_blocks_can_hide_either_inner_border(self):
        for row in (0, 7):
            with self.subTest(row=row):
                image = Image.new("RGB", (300, 651), (200, 248, 238))
                draw = ImageDraw.Draw(image)
                draw.rectangle((12, 148, 287, 424), fill=(120, 185, 180))
                draw.rectangle((16, 153, 283, 419), fill=(220, 251, 246))
                y = 153 if row == 0 else 387
                draw.rectangle((16, y, 249, y+32), fill=(85, 200, 180))
                draw.rectangle((42, 475, 85, 489), fill=(100, 195, 188))
                board = read_board(image)
                self.assertEqual(board.grid[row], (1, 1, 1, 1, 1, 1, 1, 0))
                self.assertAlmostEqual(board.side, 267, delta=1)

    def test_outer_frame_can_merge_with_both_grid_edges(self):
        image = Image.new("RGB", (300, 651), (225, 144, 164))
        draw = ImageDraw.Draw(image)
        draw.rectangle((12, 149, 286, 423), fill=(120, 55, 75))
        draw.rectangle((16, 153, 282, 419), fill=(159, 104, 119))
        draw.rectangle((43, 475, 85, 489), fill=(255, 65, 135))
        board = read_board(image)
        self.assertEqual((board.top, board.side), (153, 267))
        self.assertFalse(any(map(any, board.grid)))

    def test_low_contrast_pink_tray_preserves_the_short_arm(self):
        image = Image.new("RGB", (300, 651), (233, 149, 173))
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 153, 282, 419), fill=(211, 127, 151))
        draw.rectangle((129, 498, 172, 512), fill=(246, 129, 173))
        draw.rectangle((158, 483, 172, 497), fill=(246, 129, 173))
        self.assertEqual(read_board(image).pieces[1], ((0, 2), (1, 0), (1, 1), (1, 2)))

    def test_dark_theme_after_triple_clear(self):
        image = Image.new("RGB", (300, 651), (23, 24, 25))
        draw = ImageDraw.Draw(image)
        for row in range(8):
            for col in range(8):
                x, y = 18 + col*33, 154 + row*33
                fill = "red" if min(row, col) >= 5 else (47, 48, 51)
                draw.rectangle((x, y, x+31, y+31), fill=fill)
        for box in ((48, 483, 76, 511), (143, 475, 156, 518), (215, 490, 258, 503)):
            draw.rectangle(box, fill="cyan")
        board = read_board(image)
        self.assertEqual(board.grid, tuple(tuple(int(min(r, c) >= 5) for c in range(8))
                                           for r in range(8)))
        self.assertEqual(tuple(map(len, board.pieces)), (4, 3, 3))

    def setUp(self):
        self.model = Mock()
        grid = [[0]*8 for _ in range(8)]
        grid[0][0] = 1
        self.model.choose.return_value = dict(slot=0, row=0, col=0, grid=grid, lines=0, combo=0)
        self.session = BlockSession("test", self.model)
        self.info = self.enterContext(patch("pilot.block_live.request", return_value={"bundleId": BUNDLE}))
        self.drag = self.enterContext(patch("pilot.block_live.perform", return_value={}))

    def predict(self, armed=True):
        self.run = self.session.start(armed, "blocks")["run"]
        return self.session.observe(self.run, frame(), 1, .01)

    def test_preview_reads_three_pieces_and_never_arms(self):
        result = self.predict(False)
        self.assertIsNone(result["ticket"])
        self.assertEqual(self.model.choose.call_args.args[1],
                         (((0, 0),), ((0, 0), (0, 1)), ((0, 0), (1, 0))))
        self.assertEqual(result["placement"]["cells"], [[0, 0]])
        self.drag.assert_not_called()

    @patch.dict("os.environ", PIXELBOT_BLOCK_SLOW="0")
    def test_requires_matching_board_and_tray_after_drag(self):
        ticket = self.predict()["ticket"]
        self.session.commit(ticket, frame(), 2, .01)
        self.assertFalse(self.session.verify(self.run, frame(True), 3)["changed"])
        self.assertFalse(self.session.verify(self.run, frame(False, False), 4)["changed"])
        self.assertTrue(self.session.verify(self.run, frame(True, False), 5)["changed"])
        self.drag.assert_called_once()
        self.assertEqual(self.drag.call_args.kwargs["bundle"], BUNDLE)
        self.assertEqual(self.drag.call_args.kwargs["pickup_ms"], 80)
        self.assertEqual(self.drag.call_args.kwargs["release_ms"], 140)
        self.assertEqual(self.drag.call_args.kwargs["segment_ms"], 200)

    @patch.dict("os.environ", PIXELBOT_BLOCK_SLOW="1")
    def test_original_drag_timing_is_available(self):
        ticket = self.predict()["ticket"]
        sent = self.session.commit(ticket, frame(), 2, .01)
        self.assertGreaterEqual(sent["wdaMS"], 0)
        self.assertEqual(self.drag.call_args.kwargs["release_ms"], 230)
        self.assertNotIn("segment_ms", self.drag.call_args.kwargs)
        result = self.session.verify(self.run, frame(True, False), 3)
        self.assertGreaterEqual(result["stepMS"], result["verifyMS"])

    def test_fast_drag_preserves_the_original_touch_path(self):
        from pilot.device import perform

        self.drag.side_effect = perform
        gestures = []
        for slow in ("1", "0"):
            with patch.dict("os.environ", PIXELBOT_BLOCK_SLOW=slow):
                ticket = self.predict()["ticket"]
                with patch("pilot.device.request", side_effect=[
                    {"bundleId": BUNDLE}, {"width": 393, "height": 852}, None
                ]) as request:
                    self.session.commit(ticket, frame(), 2, .01)
                    gestures.append(request.call_args.args[1]["actions"][0]["actions"])
        self.assertEqual([sum(e.get("duration", 0) for e in events)
                          for events in gestures], [640, 420])
        for events in gestures:
            for event in events:
                event.pop("duration", None)
        self.assertEqual(gestures[0][:3] + gestures[0][-3:], gestures[1])
        self.assertEqual(len(gestures[1]), 6)

    def test_theme_change_during_verification_resumes_without_another_drag(self):
        ticket = self.predict()["ticket"]
        self.session.commit(ticket, frame(), 2, .01)
        self.assertTrue(self.session.verify(self.run, frame("animation"), 3)["unsettled"])
        mint = frame(True, False, (65, 145, 110), (173, 220, 184))
        self.assertTrue(self.session.verify(self.run, mint, 4)["changed"])
        self.model.choose.return_value["slot"] = 1
        self.assertEqual(self.session.observe(self.run, mint, 5, .01)["step"], 2)
        self.drag.assert_called_once()

    def test_sparse_gaps_define_the_surface_even_when_blocks_dominate(self):
        image = Image.new("RGB", (300, 651), (201, 168, 130))
        draw = ImageDraw.Draw(image)
        draw.rectangle((18, 154, 281, 417), fill=(242, 219, 175))
        for row in range(8):
            for col in range(8):
                if row == col:
                    continue
                x, y = 18 + col*33, 154 + row*33
                draw.rectangle((x, y, x+32, y+32), fill=(180, 138, 155))
                draw.rectangle((x, y, x+32, y+5), fill=(240, 198, 215))
                draw.rectangle((x, y+27, x+32, y+32), fill=(120, 78, 95))
        draw.rectangle((48, 490, 77, 504), fill="purple")
        board = read_board(image)
        self.assertEqual(board.grid, tuple(tuple(int(r != c) for c in range(8))
                                           for r in range(8)))

    def test_switch_discards_speculative_plan_without_repeating_drag(self):
        ticket = self.predict()["ticket"]
        self.session.commit(ticket, frame(), 2, .01)
        self.session.verify(self.run, frame("animation"), 3, lookahead=True, model="ppo")
        student = Mock()
        student.choose.return_value = dict(self.model.choose.return_value, slot=1)
        with patch("pilot.block_live.PixelNetBlocks", return_value=student) as load:
            result = self.session.verify(self.run, frame(True, False), 4, lookahead=True,
                                         model="pixelnet-blocks")
            load.assert_called_once_with(self.model)
        self.assertEqual(result["nextStep"]["model"], "pixelnet-blocks")
        self.assertEqual(result["nextStep"]["placement"]["slot"], 1)
        self.assertEqual(result["nextStep"]["step"], 2)
        student.choose.assert_called_once()
        self.drag.assert_called_once()

    def test_preview_switch_preserves_run_and_uses_cached_student(self):
        self.predict(False)
        with patch("pilot.block_live.PixelNetBlocks", return_value=Mock()) as load:
            load.return_value.choose.return_value = self.model.choose.return_value
            for i, key in enumerate(("pixelnet-blocks", "ppo", "pixelnet-blocks"), 2):
                result = self.session.observe(self.run, frame(), i, .01, model=key)
                self.assertEqual(result["model"], key)
                self.assertIsNone(result["ticket"])
            load.assert_called_once()
        self.drag.assert_not_called()

    def test_lookahead_requires_verified_state_and_fresh_commit(self):
        ticket = self.predict()["ticket"]
        self.session.commit(ticket, frame(), 2, .01)
        self.model.choose.return_value = dict(self.model.choose.return_value, slot=1)
        for t in (3, 4):
            result = self.session.verify(self.run, frame("animation"), t, lookahead=True)
            self.assertNotIn("nextStep", result)
            self.assertIsNone(self.session.pending)
        self.assertEqual(self.model.choose.call_count, 2)
        result = self.session.verify(self.run, frame(True, False), 5, lookahead=True)
        self.assertEqual(result["nextStep"]["step"], 2)
        self.assertEqual(self.model.choose.call_count, 2)
        with self.assertRaises(UnreadableBoard):
            self.session.commit(result["nextStep"]["ticket"], frame(), 6, .01)
        self.drag.assert_called_once()

    def test_changed_refill_discards_speculative_choice(self):
        before = read_board(Image.open(BytesIO(b64decode(frame()))))
        after = read_board(Image.open(BytesIO(b64decode(frame(True)))))
        last = replace(before, pieces=(before.pieces[0], (), ()))
        growing = replace(after, pieces=(after.pieces[0], ((0, 0),), after.pieces[2]))
        with patch("pilot.block_live.read_board", side_effect=[last, last, growing, after, after]):
            ticket = self.predict()["ticket"]
            self.session.commit(ticket, frame(), 2, .01)
            for t in (3, 4, 5):
                result = self.session.verify(self.run, frame(), t, lookahead=True)
            self.assertTrue(result["changed"])
            self.assertNotIn("nextStep", result)
            self.assertIsNone(self.session.pending)
            self.drag.assert_called_once()

    def test_changed_board_consumes_ticket(self):
        ticket = self.predict()["ticket"]
        for image in (frame(True), frame()):
            with self.assertRaises(ValueError):
                self.session.commit(ticket, image, 2, .01)
        self.drag.assert_not_called()

    def test_animation_after_verified_move_resumes_without_replaying(self):
        ticket = self.predict()["ticket"]
        self.session.commit(ticket, frame(), 2, .01)
        for t in range(3, 15):
            self.assertTrue(self.session.verify(self.run, frame("animation"), t)["unsettled"])
        self.assertTrue(self.session.verify(self.run, frame(True, False), 15)["changed"])
        with self.assertRaisesRegex(UnreadableBoard, "Unstable board cell"):
            self.session.observe(self.run, frame("animation", False), 16, .01)
        self.model.choose.assert_called_once()
        self.model.choose.return_value["slot"] = 1
        result = self.session.observe(self.run, frame(True, False), 17, .01)
        self.assertEqual(result["step"], 2)
        self.drag.assert_called_once()

    def test_unstable_commit_consumes_ticket(self):
        ticket = self.predict()["ticket"]
        with self.assertRaises(UnreadableBoard):
            self.session.commit(ticket, frame("animation"), 2, .01)
        with self.assertRaisesRegex(ValueError, "Expired drag"):
            self.session.commit(ticket, frame(), 3, .01)
        self.assertNotEqual(ticket, self.session.observe(self.run, frame(), 4, .01)["ticket"])
        self.drag.assert_not_called()

    def test_refill_waits_for_stable_shapes_and_recovers_late_animation(self):
        before = read_board(Image.open(BytesIO(b64decode(frame()))))
        after = read_board(Image.open(BytesIO(b64decode(frame(True)))))
        last = replace(before, pieces=(before.pieces[0], (), ()),
                       centers=(before.centers[0], None, None))
        growing = replace(after, pieces=(after.pieces[0], ((0, 0),), after.pieces[2]))
        with patch("pilot.block_live.read_board", side_effect=[
            last, last, growing, after, after, growing, growing, growing
        ]):
            ticket = self.predict()["ticket"]
            self.session.commit(ticket, frame(), 2, .01)
            for t in (3, 4):
                self.assertFalse(self.session.verify(self.run, frame(), t)["changed"])
            self.assertTrue(self.session.verify(self.run, frame(), 5)["changed"])
            with self.assertRaisesRegex(UnreadableBoard, "Confirming"):
                self.session.observe(self.run, frame(), 6, .01)
            with self.assertRaises(UnreadableBoard):
                self.session.observe(self.run, frame(), 6.05, .01)
            result = self.session.observe(self.run, frame(), 7, .01)
            self.assertEqual(result["step"], 2)
            self.assertEqual(self.model.choose.call_args.args[1], growing.pieces)
            self.drag.assert_called_once()

    def test_end_screen_after_drag_taps_once_then_waits_for_stable_board(self):
        ticket = self.predict()["ticket"]
        self.session.commit(ticket, frame(), 2, .01)
        self.assertEqual(self.session.verify(self.run, results(), 3)["reason"], "results_screen")
        replay = self.session.observe(self.run, results(), 4, .01)
        self.session.commit(replay["ticket"], results(), 5, .01)
        self.assertEqual(len(self.drag.call_args.args[0][0]), 1)
        self.assertFalse(self.session.verify(self.run, results(), 6)["changed"])
        self.assertFalse(self.session.verify(self.run, frame(), 7)["changed"])
        self.assertEqual(self.session.verify(self.run, frame(), 8)["reason"], "new_game")
        self.assertEqual(self.session.observe(self.run, frame(), 9, .01)["step"], 2)
        self.assertEqual(self.drag.call_count, 2)

    def test_results_preview_or_missing_triangle_never_taps(self):
        for armed in (False, True):
            run = self.session.start(armed, "blocks")["run"]
            ticket = self.session.observe(run, results(), 1, .01)["ticket"]
            if armed:
                with self.assertRaises(UnreadableBoard):
                    self.session.commit(ticket, results(False), 2, .01)
            else:
                self.assertIsNone(ticket)
        self.model.choose.assert_not_called()
        self.drag.assert_not_called()

    def test_foreground_guard(self):
        self.info.return_value = {"bundleId": "com.ketchapp.2048"}
        with self.assertRaises(UnreadableBoard):
            self.predict()
        self.assertIsNone(self.session.run)
        self.info.return_value = {"bundleId": BUNDLE}
        self.assertIsNotNone(self.predict()["ticket"])
        self.drag.assert_not_called()

    def test_interrupted_drag_needs_fresh_prediction(self):
        ticket = self.predict()["ticket"]
        self.drag.side_effect = GameNotForeground()
        with self.assertRaises(UnreadableBoard):
            self.session.commit(ticket, frame(), 2, .01)
        self.info.return_value = {}
        with self.assertRaises(UnreadableBoard):
            self.session.observe(self.run, frame(), 3, .01)
        self.model.choose.assert_called_once()
        self.info.return_value = {"bundleId": BUNDLE}
        with self.assertRaisesRegex(ValueError, "Board changed"):
            self.session.observe(self.run, frame(True), 4, .01)
        retry = self.session.observe(self.run, frame(), 5, .01)
        self.assertNotEqual(ticket, retry["ticket"])
        self.drag.assert_called_once()

    def test_ambiguous_dispatch_failure_is_not_retried(self):
        ticket = self.predict()["ticket"]
        self.drag.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.session.commit(ticket, frame(), 2, .01)
        self.assertFalse(self.session.waiting_for_game)
        with self.assertRaises(ValueError):
            self.session.commit(ticket, frame(), 3, .01)
        self.drag.assert_called_once()

    def test_classic_compact_tray_and_thin_row_seam(self):
        image = Image.new("RGB", (300, 651), (56, 80, 145))
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 152, 283, 419), fill=(35, 44, 74))
        draw.line((16, 286, 283, 286), fill=(56, 80, 145))
        draw.rectangle((48, 490, 77, 504), fill="cyan")
        draw.rectangle((112, 490, 186, 504), fill="violet")
        draw.rectangle((215, 475, 229, 519), fill="blue")
        draw.rectangle((215, 505, 259, 519), fill="blue")
        board = read_board(image)
        self.assertEqual(list(map(len, board.pieces)), [2, 5, 5])
        self.assertEqual(board.pieces[2], ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2)))

        # The blue L clears the last row when the finger stops short of the target.
        view = Viewport.fit((393, 852), portrait=True)
        path = board.path(dict(slot=2, row=5, col=1), view, 2.25)
        x, y = view.project(path[-1], (393, 852))
        self.assertAlmostEqual(x, 191, delta=3)
        self.assertAlmostEqual(y, 602, delta=3)

    def test_shaded_five_cell_bar_and_square_after_refill(self):
        image = Image.new("RGB", (300, 651), (56, 80, 145))
        draw = ImageDraw.Draw(image)
        draw.rectangle((16, 152, 283, 419), fill=(35, 44, 74))
        draw.rectangle((55, 460, 69, 534), fill="cyan")
        for top in range(460, 535, 15):
            draw.rectangle((143, top, 157, top+7), fill=(65, 195, 60))
            draw.rectangle((143, top+8, 157, top+14), fill=(32, 155, 55))
        draw.rectangle((215, 475, 259, 519), fill=(196, 48, 48))
        shapes = read_board(image).pieces
        bar = tuple((r, 0) for r in range(5))
        square = tuple((r, c) for r in range(3) for c in range(3))
        self.assertEqual(shapes, (bar, bar, square))

    def test_no_board(self):
        with self.assertRaises(ValueError):
            read_board(Image.new("RGB", (300, 652), "blue"))
