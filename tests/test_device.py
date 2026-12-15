from unittest import TestCase
from unittest.mock import patch

from pilot.geometry import Viewport
from pilot.device import perform


class DeviceTests(TestCase):
    @patch("pilot.device.request")
    def test_native_drag_velocity_uses_projected_points_per_second(self, request):
        request.side_effect = [{"bundleId": "game"}, {"width": 1280, "height": 720}, None]
        perform([[(10, 20), (70, 100)]], "test", None, bundle="game",
                pickup_ms=80, release_ms=140, segment_ms=200, native=True)
        request.assert_called_with("/session/test/wda/pressAndDragWithVelocity",
                                   dict(fromX=10, fromY=20, toX=70, toY=100,
                                        pressDuration=.08, velocity=500, holdDuration=.14))

    @patch("pilot.device.request")
    def test_native_failure_never_falls_back_to_another_touch(self, request):
        request.side_effect = [{"bundleId": "game"}, {"width": 1280, "height": 720},
                               TimeoutError()]
        with self.assertRaises(TimeoutError):
            perform([[(10, 20), (70, 100)]], "test", None, bundle="game", native=True)
        self.assertEqual(request.call_count, 3)

    @patch("pilot.device.request")
    def test_wrong_app_blocks_input(self, request):
        request.return_value = {"bundleId": "other"}
        with self.assertRaises(RuntimeError):
            perform([[(1, 2)]], "test", None, bundle="game")
        request.assert_called_once()

    @patch("pilot.device.request")
    def test_drag_in_window_points(self, request):
        request.side_effect = [{"bundleId": "game"}, {"width": 852, "height": 393}, None]
        perform([[(0, 65), (1279, 654)]], "test", None, bundle="game")
        route, body = request.call_args.args
        self.assertEqual(route, "/session/test/actions")
        events = body["actions"][0]["actions"]
        self.assertEqual((events[2]["x"], events[2]["y"]), (851, 392))
        self.assertEqual(events[-1]["type"], "pointerUp")

    def test_padding_and_edges_match_wide_retina_capture(self):
        view = Viewport.fit((2556, 1179))
        self.assertEqual(view, Viewport(0, 65, 1280, 590))
        self.assertEqual(view.project((640, 360), (852, 393)), (426, 196))

    def test_side_padding_and_unpadded_canvas(self):
        view = Viewport.fit((1024, 768))
        self.assertEqual(view, Viewport(160, 0, 960, 720))
        self.assertEqual(view.project((160, 0), (1024, 768)), (0, 0))
        self.assertEqual(Viewport.fit((1920, 1080)), Viewport(0, 0, 1280, 720))

    @patch("pilot.device.request")
    def test_drag_into_padding_never_sends_partial_input(self, request):
        request.side_effect = [{"bundleId": "game"}, {"width": 852, "height": 393}]
        with self.assertRaisesRegex(ValueError, "padding"):
            perform([[(640, 360), (640, 64)]], "test", None, bundle="game")
        self.assertEqual(request.call_count, 2)

    @patch("pilot.device.request")
    def test_changed_window_blocks_input(self, request):
        request.side_effect = [{"bundleId": "game"}, {"width": 852, "height": 393}]
        with self.assertRaisesRegex(ValueError, "aspect"):
            perform([[(640, 360)]], "test", Viewport.fit((1280, 720)), bundle="game")
        self.assertEqual(request.call_count, 2)
