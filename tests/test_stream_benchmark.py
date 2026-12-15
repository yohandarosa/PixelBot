import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pilot import stream_benchmark as bench


class StreamBenchmarkTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.report = Path(folder.name) / "report.json"
        self.original = dict(zip(bench.KEYS, (8, 80, 35, False)))
        self.writes = []

    def wda(self, path, body=None):
        self.assertEqual(path, "/session/test/appium/settings")
        if body is None:
            return dict(self.original, unrelated=True)
        self.writes.append(body["settings"])
        return self.writes[-1]

    def compare(self, probe):
        with patch.object(bench, "request", self.wda), patch.object(bench, "measure", side_effect=probe):
            with redirect_stdout(io.StringIO()):
                return bench.compare("/session/test/appium/settings", self.report)

    def test_restore_animation_wait_on_interruption(self):
        self.original["animationCoolOffTimeout"] = 2
        with patch.object(bench, "request", self.wda), self.assertRaises(KeyboardInterrupt):
            with bench.temporary_settings("/session/test/appium/settings", ("animationCoolOffTimeout",)):
                raise KeyboardInterrupt
        self.assertEqual(self.writes, [self.original])

    def test_profiles_and_restoration(self):
        metrics = dict(width=1278, height=589, receivedFPS=17, decoded=255, received=255,
                       arrivalGapMS=dict(p95=70, maximum=150), decodeMS=dict(median=5))
        results = self.compare([metrics] * 3)
        self.assertEqual([tuple(row[k] for k in bench.KEYS) for row in self.writes[:-1]],
                         [(10, 100, 25, True), (20, 50, 50, True), (30, 50, 30, True)])
        self.assertEqual(self.writes[-1], self.original)
        self.assertEqual(json.loads(self.report.read_text())["profiles"], results)
        with redirect_stdout(io.StringIO()) as output:
            bench.summary(results)
        self.assertIn("1278x589", output.getvalue())

    def test_interruption_restores_settings_and_keeps_completed_profile(self):
        with self.assertRaises(KeyboardInterrupt):
            self.compare([dict(width=2556, height=1178), KeyboardInterrupt()])
        self.assertEqual(self.writes[-1], self.original)
        self.assertEqual(len(json.loads(self.report.read_text())["profiles"]), 1)

    def test_unconfirmed_settings_rejected(self):
        with patch.object(bench, "request", return_value=self.original):
            with self.assertRaises(RuntimeError):
                bench.configure("test", {bench.FPS: 30})

    def test_active_session_reused(self):
        with patch.object(bench, "urlopen", return_value=io.BytesIO(b'{"sessionId":"test","value":{"ready":true}}')):
            self.assertEqual(bench.settings_path(), "/session/test/appium/settings")

    @patch.object(bench, "sleep")
    @patch.object(bench, "request")
    def test_waits_for_runner_without_retrying_session_creation(self, request, sleep):
        request.return_value = {"sessionId": "new"}
        replies = [ConnectionResetError(54, "reset"), io.BytesIO(b'{"value":{"ready":false}}'),
                   io.BytesIO(b'{"value":{"ready":true}}')]
        with patch.object(bench, "urlopen", side_effect=replies), redirect_stdout(io.StringIO()):
            self.assertEqual(bench.settings_path(), "/session/new/appium/settings")
        request.assert_called_once()
        self.assertEqual(sleep.call_count, 2)

    def test_unavailable_runner_reports_recovery(self):
        with patch.object(bench, "urlopen", side_effect=ConnectionResetError()):
            with self.assertRaisesRegex(RuntimeError, "Cmd-U"):
                bench.settings_path(timeout=0)
