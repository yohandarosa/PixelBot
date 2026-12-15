from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw, ImageFont

from pilot.digits import Labels
from pilot.tile_ocr import VisionReader
from pilot.tiles import PALETTE, UnreadableBoard, read_grid


def board(color):
    image = Image.new("RGB", (590, 1280), (187, 174, 160))
    draw = ImageDraw.Draw(image)
    for i in range(16):
        x, y = round(92 + (i % 4)*135.5), round(478 + (i // 4)*135.5)
        draw.rectangle((x-59, y-59, x+59, y+59), fill=color if i < 2 else PALETTE[0])
        if i < 2:
            text = ("64", "128")[i]
            font = ImageFont.load_default(size=40)
            a, b, c, d = draw.textbbox((0, 0), text, font=font)
            draw.text((x-(a+c)//2, y-(b+d)//2), text, fill="white", font=font)
    return image


class DigitTests(TestCase):
    def test_labels_survive_unknown_background(self):
        labels = Labels()
        samples = []
        for value in (64, 128):
            cells = []
            read_grid(board(PALETTE[value]), labels=Labels(), samples=cells)
            samples.append(cells[0 if value == 64 else 1])
        labels.learn(samples)
        self.assertEqual(read_grid(board((80, 90, 100)), labels=labels)[0], (64, 128, 0, 0))
        with self.assertRaisesRegex(UnreadableBoard, "disagree"):
            read_grid(board(PALETTE[32]), labels=labels)

    def test_new_label_is_read_once_then_matched(self):
        labels = Labels()
        labels.ocr = Mock(disabled=False, return_value=512)
        image = board(PALETTE[2048])
        image.paste(PALETTE[2], (169, 419, 287, 537))
        samples = []
        expected = ((512, 2, 0, 0),) + ((0, 0, 0, 0),)*3
        self.assertEqual(read_grid(image, labels=labels, samples=samples, expected=expected), expected)
        labels.learn(samples)
        for _ in range(10):
            self.assertEqual(read_grid(image, labels=labels), expected)
        labels.ocr.assert_called_once()

    def test_ocr_disagreement_cannot_override_a_merge(self):
        labels = Labels()
        labels.ocr = Mock(disabled=False, return_value=1024)
        with self.assertRaisesRegex(UnreadableBoard, "Vision disagrees"):
            read_grid(board(PALETTE[2048]), labels=labels, expected=((512, 2, 0, 0),)*4)

    def test_slow_reader_disables_itself(self):
        with patch("pilot.tile_ocr.subprocess.Popen") as popen, patch("atexit.register"):
            reader = VisionReader("unused")
            popen.return_value.poll.return_value = None
            with patch.object(reader, "read", side_effect=TimeoutError):
                self.assertIsNone(reader(board(PALETTE[512]), 92, 478, PALETTE[512]))
            self.assertTrue(reader.disabled)
            popen.return_value.kill.assert_called_once()
