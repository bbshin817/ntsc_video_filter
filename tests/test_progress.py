from io import StringIO
import unittest
from unittest.mock import patch

from ntsc_video_filter.__main__ import progress_line


class ProgressTest(unittest.TestCase):
    def test_terminal_reuses_and_clears_one_line(self):
        stream = StringIO()
        with (
            patch("sys.stderr", stream),
            patch.object(stream, "isatty", return_value=True),
            patch("ntsc_video_filter.__main__.monotonic", side_effect=[2, 2.1, 2.3]),
        ):
            with progress_line() as update:
                update(0, 60)
                update(5, 60)
                update(30, 60)
        _, first, second, cleared, end = stream.getvalue().split("\r")
        self.assertEqual(first.strip(), "0%  00:00:00 / 00:01:00")
        self.assertEqual(second.strip(), "50%  00:00:30 / 00:01:00")
        self.assertEqual(cleared, " " * len(second))
        self.assertEqual(end, "")

    def test_unknown_duration_and_interrupt(self):
        stream = StringIO()
        with patch("sys.stderr", stream), patch.object(stream, "isatty", return_value=True):
            with self.assertRaises(KeyboardInterrupt), progress_line() as update:
                update(3682, 0)
                raise KeyboardInterrupt
        self.assertEqual(stream.getvalue(), "\r01:01:22\r        \r")
