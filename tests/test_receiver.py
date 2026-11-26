from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ntsc_video_filter.receiver import composite
from ntsc_video_filter.gpu import GPUUnavailable, receiver


class ReceiverTest(unittest.TestCase):
    def test_gpu_against_game_webgl(self):
        with np.load(Path(__file__).with_name("webgl.npz")) as fixture:
            rgb = fixture["rgb"]
            try:
                with receiver((rgb.shape[1], rgb.shape[0]), "gpu") as render:
                    for index, expected in enumerate(fixture["reference"]):
                        actual = render(rgb, (index % 2) * 4, index >= 2)
                        delta = np.abs(actual.astype(int) - expected)
                        self.assertLessEqual(delta.max(), 3)
                        self.assertLess(delta.mean(), 0.01)
            except GPUUnavailable as exc:
                self.skipTest(str(exc))

    def test_auto_without_gpu(self):
        rgb = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
        with patch("ntsc_video_filter.gpu._context", side_effect=GPUUnavailable("no GPU")):
            with receiver((5, 3), "auto") as render:
                np.testing.assert_array_equal(render(rgb, 4, True), composite(rgb, 4, True))
            with self.assertRaises(GPUUnavailable), receiver((5, 3), "gpu"):
                pass

    def test_against_game_webgl(self):
        # Captured before encoding from ntsc.ts at 7aaae79, with compositeReception.
        with np.load(Path(__file__).with_name("webgl.npz")) as fixture:
            for index, expected in enumerate(fixture["reference"]):
                comb, field = index >= 2, (index % 2) * 4
                with self.subTest(comb=comb, field=field):
                    actual = composite(fixture["rgb"], field, comb)
                    delta = np.abs(actual.astype(int) - expected)
                    self.assertLessEqual(delta.max(), 3)
                    self.assertLess(delta.mean(), 0.01)
