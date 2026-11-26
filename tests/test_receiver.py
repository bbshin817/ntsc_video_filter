from pathlib import Path
import unittest

import numpy as np

from ntsc_video_filter.receiver import composite


class ReceiverTest(unittest.TestCase):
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
