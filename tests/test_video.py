from fractions import Fraction
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np


class VideoTest(unittest.TestCase):
    def test_vfr_lossless_output_against_webgl(self):
        times = [0, 17, 50, 68]
        with TemporaryDirectory() as work, np.load(Path(__file__).with_name("webgl.npz")) as fixture:
            source = Path(work) / "入力 clip.nut"
            height, width = fixture["rgb"].shape[:2]
            with av.open(str(source), "w") as container:
                stream = container.add_stream("rawvideo", rate=60)
                stream.width, stream.height, stream.pix_fmt = width, height, "rgb24"
                stream.codec_context.time_base = Fraction(1, 1000)
                for stamp in times:
                    frame = av.VideoFrame.from_ndarray(fixture["rgb"], format="rgb24")
                    frame.time_base, frame.pts = Fraction(1, 1000), stamp
                    container.mux(stream.encode(frame))
                container.mux(stream.encode(None))
            target = source.with_suffix(".ntsc.nut")
            args = [sys.executable, "-m", "ntsc_video_filter", str(source), "--separation", "comb"]
            converted = subprocess.run(args, capture_output=True, check=True, text=True)
            self.assertEqual(converted.stdout.splitlines(), [str(target)])
            self.assertEqual(converted.stderr, "")
            with av.open(str(target)) as encoded:
                self.assertEqual(encoded.streams.video[0].codec.canonical_name, "rawvideo")
                frames = list(encoded.decode(video=0))
                self.assertEqual([f.pts * f.time_base * 1000 for f in frames], times)
                for frame, stamp in zip(frames, times, strict=True):
                    expected = fixture["reference"][2 + (stamp * 60 // 1000) % 2]
                    delta = np.abs(frame.to_ndarray(format="rgb24").astype(int) - expected)
                    self.assertLessEqual(delta.max(), 3)
                    self.assertLess(delta.mean(), 0.01)
            before = target.read_bytes()
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(target.read_bytes(), before)
