from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import av
from av.video.reformatter import VideoReformatter
from imageio_ffmpeg import get_ffmpeg_exe

from ntsc_video_filter.__main__ import transcode


def ffmpeg(*args):
    subprocess.run([get_ffmpeg_exe(), "-v", "error", "-nostdin", *args], check=True, capture_output=True)


def inspect_media(path):
    with av.open(str(path)) as container:
        streams = [(s.type, s.codec.canonical_name if s.codec else None, s.language) for s in container.streams]
        video = container.streams.video[0]
        picture = (video.width, video.height, video.pix_fmt, video.profile, video.sample_aspect_ratio or 1)
        payloads = {s.index: sha256() for s in container.streams if s.index != video.index}
        for packet in container.demux():
            if packet.stream.index in payloads:
                payloads[packet.stream.index].update(bytes(packet))
        return streams, picture, [h.digest() for h in payloads.values()], container.chapters()


class FormatTest(unittest.TestCase):
    def test_reuses_separate_color_converters_for_bt709(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "bt709.mp4"
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x64:r=25", "-frames:v", "3", "-c:v", "libx264",
                   "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_trc", "bt709",
                   "-color_primaries", "bt709", str(source))
            converters = [Mock(wraps=VideoReformatter()) for _ in range(2)]
            with patch("ntsc_video_filter.__main__.VideoReformatter", side_effect=converters):
                transcode(source, Path(tmp) / "out.mp4", native=False, static=False, comb=False, device="cpu")
            for converter, fmt in zip(converters, ("rgb24", "yuv420p"), strict=True):
                self.assertEqual([call.kwargs["format"] for call in converter.reformat.call_args_list], [fmt] * 3)

    def test_keep_container_video_and_audio(self):
        with TemporaryDirectory() as tmp:
            for ext, video, audio in (("MP4", "libx264", "aac"), ("avi", "mpeg4", "pcm_s16le"),
                                      ("webm", "libvpx-vp9", "libopus")):
                with self.subTest(ext=ext):
                    path = Path(tmp) / ("sample." + ext)
                    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x64:r=25:d=0.4", "-f", "lavfi",
                           "-i", "sine=duration=0.4", "-c:v", video, "-c:a", audio, str(path))
                    subprocess.run([sys.executable, "-m", "ntsc_video_filter", path, "--device", "cpu"],
                                   capture_output=True, check=True)
                    self.assertEqual(inspect_media(path), inspect_media(path.with_name("sample.ntsc." + ext)))

    def test_matroska_subtitles_chapters_and_non_square_pixels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.mkv"
            subs = Path(tmp) / "captions.srt"
            subs.write_text("1\n00:00:00,040 --> 00:00:00,300\nTest\n", encoding="utf-8")
            info = Path(tmp) / "chapters.txt"
            info.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=400\ntitle=Part 1\n")
            ffmpeg("-f", "lavfi", "-i", "testsrc2=s=96x64:r=25:d=0.4", "-f", "lavfi",
                   "-i", "sine=duration=0.4", "-i", str(subs), "-i", str(info),
                   "-map", "0:v", "-map", "1:a", "-map", "2:s", "-map_chapters", "3",
                   "-vf", "setsar=4/3", "-c:v", "ffv1", "-c:a", "pcm_s16le", "-c:s", "srt",
                   "-metadata:s:s:0", "language=jpn", str(path))
            subprocess.run([sys.executable, "-m", "ntsc_video_filter", path, "--device", "cpu"],
                           capture_output=True, check=True)
            self.assertEqual(inspect_media(path), inspect_media(path.with_suffix(".ntsc.mkv")))
