"""Video I/O and CLI for the composite receiver."""

import argparse
from contextlib import contextmanager
from fractions import Fraction
from math import sqrt
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import av
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc, Colorspace
import numpy as np

from .gpu import GPUError, receiver


def video_stream(container):
    for stream in container.streams.video:
        if not stream.disposition & av.stream.Disposition.attached_pic:
            return stream
    raise ValueError("映像トラックがありません。")


def orientation(frame):
    matrix = frame.side_data.get("DISPLAYMATRIX")
    if matrix is None:
        return False, False, False, None
    matrix = np.frombuffer(bytes(matrix), np.int32)
    a, b, c, d = matrix[[0, 1, 3, 4]]
    # Bake camera rotations and reflections before filtering horizontal lines.
    if a == d == 0:
        return True, b < 0, c < 0, None
    if b == c == 0:
        return False, d < 0, a < 0, None
    return False, False, False, matrix.tolist()


def signal_size(width, height, native):
    pitch = 1 if native else max(1, min((height / 400) ** 0.95, 2.6 * sqrt(height / 1080)))
    return max(1, int(width / pitch + 0.5)), max(1, int(height / pitch + 0.5))


def filter_frame(frame, size, transform, field, comb, render):
    swap, flip_y, flip_x, _ = transform
    w, h = size
    source = frame.reformat(width=h if swap else w, height=w if swap else h,
                            format="rgb24", interpolation="AREA",
                            dst_color_trc=ColorTrc.IEC61966_2_1, dst_color_primaries=ColorPrimaries.BT709)
    rgb = source.to_ndarray()
    if swap:
        rgb = rgb.swapaxes(0, 1)
    if flip_y:
        rgb = rgb[::-1]
    if flip_x:
        rgb = rgb[:, ::-1]
    return av.VideoFrame.from_ndarray(render(rgb, field, comb), format="rgb24")


def audio_tracks(source, dest, lossless):
    tracks = {}
    for stream in source.streams.audio:
        name = stream.codec_context.name
        copy = name in (dest.supported_codecs if lossless else {"aac", "mp3", "alac", "ac3", "eac3"})
        if copy:
            track = dest.add_stream_from_template(stream)
        else:
            rates = av.Codec("aac", "w").audio_rates
            rate = min(rates, key=lambda r: abs(r - (stream.codec_context.sample_rate or 48000)))
            track = dest.add_stream("aac", rate=rate)
            layout = stream.codec_context.layout
            name = {1: "mono", 2: "stereo"}.get(layout.nb_channels, layout.name)
            track.layout = "stereo" if layout.nb_channels > 8 or name.endswith(" channels") else name
            track.bit_rate = 96000 * track.layout.nb_channels
        track.metadata.update(stream.metadata)
        track.disposition = stream.disposition
        tracks[stream.index] = (track, copy)
    return tracks


def mux_audio(dest, packet, track, copy, origin):
    if copy:
        if packet.size and packet.dts is not None:
            offset = round(origin / packet.time_base)
            packet.dts -= offset
            if packet.pts is not None:
                packet.pts -= offset
            packet.stream = track
            dest.mux(packet)
    else:
        for samples in packet.decode():
            if samples.pts is not None:
                samples.pts -= round(origin / samples.time_base)
            dest.mux(track.encode(samples))


def timecode(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


@contextmanager
def progress_line():
    stream = sys.stderr
    if not stream.isatty():
        yield None
        return

    width = 0
    next_refresh = 0.0

    def update(position, total):
        nonlocal width, next_refresh
        now = monotonic()
        if now < next_refresh:
            return
        next_refresh = now + 0.25
        label = timecode(position)
        if total > 0:
            percent = min(100, max(0, int(100 * position / total)))
            label = f"{percent:3d}%  {label} / {timecode(total)}"
        try:
            columns = os.get_terminal_size(stream.fileno()).columns or 80
        except OSError:
            columns = 80
        width = min(max(width, len(label)), columns - 1)
        stream.write("\r" + label[:width].ljust(width))
        stream.flush()

    try:
        yield update
    finally:
        if width:
            stream.write("\r" + " " * width + "\r")
            stream.flush()


def transcode(path, output, native, static, comb, progress=None, device="auto"):
    # Inspect the first displayed frame before the muxer writes its stream headers.
    with av.open(str(path)) as probe:
        first = next(probe.decode(video_stream(probe)), None)
        if first is None:
            raise ValueError("映像フレームがありません。")
        transform = orientation(first)
        width, height = (first.height, first.width) if transform[0] else (first.width, first.height)
    size = signal_size(width, height, native)
    lossless = output.suffix.lower() == ".mkv"

    with receiver(size, device) as render, av.open(str(path)) as source, av.open(str(output), "w") as dest:
        video = video_stream(source)
        rate = video.guessed_rate or video.average_rate or Fraction(30)
        track = dest.add_stream("libx264rgb" if lossless else "libx264", rate=rate)
        track.width, track.height = width, height
        if lossless:
            track.pix_fmt = "rgb24"
            track.options = {"crf": "0", "preset": "veryfast"}
        else:
            track.pix_fmt = "yuv444p" if (width % 2 or height % 2) else "yuv420p"
            track.options = {"crf": "16"}
            track.colorspace = Colorspace.ITU709
            track.color_range = ColorRange.MPEG
        track.color_trc = ColorTrc.IEC61966_2_1
        track.color_primaries = ColorPrimaries.BT709
        sar = video.sample_aspect_ratio or Fraction(1)
        track.codec_context.sample_aspect_ratio = 1 / sar if transform[0] else sar
        if transform[3] is not None:
            track.set_display_matrix(transform[3])
        track.time_base = track.codec_context.time_base = video.time_base
        track.codec_context.flags |= av.codec.context.Flags.frame_duration
        audio = audio_tracks(source, dest, lossless)
        dest.metadata.update(source.metadata)
        origin = Fraction(source.start_time or 0, av.time_base)
        first_time = None
        next_time = origin
        total = video.duration * video.time_base if video.duration else Fraction(source.duration or 0, av.time_base)
        if progress:
            progress(0, total)
        for packet in source.demux(video, *source.streams.audio):
            if packet.stream.index != video.index:
                mux_audio(dest, packet, *audio[packet.stream.index], origin)
                continue
            for frame in packet.decode():
                stamp = frame.pts * frame.time_base if frame.pts is not None else next_time
                duration = frame.duration * frame.time_base if frame.duration else 1 / rate
                next_time = stamp + duration
                if first_time is None:
                    first_time = stamp
                tick = (stamp - first_time) * 60
                field = 0 if static else (tick // 1 % 2) * 4
                rendered = filter_frame(frame, size, transform, field, comb, render)
                rendered = rendered.reformat(width=width, height=height, format=track.pix_fmt,
                                             dst_colorspace=None if lossless else Colorspace.ITU709,
                                             interpolation="BILINEAR")
                rendered.time_base = video.time_base
                rendered.pts = round((stamp - origin) / video.time_base)
                rendered.duration = max(1, round(duration / video.time_base))
                dest.mux(track.encode(rendered))
                if progress:
                    progress(next_time - (first_time if video.duration else origin), total)
        dest.mux(track.encode(None))
        for out_audio, copy in audio.values():
            if not copy:
                dest.mux(out_audio.encode(None))


def main():
    parser = argparse.ArgumentParser(description="ゲームのNTSCコンポジット処理を動画に適用します。")
    parser.add_argument("input", type=Path, metavar="INPUT", help="入力動画")
    parser.add_argument("output", type=Path, nargs="?", metavar="OUTPUT", help="出力先（既定は 入力名.ntsc.mkv）")
    parser.add_argument("--separation", choices=("notch", "comb"), default="notch", help="Y/C分離方式（既定は notch）")
    parser.add_argument("--static-phase", action="store_true", help="ドットクロールの位相を固定")
    parser.add_argument("--native-size", action="store_true", help="入力の各画素をそのまま信号の1画素にする")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="信号処理の実行先（既定はGPU優先）")
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + ".ntsc.mkv")
    if not args.input.is_file():
        parser.error(f"入力動画が見つかりません: {args.input}")
    if output.suffix.lower() not in {".mp4", ".mkv"}:
        parser.error("出力の拡張子は .mkv または .mp4 を指定してください。")
    if output.exists():
        parser.error(f"出力ファイルが既にあります: {output}")
    try:
        with TemporaryDirectory(dir=output.parent) as work, progress_line() as progress:
            staged = Path(work) / ("video" + output.suffix.lower())
            transcode(args.input, staged, args.native_size, args.static_phase, args.separation == "comb", progress, args.device)
            # Publish a complete file, including when two runs choose the same name.
            output.touch(exist_ok=False)
            try:
                staged.replace(output)
            except OSError:
                output.unlink()
                raise
    except (OSError, ValueError, av.FFmpegError, GPUError) as error:
        parser.exit(1, f"変換に失敗しました: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "変換を中断しました。\n")
    print(output)


if __name__ == "__main__":
    main()
