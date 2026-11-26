"""Video I/O and CLI for the composite receiver."""

import argparse
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from math import sqrt
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import av
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc, VideoReformatter
import numpy as np

from .gpu import GPUError, receiver
from .media import copy_packet, media_output, output_format, video_track


def video_stream(container):
    for stream in container.streams.video:
        if not stream.disposition & av.stream.Disposition.attached_pic:
            return stream
    raise ValueError("映像トラックがありません。")


def orientation(frame):
    matrix = frame.side_data.get("DISPLAYMATRIX")
    if matrix is None:
        return False, False, False
    matrix = np.frombuffer(bytes(matrix), np.int32)
    a, b, c, d = matrix[[0, 1, 3, 4]]
    # Apply orthogonal camera transforms in display space while filtering.
    if a == d == 0:
        return True, b < 0, c < 0
    if b == c == 0:
        return False, d < 0, a < 0
    return False, False, False


def signal_size(width, height, native):
    pitch = 1 if native else max(1, min((height / 400) ** 0.95, 2.6 * sqrt(height / 1080)))
    return max(1, int(width / pitch + 0.5)), max(1, int(height / pitch + 0.5))


def filter_frame(frame, size, transform, field, comb, render, input_reformatter):
    swap, flip_y, flip_x = transform
    w, h = size
    source = input_reformatter.reformat(
        frame, width=h if swap else w, height=w if swap else h, format="rgb24", interpolation="AREA",
        dst_color_trc=ColorTrc.IEC61966_2_1, dst_color_primaries=ColorPrimaries.BT709,
    )
    rgb = source.to_ndarray()
    if swap:
        rgb = rgb.swapaxes(0, 1)
    if flip_y:
        rgb = rgb[::-1]
    if flip_x:
        rgb = rgb[:, ::-1]
    rgb = render(rgb, field, comb)
    if flip_x:
        rgb = rgb[:, ::-1]
    if flip_y:
        rgb = rgb[::-1]
    if swap:
        rgb = rgb.swapaxes(0, 1)
    return av.VideoFrame.from_ndarray(rgb, format="rgb24")


def output_frame(rendered, original, track, output_reformatter):
    alpha = next((c for c in original.format.components if c.is_alpha), None)
    if alpha and any(c.is_alpha for c in track.format.components):
        rgba = "rgba64le" if alpha.bits > 8 else "rgba"
        pixels = rendered.reformat(width=track.width, height=track.height, format=rgba,
                                   interpolation="BILINEAR").to_ndarray().copy()
        pixels[..., 3] = original.reformat(width=track.width, height=track.height, format=rgba).to_ndarray()[..., 3]
        rendered = av.VideoFrame.from_ndarray(pixels, format=rgba)
    rendered.color_trc = ColorTrc.IEC61966_2_1
    rendered.color_primaries = ColorPrimaries.BT709
    rendered.color_range = ColorRange.JPEG
    full_range = track.format.is_rgb or track.pix_fmt.startswith(("gray", "yuvj"))
    output_range = track.color_range or (ColorRange.JPEG if full_range else ColorRange.MPEG)
    return output_reformatter.reformat(
        rendered, width=track.width, height=track.height, format=track.pix_fmt,
        dst_colorspace=track.colorspace, dst_color_range=output_range,
        dst_color_trc=track.color_trc, dst_color_primaries=track.color_primaries, interpolation="BILINEAR",
    )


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
        muxer = output_format(probe, path.suffix)
    size = signal_size(width, height, native)

    with receiver(size, device) as render, av.open(str(path)) as source, ExitStack() as files:
        video = video_stream(source)
        encoded_path = files.enter_context(media_output(source, video, output, muxer))
        dest = files.enter_context(av.open(str(encoded_path), "w", format=muxer))
        rate = video.guessed_rate or video.average_rate or Fraction(30)
        tracks = {}
        streams = list(source.streams) if encoded_path == output else [video]
        for stream in streams:
            if stream.index == video.index:
                out = video_track(dest, video, first, rate)
            else:
                out = dest.add_stream_from_template(stream, opaque=True)
            out.metadata.update(stream.metadata)
            out.disposition = stream.disposition
            tracks[stream.index] = out
        track = tracks[video.index]
        dest.set_chapters(source.chapters())
        dest.metadata.update(source.metadata)
        origin = Fraction(source.start_time or 0, av.time_base)
        first_time = None
        next_time = origin
        total = video.duration * video.time_base if video.duration else Fraction(source.duration or 0, av.time_base)
        if progress:
            progress(0, total)
        # Keep each direction's swscale color tables across frames.
        input_reformatter = VideoReformatter()
        output_reformatter = VideoReformatter()
        for packet in source.demux(*streams):
            if packet.stream.index != video.index:
                copy_packet(dest, packet, tracks[packet.stream.index], origin)
                continue
            for frame in packet.decode():
                stamp = frame.pts * frame.time_base if frame.pts is not None else next_time
                duration = frame.duration * frame.time_base if frame.duration else 1 / rate
                next_time = stamp + duration
                if first_time is None:
                    first_time = stamp
                tick = (stamp - first_time) * 60
                field = 0 if static else (tick // 1 % 2) * 4
                rendered = filter_frame(frame, size, transform, field, comb, render, input_reformatter)
                rendered = output_frame(rendered, frame, track, output_reformatter)
                rendered.time_base = video.time_base
                rendered.pts = round((stamp - origin) / video.time_base)
                rendered.duration = max(1, round(duration / video.time_base))
                dest.mux(track.encode(rendered))
                if progress:
                    progress(next_time - (first_time if video.duration else origin), total)
        dest.mux(track.encode(None))


def main():
    parser = argparse.ArgumentParser(description="ゲームのNTSCコンポジット処理を動画に適用します。")
    parser.add_argument("input", type=Path, metavar="INPUT", help="入力動画")
    parser.add_argument("output", type=Path, nargs="?", metavar="OUTPUT", help="出力先（既定は 元の拡張子の前に .ntsc を追加）")
    parser.add_argument("--separation", choices=("notch", "comb"), default="notch", help="Y/C分離方式（既定は notch）")
    parser.add_argument("--static-phase", action="store_true", help="ドットクロールの位相を固定")
    parser.add_argument("--native-size", action="store_true", help="入力の各画素をそのまま信号の1画素にする")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto", help="信号処理の実行先（既定はGPU優先）")
    args = parser.parse_args()
    output = args.output or args.input.with_name(args.input.stem + ".ntsc" + args.input.suffix)
    if not args.input.is_file():
        parser.error(f"入力動画が見つかりません: {args.input}")
    if args.output and output.suffix.lower() != args.input.suffix.lower():
        parser.error("出力には入力動画と同じ拡張子を指定してください。")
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
