"""Select a matching muxer and encoder; remux the other streams unchanged."""

from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import av
from av.codec.codec import find_best_pix_fmt_of_list
from imageio_ffmpeg import get_ffmpeg_exe


def output_format(source, suffix):
    names = source.format.name.split(",")
    ext = suffix.lower().lstrip(".")
    if names[0] in {"hls", "dash", "smoothstreaming"}:
        raise ValueError("複数ファイルを参照する配信プレイリストは、単一の動画ファイルとして保存できません。")
    if names[0] == "mpegvideo":
        return source.streams.video[0].codec.canonical_name
    # MOV/MP4 and Matroska/WebM share demuxers but have distinct muxers.
    if "mov" in names:
        if ext in {"mov", "mp4", "3gp", "3g2", "psp"}:
            return ext
        if ext in {"m4v", "m4a"}:
            return "ipod"
        return "mov" if source.metadata.get("major_brand", "").strip() == "qt" else "mp4"
    if "matroska" in names:
        return "webm" if ext == "webm" else "matroska"
    for name in names:
        try:
            return av.format.ContainerFormat(name, "w").name
        except ValueError:
            continue
    raise ValueError(f"入力コンテナ {source.format.name} の書き出しに対応していません。")


def video_track(dest, video, first, rate):
    source = video.codec_context
    family = source.codec.canonical_name
    name = "libx264rgb" if family == "h264" and first.format.is_rgb else family
    try:
        codec = av.Codec(name, "w")
    except av.codec.codec.UnknownCodecError as exc:
        raise ValueError(f"入力映像と同じ {family} のエンコーダーがありません。") from exc
    track = dest.add_stream(codec.name, rate=rate)
    track.width, track.height = first.width, first.height
    track.pix_fmt = first.format.name
    if codec.video_formats and first.format.name not in {f.name for f in codec.video_formats}:
        alpha = any(c.is_alpha for c in first.format.components)
        best, _ = find_best_pix_fmt_of_list(codec.video_formats, first.format, has_alpha=alpha)
        track.pix_fmt = best.name
    if source.profile:
        track.codec_context.profile = source.profile
    if source.level > 0:
        track.codec_context.level = source.level
    if source.codec_tag.strip("\x00"):
        track.codec_context.codec_tag = source.codec_tag
    if source.bit_rate and source.bit_rate > 0:
        track.bit_rate = source.bit_rate
    if name == "libx264rgb":
        track.options = {"crf": "0", "preset": "veryfast"}
    elif codec.name in {"libx264", "libx265"}:
        options = {"x265-params": "log-level=error"} if codec.name == "libx265" else {}
        if not source.bit_rate:
            options["crf"] = "16"
        track.options = options
    track.color_trc = first.color_trc
    track.color_primaries = first.color_primaries
    track.colorspace = first.colorspace
    track.color_range = first.color_range
    track.codec_context.sample_aspect_ratio = video.sample_aspect_ratio or Fraction(1)
    matrix = first.side_data.get("DISPLAYMATRIX")
    if matrix is not None:
        track.set_display_matrix(memoryview(bytes(matrix)).cast("i").tolist())
    track.time_base = video.time_base
    codec_base = video.time_base
    if codec.frame_rates:
        codec_base = 1 / min(codec.frame_rates, key=lambda fps: abs(fps - rate))
    elif family == "mpeg4" and codec_base.denominator > 65535:
        codec_base = Fraction(1, 60000)
    track.codec_context.time_base = codec_base
    track.codec_context.flags |= av.codec.context.Flags.frame_duration
    return track


def copy_packet(dest, packet, track, origin):
    if not packet.size:
        return
    if packet.time_base:
        offset = round(origin / packet.time_base)
        if packet.pts is not None:
            packet.pts -= offset
        if packet.dts is not None:
            packet.dts -= offset
    packet.stream = track
    dest.mux(packet)


@contextmanager
def media_output(source, video, output, muxer):
    # FFmpeg CLI can copy auxiliary streams (including MOV timecode) and set
    # Matroska's container-level display dimensions. PyAV lacks these setters.
    sar = video.sample_aspect_ratio or Fraction(1)
    auxiliary = any(s.type not in {"audio", "video"} or
                    (s.type == "video" and s.index != video.index) for s in source.streams)
    if not auxiliary and not (muxer in {"matroska", "webm"} and sar != 1):
        yield output
        return
    with TemporaryDirectory(dir=output.parent) as directory:
        filtered = Path(directory) / ("filtered" + output.suffix)
        yield filtered
        origin = (source.start_time or 0) / av.time_base
        cmd = [shutil.which("ffmpeg") or get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-copyts", "-copy_unknown",
               "-itsoffset", f"{-origin:.6f}", "-i", source.name, "-i", str(filtered)]
        for stream in source.streams:
            cmd.extend(("-map", "1:V:0" if stream.index == video.index else f"0:{stream.index}"))
        dar = Fraction(video.width, video.height) * sar
        cmd.extend(("-map_metadata", "0", "-map_chapters", "0", "-c", "copy",
                    f"-aspect:{video.index}", f"{dar.numerator}:{dar.denominator}",
                    "-f", muxer, str(output)))
        result = subprocess.run(cmd, stderr=subprocess.PIPE)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace").strip() or "FFmpeg の多重化に失敗しました。")
