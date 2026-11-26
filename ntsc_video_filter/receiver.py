"""NumPy port of app/minigame/ntsc.ts, using skirmish's compositeReception."""

from functools import lru_cache

import numpy as np


RESOLUTION, SHARPNESS = 0.12, 0.08
ARTIFACTS, FRINGING = -0.35, 0.5
BLEED, CHROMA_DELAY = 1.0, 2.8
LUMA = np.array([0.299, 0.587, 0.114])


def _decode(window, phase, comb):
    """Run the shader's twelve clocks for one left/centre/right RGB window."""
    y = window @ LUMA
    u = 0.492 * (window[..., 2] - y)
    v = 0.877 * (window[..., 0] - y)
    angles = (4 * phase - 2 + np.arange(12)) * (np.pi / 6)
    cs, sn = np.cos(angles), np.sin(angles)
    # Two clocks from the left pixel, eight from the centre, two from the right.
    pick = [0] * 2 + [1] * 8 + [2] * 2
    luma = y[..., pick]
    signal = luma + u[..., pick] * cs + v[..., pick] * sn
    centre = signal[..., 5].copy()
    detected_y = signal.mean(axis=-1)
    if comb:
        # The delayed previous line is 180 degrees out of phase.
        prev = [3] * 4 + [4] * 8
        previous = y[..., prev] - u[..., prev] * cs - v[..., prev] * sn
        detected_y = (centre + previous[..., 5]) / 2
        signal = (signal - previous) / 2
        luma = (luma - y[..., prev]) / 2
    chroma = signal + FRINGING * luma
    return np.stack((y[..., 1] + (1 + ARTIFACTS) * (detected_y - y[..., 1]),
                     chroma @ cs / 6, chroma @ sn / 6, centre), axis=-1)


@lru_cache(maxsize=2)
def _decoder_kernels(comb):
    # Each detector is linear. Precompute the response to each RGB component
    # for all three oscillator positions instead of allocating an 8× waveform.
    pixels = 5 if comb else 3
    basis = np.eye(pixels * 3).reshape(pixels * 3, pixels, 3) / 255
    return np.asarray([_decode(basis, phase, comb) for phase in range(3)], dtype=np.float32)


def _quantize(signal, bias):
    return (np.clip(np.rint(signal * 128 + bias), 0, 255) - bias) / 128


def _weights(values):
    return (values / (values[0] + 2 * values[1:].sum())).astype(np.float32)


def _horizontal(values, weights):
    radius = len(weights) - 1
    width = values.shape[1]
    pad = [(0, 0)] * values.ndim
    pad[1] = (radius, radius)
    edges = np.pad(values, pad, mode="edge")
    result = values * weights[0]
    for i, tap in enumerate(weights[1:], 1):
        result += tap * (edges[:, radius-i:radius-i+width] + edges[:, radius+i:radius+i+width])
    return result


_sigma = 0.22 + (1 + BLEED) * 0.67 + 1.2 * max(0, BLEED) ** 2
CHROMA_TAPS = _weights(np.exp(-0.5 * (np.arange(8) / _sigma) ** 2))
_cutoff = 0.68 + 0.32 * RESOLUTION
LUMA_TAPS = _weights(_cutoff * np.sinc(_cutoff * np.arange(5)) * np.sinc(np.arange(5) / 5))
LUMA_TAPS[:2] += np.array([0.36, -0.18]) * SHARPNESS


def _receive_block(rgb, previous, top, field):
    height, width = rgb.shape[:2]
    edges = np.pad(rgb, ((0, 0), (1, 1), (0, 0)), mode="edge")
    neighbours = [edges[:, :-2], rgb, edges[:, 2:]]
    if previous is not None:
        left = np.pad(previous, ((0, 0), (1, 0), (0, 0)), mode="edge")[:, :-1]
        neighbours.extend((left, previous))
    window = np.concatenate(neighbours, axis=2).astype(np.float32)
    kernels = _decoder_kernels(previous is not None)
    channels = np.empty((height, width, 4), dtype=np.float32)
    for row in range(min(height, 3)):
        for col in range(min(width, 3)):
            phase = (top + row + 2 * col + field // 4) % 3
            channels[row::3, col::3] = window[row::3, col::3] @ kernels[phase]
    y, u, v, centre = _quantize(channels, np.array([64, 128, 128, 64], np.float32)).transpose(2, 0, 1)

    uv = _horizontal(np.stack((u, v), axis=2), CHROMA_TAPS)
    phase = (top + np.arange(height)[:, None] + 2 * np.arange(width) + field // 4) % 3
    angles = (4 * np.arange(3) + 3) * np.pi / 6
    residual = centre - uv[..., 0] * np.cos(angles).astype(np.float32)[phase]
    residual -= uv[..., 1] * np.sin(angles).astype(np.float32)[phase]
    y = _quantize(y + (0.5 * (1 + ARTIFACTS)) * (residual - y), 64)
    uv = _quantize(uv, 128)

    y = _horizontal(y, LUMA_TAPS)
    lag = int(CHROMA_DELAY)
    fraction = CHROMA_DELAY - lag
    delayed = np.pad(uv, ((0, 0), (lag + 1, 0), (0, 0)), mode="edge")
    u, v = ((1 - fraction) * delayed[:, 1:1+width] + fraction * delayed[:, :width]).transpose(2, 0, 1)
    r, b = y + v / 0.877, y + u / 0.492
    g = (y - 0.299 * r - 0.114 * b) / 0.587
    return np.clip(np.rint(np.stack((r, g, b), axis=2) * 255), 0, 255).astype(np.uint8)


def composite(rgb, field=0, comb=False):
    """Filter a top-down RGB24 frame. The game alternates fields 0 and 4."""
    result = np.empty_like(rgb)
    # The first line always uses notch. Limit working memory on large videos.
    for start in range(0, len(rgb), 48):
        end = min(start + 48, len(rgb))
        if comb and start == 0:
            result[:1] = _receive_block(rgb[:1], None, 0, field)
            start = 1
        if start < end:
            previous = rgb[start-1:end-1] if comb else None
            result[start:end] = _receive_block(rgb[start:end], previous, start, field)
    return result
