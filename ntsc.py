"""Build the FFmpeg equivalent of the game's three composite receiver passes."""

from math import cos, exp, pi, sin, tau


# app/minigame/skirmish/stage.ts — compositeReception
RESOLUTION, SHARPNESS = 0.12, 0.08
ARTIFACTS, FRINGING = -0.35, 0.5
BLEED, CHROMA_DELAY = 1.0, 2.8
LUMA = (0.299, 0.587, 0.114)


def sample(channel, offset=0):
    x = f"X{offset:+d}" if offset else "X"
    return f"{channel}({x},Y)"


def weighted(terms):
    return "+".join(f"({w:.14g})*({value})" for w, value in terms if abs(w) > 1e-14)


def select_phase(phase, values):
    a, b, c = values
    return f"st(0,{phase});if(eq(ld(0),0),{a},if(eq(ld(0),1),{b},{c}))"


def geq(**channels):
    # Match each WebGL RGBA8 write, including clipping and nearest rounding.
    return "geq=i=nearest:" + ":".join(
        f"{name}='clip(round({expr}),0,255)'" for name, expr in channels.items()
    )


def decode_pixel(rgb, phase):
    """Separate a twelve-clock notch window spanning left, centre and right."""
    yuv = []
    for r, g, b in rgb:
        y = LUMA[0] * r + LUMA[1] * g + LUMA[2] * b
        yuv.append((y, 0.492 * (b - y), 0.877 * (r - y)))

    luma = u = v = centre = 0.0
    for clock in range(12):
        y, cb, cr = yuv[0 if clock < 2 else 1 if clock < 10 else 2]
        angle = (4 * phase - 2 + clock) * tau / 12
        cs, sn = cos(angle), sin(angle)
        signal = y + cb * cs + cr * sn
        if clock == 5:
            centre = signal
        luma += signal / 12
        u += (signal + FRINGING * y) * cs / 6
        v += (signal + FRINGING * y) * sn / 6
    clean = yuv[1][0]
    return clean + (1 + ARTIFACTS) * (luma - clean), u, v, centre


def decoder(phase):
    # The decoder is linear. Compute its nine RGB coefficients per phase once.
    taps = [sample(c, dx) for dx in (-1, 0, 1) for c in "rgb"]
    phases = []
    for oscillator in range(3):
        columns = []
        for component in range(9):
            rgb = [[0.0] * 3 for _ in range(3)]
            rgb[component // 3][component % 3] = 128 / 255
            columns.append(decode_pixel(rgb, oscillator))
        phases.append([weighted(zip(row, taps)) for row in zip(*columns)])

    channels = {}
    for name, bias, values in zip("rgba", (64, 128, 128, 64), zip(*phases)):
        channels[name] = select_phase(phase, [f"{bias}+{value}" for value in values])
    return geq(**channels)


def horizontal(channel, weights):
    total = weights[0] + 2 * sum(weights[1:])
    terms = [(weights[0] / total, sample(channel))]
    for dx, weight in enumerate(weights[1:], 1):
        terms.append((weight / total, f"{sample(channel, -dx)}+{sample(channel, dx)}"))
    return weighted(terms)


def chroma_filter(phase):
    sigma = 0.22 + (1 + BLEED) * 0.67 + 1.2 * max(0, BLEED) ** 2
    weights = [exp(-0.5 * (i / sigma) ** 2) for i in range(8)]
    u, v = (horizontal(ch, weights) for ch in "gb")
    angles = [(4 * i + 3) * tau / 12 for i in range(3)]
    remodulated = [weighted([(cos(a), "ld(1)"), (sin(a), "ld(2)")]) for a in angles]
    # Keep unrounded chroma for the residual, just as in the second shader.
    residual = f"st(1,({u})-128);st(2,({v})-128);" + select_phase(phase, remodulated)
    mix = 0.5 * (1 + ARTIFACTS)
    y = weighted([(1 - mix, sample("r")), (mix, f"{sample('alpha')}-({residual})")])
    return geq(r=y, g=u, b=v)


def display():
    def sinc(x):
        return sin(pi * x) / (pi * x) if x else 1.0

    cutoff = 0.68 + 0.32 * RESOLUTION
    weights = [cutoff * sinc(cutoff * i) * sinc(i / 5) for i in range(5)]
    # The sharpness shelf has zero sum.
    shelf = 0.36 * SHARPNESS * (weights[0] + 2 * sum(weights[1:]))
    weights[0] += shelf
    weights[1] -= shelf / 2
    y = f"({horizontal('r', weights)})-64"

    def delayed(channel):
        taps = [(max(0, 1 - abs(i - CHROMA_DELAY)), sample(channel, -i)) for i in range(4)]
        return f"({weighted(taps)})-128"

    u, v = delayed("g"), delayed("b")
    rgb = {}
    for name, cu, cv in (
        ("r", 0, 1 / 0.877),
        ("g", -LUMA[2] / (LUMA[1] * 0.492), -LUMA[0] / (LUMA[1] * 0.877)),
        ("b", 1 / 0.492, 0),
    ):
        rgb[name] = f"255/128*({weighted([(1, y), (cu, u), (cv, v)])})"
    return geq(**rgb)


def composite_filter(static_phase=False):
    field = "0" if static_phase else "mod(floor(T*60+1e-9),2)"
    phase = f"mod(2*X+Y+{field},3)"
    return ",".join(("format=gbrap", decoder(phase), chroma_filter(phase), display(), "format=gbrp"))
