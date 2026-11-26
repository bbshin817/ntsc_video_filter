"""Run the game's three shader passes in a windowless OpenGL context."""

from contextlib import ExitStack, contextmanager
from importlib.resources import files
import sys

import moderngl as gl
import numpy as np

from .receiver import ARTIFACTS, CHROMA_DELAY, CHROMA_TAPS, FRINGING, LUMA_TAPS, composite


class GPUError(RuntimeError):
    pass


class GPUUnavailable(GPUError):
    pass


def _context():
    errors = []
    backends = [{"backend": "egl"}, {}] if sys.platform.startswith("linux") else [{}]
    for backend in backends:
        try:
            ctx = gl.create_standalone_context(require=330, **backend)
        except Exception as exc:  # glcontext's platform backends raise plain Exception.
            errors.append(str(exc))
            continue
        renderer = ctx.info["GL_RENDERER"]
        if any(s in renderer.lower() for s in ("llvmpipe", "softpipe", "swiftshader", "software", "gdi generic")):
            errors.append(renderer)
            ctx.release()
            continue
        return ctx
    raise GPUUnavailable("OpenGL 3.3 GPU を利用できません: " + " / ".join(errors))


def _pipeline(resources, size):
    def own(obj):
        resources.callback(obj.release)
        return obj

    ctx = own(_context())
    ctx.disable_direct(0x0BD0)  # GL_DITHER, as in the game.
    shaders = files("ntsc_video_filter").joinpath("shaders")
    vertex = """#version 330
    const vec2 pos[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    void main() { gl_Position = vec4(pos[gl_VertexID], 0, 1); }
    """
    header = "#version 330\nout vec4 pixel;\n#define OUT pixel\n#define READ texture\n"
    common = shaders.joinpath("common.glsl").read_text(encoding="utf-8")
    textures = []
    for components in (3, 4, 4, 4):
        tex = own(ctx.texture(size, components, dtype="f1"))
        tex.filter = (gl.NEAREST, gl.NEAREST)
        tex.repeat_x = tex.repeat_y = False
        textures.append(tex)

    passes = []
    for index, name in enumerate(("decode", "chroma", "display")):
        fragment = shaders.joinpath(name + ".glsl").read_text(encoding="utf-8")
        program = own(ctx.program(vertex_shader=vertex, fragment_shader=header + common + fragment))
        program["source"] = 0
        program["size"] = size
        vao = own(ctx.vertex_array(program, []))
        fbo = own(ctx.framebuffer([textures[index + 1]]))
        passes.append((program, textures[index], vao, fbo))

    decoder, chroma, display = (p[0] for p in passes)
    decoder["leakage"] = (1 + ARTIFACTS, 1 + FRINGING)
    chroma["weights"].write(CHROMA_TAPS.tobytes())
    chroma["artifacts"] = 1 + ARTIFACTS
    display["weights"].write(LUMA_TAPS.tobytes())
    display["colourTaps"] = tuple(max(0, 1 - abs(i - CHROMA_DELAY)) for i in range(4))
    width, height = size
    output = passes[-1][3]

    def render(rgb, field, comb):
        textures[0].write(np.ascontiguousarray(rgb), alignment=1)
        decoder["comb"] = comb
        decoder["field"] = chroma["field"] = field
        for _, tex, vao, target in passes:
            target.use()
            tex.use(0)
            vao.render(vertices=3)
        # Readback row zero is already the top source line in this offscreen pipeline.
        result = output.read(components=3, alignment=1)
        return np.frombuffer(result, np.uint8).reshape(height, width, 3)

    return render


@contextmanager
def receiver(size, device):
    if device == "cpu":
        yield composite
        return
    with ExitStack() as resources:
        try:
            render = _pipeline(resources, size)
        except (GPUUnavailable, gl.Error) as exc:
            resources.close()
            if device == "gpu":
                if isinstance(exc, GPUUnavailable):
                    raise
                raise GPUError(str(exc)) from exc
            render = composite
        def apply(rgb, field, comb):
            nonlocal render
            try:
                return render(rgb, field, comb)
            except gl.Error as exc:
                if device == "gpu":
                    raise GPUError(str(exc)) from exc
                resources.close()
                render = composite
                return render(rgb, field, comb)

        yield apply
