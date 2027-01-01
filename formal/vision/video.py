"""Coder393 video grouping and spatial coordinates, independent of frame decoding."""

import ast
import copy
import json
import re
import struct
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

import upstream
import z3 as z
from packing import CAP, Counts, span
from upstream import check

MAX_FRAMES = 600
MAX_CELLS = 256


def bind(root):
    video = (root / "src/media/video.rs").read_text().split("#[cfg(test)]")[0].strip()
    check(
        sha256(video.encode()).hexdigest(),
        "c8b23cb61d0e2a660bcbd2f0f9af3b5f989105cb6c2dc6934ffe1ff686066611",
        "review video sampling",
    )
    constants = dict(re.findall(r"const (MAX_(?:FRAMES|TOKENS)): usize = (\d+);", video))
    check(constants, {"MAX_FRAMES": str(MAX_FRAMES), "MAX_TOKENS": str(MAX_CELLS)}, "video limits")
    return video


def modalities(slot, prove, mutant=False):
    # Interpret the selectors separately, so e.g. a changed RPC selector
    # is observable even when the key computation is still correct.
    (initial,) = re.findall(r"let mut packed = \[(\d+)usize; 2\];", slot)
    check(int(initial), 0, "empty modal counts")
    (write, key, send) = re.findall(r"packed\[usize::from\((.*?)\)\]", slot)
    is_video = z.Bool("video")
    a, b, size, rest_a, rest_b = z.Ints("earlier_image earlier_video rows later_image later_video")
    valid = z.And(a >= 0, b >= 0, size > 0, rest_a >= 0, rest_b >= 0, a + b + size + rest_a + rest_b <= CAP)

    def selector(expr, name):
        if expr == name:
            return is_video
        check(expr, "!" + name, "unknown modality selector")
        return z.Not(is_video)

    inc_video = selector(write, "video")
    new_a = 4 * a + z.If(inc_video, 0, 4 * size)
    new_b = 4 * b + z.If(inc_video, 4 * size, 0)
    images = new_a + 4 * rest_a
    videos = new_b + 4 * rest_b
    target = z.If(is_video, 4 * (b + size + rest_b), 4 * (a + size + rest_a))
    prove(
        "still/video counts, cache key and RPC after any mixed prefix",
        valid,
        z.And(
            new_a + new_b == 4 * (a + b + size),
            z.If(is_video, new_a == 4 * a, new_b == 4 * b),
            z.If(selector(key, "key.video"), videos, images) == target,
            z.If(selector(send, "im.video.is_some()"), videos, images) == target,
            target >= 4 * size,
            images + videos <= 4 * CAP,
        ),
        mutant,
    )


def dispatch(model):
    # Video forwards into the same model function, but as a separate pack.
    forward = model.function(934)
    tower = NS(get_image_features=lambda pixels, grid, **kw: (pixels, grid))
    tower.get_video_features = lambda *args, **kw: forward(tower, *args, **kw)
    for images in (False, True):
        for videos in (False, True):
            expected = {}
            if images:
                expected["image"] = ("i", "igrid")
            if videos:
                expected["video"] = ("v", "vgrid")
            result = model.section(
                1015,
                1024,
                self=tower,
                mm_encoder_outputs=None,
                pixel_values="i" if images else None,
                image_grid_thw="igrid",
                pixel_values_videos="v" if videos else None,
                video_grid_thw="vgrid",
                kwargs={},
            )
            check(result.mm_encoder_outputs, expected, "HF modal dispatch")
    print("MATCH independent image/video calls, with either or both inputs")


class Frames(upstream.View):
    def __getitem__(self, key):
        check(key, (slice(None), slice(-1, None)), "pad with final frame")
        return upstream.View(1, 1, *self.shape[2:], ops=(("last",),))


def groups(trees, video, prove, mutant=False):
    # The FP frame-count estimate is shared. Clamp a possibly enormous
    # positive floor to the source length before selecting complete pairs.
    n, estimate = z.Ints("source_frames nonnegative_floor")
    requested = z.If(estimate < MAX_FRAMES, estimate, MAX_FRAMES)
    capped = z.If(requested < n, requested, n)
    even = (capped / 2) * 2
    native = z.If(n == 1, 1, z.If(even < 2, 2, even))
    ((divisor, multiple, low),) = re.findall(r"\(count / (\d+) \* (\d+)\).max\((\d+)\).min\(n\)", video)
    count = z.If(estimate < n, estimate, n) / int(divisor) * int(multiple)
    count = z.If(count < int(low), int(low), count)
    rust = z.If(n < count, n, count)
    prove(
        "video sampling count and temporal group bound",
        z.And(1 <= n, n <= MAX_FRAMES, estimate >= 0),
        z.And(
            native == rust,
            rust >= 1,
            rust <= n,
            (rust + 1) / 2 <= MAX_FRAMES // 2,
            z.Or(z.And(n == 1, rust == 1), rust % 2 == 0),
        ),
    )

    def pad(frames, dim):
        first, last = frames
        check((dim, last.ops), (1, (("last",), ("expand", (-1, 1, -1, -1, -1)))), "patchify padding")
        return upstream.View(1, first.shape[1] + 1, *first.shape[2:])

    patchify = upstream.function(trees, upstream.VIDEO, "patchify", torch=NS(cat=pad))
    # Exercise every possible patchify input length, including odd lengths
    # for which the upstream helper repeats only the last selected frame.
    for sampled in range(1, MAX_FRAMES + 1):
        t = (sampled + 1) // 2
        result, gt, h, w = patchify(None, Frames(1, sampled, 3, 6 * 14, 10 * 14), 14, 2)
        check((gt, h, w), (t, 6, 10), "video patch count")
        check(
            result.ops,
            (
                ("view", (1, t, 2, 3, h, 14, w, 14)),
                ("permute", (0, 1, 4, 6, 2, 3, 5, 7)),
                ("view", (1, t * h * w, 1176)),
            ),
            "temporal/CHW axes",
        )
    (pair_size,) = re.findall(r"selected.chunks\((\d+)\).enumerate\(\)", video)
    ((other, fallback),) = re.findall(r"pair.get\((\d+)\).unwrap_or\(&pair\[(\d+)\]\)", video)
    (first,) = re.findall(r"data: pair\[(\d+)\].clone\(\)", video)
    g, t = z.Ints("group temporal_slot")
    start = int(pair_size) * g
    actual = start + z.If(t == 0, int(first), z.If(start + int(other) < n, int(other), int(fallback)))
    prove(
        "two distinct frame indices or terminal duplication",
        z.And(1 <= n, n <= MAX_FRAMES, 0 <= g, g < (n + 1) / 2, 0 <= t, t < 2),
        z.And(actual == z.If(2 * g + t < n, 2 * g + t, n - 1), actual >= 0, actual < n),
        mutant,
    )


class Mesh:
    """Record the native ij coordinate layout before repeating groups."""

    def __init__(self, axis, h, w):
        self.axis = axis
        self.view = upstream.View(h, w)

    def reshape(self, shape):
        self.view = self.view.reshape(*shape)
        return self

    def transpose(self, a, b):
        axes = list(range(len(self.view.shape)))
        axes[a], axes[b] = axes[b], axes[a]
        self.view = self.view.permute(*axes)
        return self

    def flatten(self):
        return self.axis, self.view.ops


def layouts(trees):
    """T is a leading contiguous sequence of equally shaped padded windows."""
    prefix = upstream.window_prefix(trees)
    scope = {
        "torch": NS(arange=lambda n: upstream.View(n)),
        "F": NS(pad=upstream.pad),
        "window_size": 448,
        "spatial_merge_size": 1,
        "patch_size": 14,
    }

    def mesh(h, w, indexing):
        check(indexing, "ij", "RoPE axis order")
        return Mesh("row", h, w), Mesh("col", h, w)

    def stack(coords, dim):
        check(dim, -1, "RoPE coordinates")
        return NS(repeat=lambda t, width: (coords, t, width))

    torch = NS(meshgrid=mesh, arange=lambda n, device: n, stack=stack, cat=lambda xs, dim: xs[0])
    position = upstream.function(trees, "vision_utils.py", "get_vision_position_ids", torch=torch)
    merge = NS(tolist=lambda: [1])
    marker = object()
    shapes = 0
    for u in range(1, MAX_CELLS + 1):
        for v in range(1, MAX_CELLS // u + 1):
            h, w = 2 * u, 2 * v
            # For any temporal length the actual position helper must
            # repeat the same complete raster, without a temporal ID.
            grid = NS(tolist=lambda h=h, w=w: [(marker, h, w)], device=None)
            coords, times, columns = position(grid, merge)
            axes = (("view", (h, 1, w, 1)), ("permute", (0, 2, 1, 3)))
            check((coords, times, columns), ([("row", axes), ("col", axes)], marker, 1), "repeated RoPE")
            scope.update(grid_h=h, grid_w=w)
            ny, nx = h // 32 + 1, w // 32 + 1
            for t in range(1, MAX_FRAMES // 2 + 1):
                scope.update(grid_t=t)
                exec(prefix, scope)  # noqa: S102  pinned upstream window AST
                check(
                    scope["index_padded"].ops,
                    (
                        ("view", (t, h, w)),
                        ("pad", (0, nx * 32 - w, 0, ny * 32 - h)),
                        ("view", (t, ny, 32, nx, 32)),
                        ("permute", (0, 1, 3, 2, 4)),
                        ("view", (t, ny * nx, 32, 32)),
                    ),
                    "group-major windows",
                )
                shapes += 1
    check(shapes, 439800, "temporal grids")
    print("COVER 1466 video grids, repeated ij coordinates, 439800 grid/group-count combinations")


def interpolation(trees, prove):
    # Select one entry of repeat_interleave for the current clip. "prior"
    # is the sum of the counts of all earlier clips in this modality.
    prior, t, group, pixel, h, w, n, y, x = z.Ints("prior T group pixel h w area y x")

    class Grids:
        def __getitem__(self, key):
            return (Counts([1, t]), Counts([1, h]), Counts([prior, w]))[key[1]]

    def pad(before, widths):
        check(widths, (1, 0), "clip start")
        return (0, *before)

    def statements(first, last, **env):
        # All divisions here act on integer tensors. Use SMT Int division.
        class Division(ast.NodeTransformer):
            def visit_FloorDiv(self, node):
                return ast.Div()

        body = [
            copy.deepcopy(a)
            for a in ast.walk(trees["vision_utils.py"])
            if isinstance(a, ast.Assign) and first <= a.lineno <= last
        ]
        body.sort(key=lambda a: a.lineno)
        module = Division().visit(ast.Module(body, []))
        exec(compile(module, "vision_utils.py", "exec"), env)  # noqa: S102  pinned upstream AST
        return env

    torch = NS(
        repeat_interleave=lambda values, counts: values[1],
        arange=lambda size, device: prior + group * n + pixel,
    )
    env = statements(275, 280, torch=torch, F=NS(pad=pad), grid_thw=Grids(), device=None)
    within = z.substitute(env["within"], (h * w, n))
    prove(
        "video interpolation resets at each temporal group",
        z.And(prior >= 0, 1 <= n, n <= 1024, 0 <= pixel, pixel < n, 0 <= group, group < 300),
        z.And(env["starts"] == prior, within == pixel),
    )
    ij = statements(283, 289, widths=w, merge=z.IntVal(1), within=y * w + x)
    prove(
        "unmerged interpolation uses the same ij raster as axial RoPE",
        z.And(0 <= y, y < 512, 0 <= x, x < w, 2 <= w, w <= 512),
        z.And(ij["row"] == y, ij["col"] == x),
    )


def sampler(trees, root, tmp, video):
    # No crates or model files. Only the sampler and expansion logic are
    # compiled. Map each timestamp byte to a distinct mock token.
    render = (root / "src/render.rs").read_text()
    rust = span(render, "const PATCH:", "pub struct Renderer") + span(
        render, "fn expand_media(", "impl Renderer {"
    )
    check(
        sha256(rust.encode()).hexdigest(),
        "ddd5e7426c2db093bbba1c8f8b2b8212b26b2105190f4d08581077666c07ba82",
        "review media renderer",
    )
    source = (
        rust
        + span(video, "const MAX_FRAMES:", "const MAX_DECODED_PIXELS")
        + span(video, "fn linspace(", "/// Return one")
    )
    stamp = span(video, "let seconds =", "let digest =")
    marker = span(video, "last: 2 * i", "second: second.clone()")
    (tmp / "stamp.rs").write_text("{" + stamp + "VideoFrame {timestamp, " + marker + "}}")
    (tmp / "source.rs").write_text(source)
    (tmp / "temporal.rs").write_text(Path(__file__).with_name("temporal.rs").read_text())
    exe = tmp / "temporal"
    subprocess.run(["rustc", "--edition=2024", "-O", str(tmp / "temporal.rs"), "-o", str(exe)], check=True)

    def fp32(x):
        return struct.unpack("<f", struct.pack("<f", x))[0]

    class Index(int):
        def __truediv__(self, fps):
            return fp32(int(self) / fp32(fps))

    def linspace(first, end, count):
        check(first, 0, "sampling origin")
        # FP32 linspace evaluated from the nearer endpoint. This is an
        # arithmetic model of the CPU operator, not a call to PyTorch.
        step = fp32(end / (count - 1)) if count > 1 else 0
        samples = [
            Index(fp32(i * step) if i < count // 2 else fp32(end - fp32((count - 1 - i) * step)))
            for i in range(count)
        ]
        return NS(long=lambda: samples)

    sample = upstream.function(trees, upstream.VIDEO, "sample_frames", torch=NS(linspace=linspace))
    stamps = upstream.function(trees, "video_utils.py", "timestamps")
    replace = upstream.function(trees, upstream.PROCESSOR, "replace_video_token")
    config = NS(temporal_patch_size=2, merge_size=2, num_frames=600, fps=2.0)
    processor = NS(
        video_processor=config,
        video_start_token="[",
        video_end_token="]",
        video_token="*",
        video_sep_token="|",
    )

    class PromptGrid(tuple):
        def prod(self):
            return self[0] * self[1]

        def __getitem__(self, index):
            value = super().__getitem__(index)
            return PromptGrid(value) if isinstance(index, slice) else value

    seen = set()
    with subprocess.Popen([str(exe)], stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            n, fps, cells, indices, text = line.rstrip("\n").split("\t")
            n, fps, cells = int(n), float(fps), int(cells)
            metadata = NS(total_num_frames=n, fps=fps)
            selected = sample(config, metadata, temporal_patch_size=2)
            check(json.loads(indices), selected, f"sample indices {n} {fps}")
            metadata.frames_indices = selected
            metadata.timestamps = stamps(metadata)
            grid = PromptGrid(((len(selected) + 1) // 2, 2, cells * 2))
            inputs = {"video_metadata": [metadata], "video_grid_thw": [grid]}
            check(text, replace(processor, inputs, 0), f"timestamps and feature ranges {n} {fps}")
            seen.add((n, fps))
        check(child.wait(), 0, "Rust sampler")
    check(len(seen), 3600, "video render cases")
    print("COVER 18090101 Rust sample indices, MATCH 3600 modeled HF timestamp and placeholder sequences")
