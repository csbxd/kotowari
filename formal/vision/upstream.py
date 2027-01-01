"""Read the pinned wheel without importing transformers, torchvision or torch."""

import ast
from hashlib import sha256
from importlib.metadata import distribution
from math import prod
from types import SimpleNamespace as NS

MUSE = "models/muse_glimmer/"
VIDEO = MUSE + "video_processing_muse_glimmer.py"
PROCESSOR = MUSE + "processing_muse_glimmer.py"
DIGESTS = {
    "video_utils.py": "b45526df20f3cf6cc9080a67136b52984a69b9d3280e2d14f1a0013137662fa4",
    VIDEO: "a75ccc2e4fc2a5f8fefc28d33dbce94345c27caf3af1e8e675580aab0649c5c8",
    PROCESSOR: "b6d20c34d7cbd1d4ebdaef7b179cc6153edf0bc735d34b4b5c34e7608cb4f919",
    MUSE
    + "image_processing_muse_glimmer.py": "827b93a32e8a4b3c80c35395cc261f798a3af3b17665116b0b30d40906a960a9",
    "vision_utils.py": "bcecd5a92b3266b9926272a549d2b1a0f1fe7646c698c0fa19bd96f976085356",
    "image_processing_backends.py": "539d3001944fa7d51e43336a86e800f2e3c5dd6512709f26e2d39884a052f18a",
    "utils/constants.py": "b19b14c0e9c0dc26ed375b2fb3d62868d2d34ec01cf5155a213b20a5ff0ae222",
}


def check(actual, expected, name):
    if actual != expected:
        raise ValueError(f"{name}: {actual} != {expected}")


def wheel():
    package = distribution("transformers")
    check(package.version, "5.19.0", "transformers")
    trees = {}
    for file, digest in DIGESTS.items():
        source = package.locate_file("transformers/" + file).read_bytes()
        check(sha256(source).hexdigest(), digest, file)
        trees[file] = ast.parse(source, filename=file)
    return trees


def function(trees, file, name, **env):
    (node,) = (f for f in ast.walk(trees[file]) if isinstance(f, ast.FunctionDef) and f.name == name)
    node.decorator_list = []
    module = ast.Module([ast.parse("from __future__ import annotations").body[0], node], [])
    exec(compile(module, file, "exec"), env)  # noqa: S102  pinned wheel only
    return env[name]


def normalize(trees):
    """Run the fused mean/std code one channel at a time (all RGB constants equal)."""
    constants = {}
    for node in trees["utils/constants.py"].body:
        if isinstance(node, ast.Assign) and node.targets[0].id in (
            "IMAGENET_STANDARD_MEAN",
            "IMAGENET_STANDARD_STD",
        ):
            constants[node.targets[0].id] = ast.literal_eval(node.value)
    (processor,) = (
        x
        for x in trees[MUSE + "image_processing_muse_glimmer.py"].body
        if isinstance(x, ast.ClassDef) and x.name == "MuseGlimmerImageProcessor"
    )
    names = {"rescale_factor", "image_mean", "image_std", "do_normalize", "do_rescale"}
    selected = [x for x in processor.body if isinstance(x, ast.Assign) and x.targets[0].id in names]
    params = {}
    exec(compile(ast.Module(selected, []), "<processor>", "exec"), constants, params)  # noqa: S102
    fuse = function(
        trees,
        "image_processing_backends.py",
        "_fuse_mean_std_and_rescale_factor",
        torch=NS(tensor=lambda scalar, device: scalar),
    )
    mean, std = params.pop("image_mean"), params.pop("image_std")
    for m, s in zip(mean, std, strict=True):
        result = fuse(None, image_mean=m, image_std=s, **params)
        check(result, (127.5, 127.5, False), "fused normalization")
    check(len(mean), 3, "RGB")
    return result[:2]


class View:
    """Record actual axis operations. No tensor values, no dtype conversions."""

    device = None

    def __init__(self, *shape, ops=()):
        self.shape, self.ops = shape, ops

    def record(self, op, shape):
        return View(*shape, ops=(*self.ops, op))

    def reshape(self, *shape):
        if -1 in shape:
            infer = prod(self.shape) // -prod(shape)
            shape = tuple(infer if d == -1 else d for d in shape)
        check(prod(shape), prod(self.shape), "reshape")
        return self.record(("view", shape), shape)

    view = reshape

    def permute(self, *axes):
        return self.record(("permute", axes), tuple(self.shape[i] for i in axes))

    def transpose(self, first, second):
        axes = list(range(len(self.shape)))
        axes[first], axes[second] = axes[second], axes[first]
        return self.permute(*axes)

    def contiguous(self):
        return self.record(("contiguous", self.shape), self.shape)

    def unsqueeze(self, dim):
        return self.record(("insert", dim), self.shape[:dim] + (1,) + self.shape[dim:])

    def expand(self, *sizes):
        shape = tuple(a if b == -1 else b for a, b in zip(self.shape, sizes, strict=True))
        return self.record(("expand", sizes), shape)

    def __add__(self, offset):
        check(offset, 0, "single still image")
        return self

    def to(self, device):
        return self

    def __getitem__(self, indices):
        check(indices.shape, self.shape[:1], "gather length")
        return View(*self.shape, ops=indices.ops + (("gather",),))


def pad(index, padding, mode, sentinel):
    left, right, top, bottom = padding
    check((left, top, mode, sentinel), (0, 0, "constant", -100), "padding")
    t, h, w = index.shape
    return index.record(("pad", padding), (t, h + bottom, w + right))


def window_prefix(trees):
    # Execute the function through the last padded view. The host checks
    # stable sentinel removal and cumsum/unique via strictly increasing ranks.
    tree = trees["vision_utils.py"]
    assignments = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and (158 <= n.lineno <= 159 or 162 <= n.lineno <= 176)
    ]
    assignments.sort(key=lambda n: n.lineno)
    check([x.lineno for x in assignments], [158, 159, *range(162, 172), 174], "window AST")
    return compile(ast.Module(assignments, []), "vision_utils.py", "exec")


def interpolation(trees, model):
    """Lower the half-pixel source coordinate from the verified bilinear branch."""
    layer = NS(num_grid_per_side=32)
    model.section(676, 678, self=layer)
    grid = object()
    calls = []
    model.globals["get_vision_interpolation_indices_and_weights"] = lambda *a, **kw: (
        calls.append((a, kw)),
        None,
    )
    model.section(696, 704, self=layer, grid_thw=grid, kwargs={})
    check(
        calls,
        [
            (
                (grid,),
                {
                    "num_grid_per_side": 32,
                    "mode": "bilinear",
                    "align_corners": False,
                    "spatial_merge_size": 1,
                    "padding": "zeros",
                    "kwargs": {},
                },
            )
        ],
        "position mode",
    )

    def cpp(node):
        if isinstance(node, ast.BinOp):
            op = {ast.Add: "+", ast.Mult: "*", ast.Sub: "-", ast.Div: "/"}[type(node.op)]
            return f"({cpp(node.left)} {op} {cpp(node.right)})"
        if isinstance(node, ast.Name):
            return {"index": "float(index)", "size": "float(size)", "side": "32.f"}[node.id]
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            return f"{node.value}f"
        raise ValueError(ast.dump(node))

    (src,) = [n for n in ast.walk(trees["vision_utils.py"]) if isinstance(n, ast.Assign) and n.lineno == 206]
    return cpp(src.value)


def grids(trees, model):
    """Replay the patch, gather and padded window views for every grid."""
    patchify = function(trees, MUSE + "image_processing_muse_glimmer.py", "patchify")
    config = NS(patch_size=14, merge_size=2, pos_emb_height=32)
    tower = NS()
    model.section(820, 823, self=tower, config=config)
    # Isolate the layout primitives from the numerical term interpreter.
    torch = NS(arange=lambda n, **kw: View(n), cat=lambda xs, dim: xs[0])
    model.globals["torch"] = torch
    model.globals["get_vision_pixel_shuffle_index"] = model.function(776)
    shuffle = model.function(826)
    prefix = window_prefix(trees)
    scope = dict(vars(tower), torch=torch, F=NS(pad=pad), grid_t=1)
    lines = []
    for u in range(1, 4097):
        for v in range(1, 4096 // u + 1):
            h, w, n = 2 * u, 2 * v, 4 * u * v
            patches, ph, pw = patchify(None, View(1, 3, h * 14, w * 14), 14, 2)
            check((ph, pw), (h, w), "patch count")
            check(
                patches.ops,
                (
                    ("view", (1, 3, h, 14, w, 14)),
                    ("permute", (0, 2, 4, 1, 3, 5)),
                    ("insert", 3),
                    ("expand", (-1, -1, -1, 2, -1, -1, -1)),
                    ("view", (1, n, 1176)),
                ),
                "patch axes",
            )
            grid = NS(tolist=lambda h=h, w=w: [[1, h, w]], device=None)
            merged = shuffle(tower, View(n, 1536), grid)
            check(
                merged.ops,
                (
                    ("view", (u, 2, v, 2)),
                    ("permute", (0, 2, 1, 3)),
                    ("view", (n,)),
                    ("gather",),
                    ("view", (u * v, 4, 1536)),
                    ("permute", (0, 2, 1)),
                    ("view", (u * v, 6144)),
                ),
                "shuffle axes",
            )
            scope.update(grid_h=h, grid_w=w)
            exec(prefix, scope)  # noqa: S102  pinned window AST
            view = scope["index_padded"]
            side = scope["vit_merger_window_size"]
            rows, cols = scope["num_windows_h"], scope["num_windows_w"]
            check((side, scope["spatial_merge_unit"]), (32, 1), "window size")
            check(
                view.ops[:3],
                (
                    ("view", (1, h, w)),
                    ("pad", (0, cols * side - w, 0, rows * side - h)),
                    ("view", (1, rows, side, cols, side)),
                ),
                "window reshape",
            )
            check(view.shape, (1, rows * cols, side, side), "window axes")
            # Invert the HF permute to get each original axis' rank stride.
            dims = view.ops[2][1]
            strides, stride = [0] * 5, 1
            for axis in reversed(view.ops[3][1]):
                strides[axis] = stride
                stride *= dims[axis]
            lines.append(" ".join(map(str, (h, w, side, *strides[1:]))))
    return "\n".join(lines) + "\n"
