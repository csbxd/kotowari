"""Compare ordered scalar terms at selected operator boundaries, sharing formal/fp."""

import ast
import re
from contextlib import nullcontext
from types import SimpleNamespace as NS

import ieee
import z3 as z
from oracle import BF, FP, T, tensor
from upstream import check


def term(expression, **bindings):
    """Small fail-closed interpreter for the CUDA FP32/BF16 expression subset."""

    def read(node):
        if isinstance(node, (ast.Name, ast.Subscript)):
            return bindings[ast.unparse(node)]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            a, b = read(node.left), read(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        if isinstance(node, ast.Call):
            functions = {
                "float": T.float,
                "B": lambda a: a.to(BF),
                "__float2bfloat16_rn": lambda a: a.to(BF),
                "bf": lambda a: a.to(BF).float(),
                "__fmul_rn": lambda a, b: a * b,
                "__fadd_rn": lambda a, b: a + b,
                "expf": lambda a: a.unary("exp"),
                "rsqrtf": lambda a: a.unary("rsqrt"),
                "cosf": T.cos,
                "sinf": T.sin,
            }
            return functions[node.func.id](*(read(x) for x in node.args))
        raise ValueError(ast.dump(node))

    expr = re.sub(r"(?<=[.0-9])f\b", "", expression)
    return read(ast.parse(expr, mode="eval").body)


def rotations(model, cuda, facts):
    # 24 frequencies for each coordinate. Recompose both halves using
    # the native code. The frequency values and sin/cos are shared inputs.
    class Axes:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, key):
            i = key[1] * 24
            return T(self.values[i : i + 24])

    class Coords:
        def flip(self, dim):
            check(dim, -1, "axis flip")
            return T(("col",) * 24 + ("row",) * 24)

    ids = model.section(862, 862, position_ids=Coords()).position_ids
    freq = tuple(f"freq{j}" for j in range(24))
    rotary = NS(inv_freq=T(freq * 2), attention_scaling=1.0)
    recompose = model.function(767)
    rotary.recomposition_frequencies = lambda x: recompose(rotary, Axes(x.values))
    model.globals["maybe_autocast"] = lambda **kwargs: nullcontext()
    co, si = model.function(754)(rotary, NS(device=NS(type="cuda"), dtype=BF), ids)
    threshold, offset, step = re.search(
        r"coord = j < (\d+) \? row % w : row / w;\s+float theta = \(coord \+ (\d+)\)"
        r" \* __uint_as_float\(axial_bits\[j % (\d+)\]\)",
        cuda,
    ).groups()
    theta = T(tuple("col" if j < int(threshold) else "row" for j in range(48))) + float(offset)
    theta = theta * T(tuple(freq[j % int(step)] for j in range(48)))
    trig = re.findall(r"trig\[blockIdx.x \* HD \+ j(?: \+ 48)?\] = (.*?);", cuda)
    cs, sn = [term(expr, theta=theta) for expr in trig]
    facts["axial cos/sin"] = (
        (co, si),
        (T(cs.values * 2, cs.dtype), T(sn.values * 2, sn.dtype)),
    )

    q, k = (tensor(name, 96).to(BF) for name in ("q", "k"))
    rotated = model.function(526)(q, k, co, si)
    lines = re.findall(r"out\[a(?: \+ 48)?\] = (.*?);", cuda)
    for key, operand, expected in zip(("Q", "K"), (q, k), rotated, strict=True):
        env = {
            "x": T(operand.values[:48]),
            "y": T(operand.values[48:]),
            "cs": cs.float(),
            "sn": sn.float(),
        }
        lo, hi = (term(expr, **env) for expr in lines)
        # One sign rewrite, justified separately with IEEE floating point.
        # Keep any intervening b(...) and the two products distinct.
        low = tuple(
            v.replace(f"-*({y},", f"*(-{y},") for v, y in zip(lo.values, env["y"].values, strict=True)
        )
        facts["rotate " + key] = (
            (expected.values, BF, BF),
            (low + hi.values, lo.dtype, hi.dtype),
        )


def compare(model, cuda, ops):
    facts = {}

    def line(lhs):
        (expr,) = re.findall(re.escape(lhs) + r" = (.*?);", cuda)
        return expr

    # The reductions themselves are cuts, not uninterpreted replacements
    # for the operations either side of a cast.
    patch = T(("patch_dot",)).to(BF)
    pos = T(("position_sum",))
    expected = model.section(707, 707, embeddings=patch, pos_embeds=pos).embeddings
    actual = term(line("x[blockIdx.x * D + j]"), pos=pos, **{"patch[row * D + j]": patch})
    facts["position"] = expected, actual
    rotations(model, cuda, facts)

    # One active key at the peak, mass, and probability cuts, matching the
    # eager, unmasked, noncausal path. 'dot' is the FP32 QK accumulator.
    dot, peak, denom = T(("dot",)), T(("peak",)), T(("denom",))
    cuts = {}

    def softmax(x, dim, dtype):
        check((dim, dtype), (-1, FP), "softmax")
        cuts["scaled"] = x.float()
        cuts["mass"] = (x.float() - peak).unary("exp")
        return cuts["mass"] / denom

    model.globals["torch"].matmul = lambda *_: dot.to(BF)
    model.globals["nn"] = NS(functional=NS(softmax=softmax))
    attention = NS(head_dim=96)
    model.section(548, 548, self=attention)
    result = model.section(
        263,
        267,
        query=T((), BF),
        key_states=NS(transpose=lambda *_: None),
        scaling=attention.scaling,
        attention_mask=None,
    )
    (scaled,) = re.findall(r"v\[j\] = i < n \? (.*?) : -INFINITY", cuda)
    v = term(scaled, **{"p[i]": dot.to(BF)})
    facts["scaled"] = cuts["scaled"], v
    (_, exponential) = re.findall(r"v\[j\] = (.*?);", cuda)
    mass = term(exponential, **{"v[j]": v, "mx": peak})
    facts["mass"] = cuts["mass"], mass
    facts["probability"] = (
        result.attn_weights,
        term(line("p[i]"), **{"v[j]": mass, "sum": denom}),
    )

    x, da, df = (T((label,), BF) for label in ("state", "attention", "ffn"))
    block = NS(norm1=lambda a: a, attn=lambda a, **kw: da, norm2=lambda a: a, mlp=lambda a: df)
    expected = model.function(646)(block, x, None)
    for delta in (da, df):
        x = term(line("x[j]"), **{"x[j]": x, "y[j]": delta})
    facts["residuals"] = expected, x

    projection = tensor("p", 6656).to(BF)
    normalized = model.norm()(projection)
    (inv_expr,) = re.findall(r"return (rsqrtf\(.*?\));", ops)
    (eps,) = re.findall(r"rms_inv<H>\(warpsum\(sum\), (.*?)f\)", cuda)
    inv = term(inv_expr, sum=T(("sum0",)), N=6656, eps=float(eps))
    (load,) = re.findall(r"float v = (float\(projection.*?\));", cuda)
    operand = term(load, **{"projection[at + j + t]": projection})
    (squares,) = re.findall(r"acc\[t\] \+= (.*?);", cuda)
    facts["RMS terms"] = normalized.sums[0], term(squares, v=operand).values
    stored = term(line("x[at + j]"), **{"projection[at + j]": projection, "partial[0]": inv})
    facts["RMS transport"] = (normalized.values, BF), (stored.values, stored.dtype)
    return {key for key, (a, b) in facts.items() if a != b}


def run(model, cuda, ops, mutations):
    a, b = z.FPs("a b", ieee.F)
    ieee.prove(
        "rotation product sign and subtraction",
        z.And(-a * b == -(a * b), a - b == a + (-b)),
    )
    i, j = z.FPs("i j", ieee.B)
    ieee.prove("BF16 residual via FP32", ieee.narrow(ieee.widen(i) + ieee.widen(j)) == i + j)
    ieee.prove("BF16 transport", ieee.narrow(ieee.widen(i)) == i)
    # Out-of-range register slots never reach the probability matrix.
    # Check that even their contribution to the row reductions is neutral.
    peak, partial = z.FPs("peak partial", ieee.F)
    neg, zero = z.fpMinusInfinity(ieee.F), ieee.f(0)
    exp = z.Function("exp32", ieee.F, ieee.F)
    mass = exp(neg - peak)
    valid = z.And(
        z.Not(z.fpIsNaN(peak)), z.Not(z.fpIsInf(peak)), exp(neg) == zero,
        z.Not(z.fpIsNaN(partial)), z.Not(z.fpIsNegative(partial)),
    )
    ieee.prove(
        "inactive register slots leave the vision maximum and sum unchanged",
        z.Implies(
            valid,
            z.And(z.fpMax(neg, peak) == peak, mass == zero, partial + mass == partial),
        ),
    )
    check(compare(model, cuda, ops), set(), "arithmetic graph")
    print("MATCH position, axial RoPE, BF16 scaled QK, FP32 softmax cuts, residuals, RMS terms and transport")
    if mutations:
        for old, new in (
            (" + bf(pos)", " + pos"),
            ("__fmul_rn(x, cs)", "bf(__fmul_rn(x, cs))"),
            ("bf(float(p[i]) *", "(float(p[i]) *"),
            (
                "__float2bfloat16_rn(float(projection[at + j]) *",
                "(float(projection[at + j]) *",
            ),
        ):
            check(cuda.count(old), 1, old)
            cuda = cuda.replace(old, new)
        bad = compare(model, cuda, ops)
        check(
            bad,
            {
                "position",
                "rotate Q",
                "rotate K",
                "scaled",
                "mass",
                "probability",
                "RMS transport",
            },
            "undetected BF16 drift",
        )
        print("DETECTED changed BF16 boundaries:", ", ".join(sorted(bad)))
