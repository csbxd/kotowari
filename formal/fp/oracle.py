"""Lower the pinned eager PyTorch model to typed scalar terms at reduction cuts.

Read the distribution without importing torch or transformers. Never execute a
source file before verifying its hash. Line ranges are tied to this exact wheel.
"""

import ast
import struct
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace as NS

DIGEST = "2dd688c837bb0ec1f2dd968edaf440953d15b3121e58b1b097c6d78bbdc65399"
PROJECT_DIGEST = "ef36736fbd36170fd820ac65a8f476f4bcbd89f4584855a1a1e153b477b160a8"
H, A, F = 6656, 2048, 9984
BF, FP = "bf16", "fp32"


def scalar(value):
    return "#" + str(struct.unpack("<I", struct.pack("<f", value))[0])


def common(a, b):
    # A sum may be reused on both sides of an op. Never silently identify
    # independent sums with different leaves.
    if len(a) > len(b):
        a, b = b, a
    if a != b[: len(a)]:
        raise ValueError("unrelated reductions need separate names")
    return b


@dataclass(frozen=True)
class T:
    values: tuple
    dtype: str = FP
    sums: tuple = ()
    device = "cuda"

    @property
    def shape(self):
        return (len(self.values),)

    def to(self, dtype, device=None):
        if dtype == self.dtype:
            return self
        if dtype == FP:
            return T(self.values, FP, self.sums)  # exact widening
        if dtype != BF:
            raise ValueError(dtype)
        return T(tuple(f"b({v})" for v in self.values), BF, self.sums)

    def float(self):
        return self.to(FP)

    def type_as(self, x):
        return self.to(x.dtype)

    def op(self, name, other, reverse=False):
        rhs = other if isinstance(other, T) else T((scalar(other),), self.dtype)
        if rhs.dtype != self.dtype:
            raise ValueError("unexpected type promotion")
        n = max(len(self.values), len(rhs.values))
        a, b = [v * n if len(v) == 1 else v for v in (self.values, rhs.values)]
        if reverse:
            a, b = b, a
        result = tuple(f"{name}({x},{y})" for x, y in zip(a, b, strict=True))
        return T(result, FP, common(self.sums, rhs.sums)).to(self.dtype)

    def __add__(self, rhs):
        return self.op("+", rhs)

    def __radd__(self, lhs):
        return self.op("+", lhs, True)

    def __neg__(self):
        return T(tuple("-" + x for x in self.values), self.dtype, self.sums)

    def __sub__(self, rhs):
        return self + (-rhs)

    def __mul__(self, rhs):
        if isinstance(rhs, float) and rhs == 1.0:
            return self  # default RoPE scaling, checked by ieee.py
        return self.op("*", rhs)

    def __matmul__(self, rhs):
        # SP dot. FMA contributions must be paired at the same coordinates.
        if self.dtype != FP or rhs.dtype != FP or self.sums or rhs.sums:
            raise ValueError("unexpected SP dot operands")
        pairs = zip(self.values, rhs.values, strict=True)
        return T(("sum0",), FP, (tuple(f"fma_term({a},{b})" for a, b in pairs),))

    def __truediv__(self, rhs):
        # CUDA scalar division uses a reciprocal. Tensor/tensor uses division.
        return self.op("/", rhs) if isinstance(rhs, T) else self * (1.0 / rhs)

    def unary(self, name):
        return T(tuple(f"{name}({x})" for x in self.values), FP, self.sums).to(self.dtype)

    def pow(self, exponent):
        if exponent == 2:
            return self * self
        if exponent == -0.5:
            return self.unary("rsqrt")
        raise ValueError(exponent)

    def mean(self, dim, keepdim):
        if self.dtype != FP or dim != -1 or not keepdim:
            raise ValueError("unexpected mean")
        total = T((f"sum{len(self.sums)}",), FP, self.sums + (self.values,))
        return total * (1.0 / len(self.values))

    def __getitem__(self, key):
        if key == (Ellipsis, None):
            return self
        return T(self.values[key[-1]], self.dtype, self.sums)

    def unsqueeze(self, dim):
        return self

    def cos(self):
        return self.unary("cos")

    def sin(self):
        return self.unary("sin")


def cat(pair, dim):
    a, b = pair
    if dim != -1 or a.dtype != b.dtype:
        raise ValueError("unexpected cat")
    return T(a.values + b.values, a.dtype, common(a.sums, b.sums))


def tensor(name, n, start=0):
    return T(tuple(name + str(i) for i in range(start, start + n)))


def activation(x, silu):
    v = x.float()
    numerator = v if silu else T((scalar(1),))
    return (numerator / (1.0 + (-v).unary("exp"))).type_as(x)


class Model:
    def __init__(self, path):
        if path is None:
            package = distribution("transformers")
            if package.version != "5.19.0":
                raise ValueError("expected transformers==5.19.0")
            path = package.locate_file("transformers/models/muse_glimmer/modeling_muse_glimmer.py")
        source = Path(path).read_bytes()
        if sha256(source).hexdigest() != DIGEST:
            raise ValueError("unexpected modeling_muse_glimmer.py, refusing to execute")
        self.filename = "transformers-5.19.0/modeling_muse_glimmer.py"
        self.tree = ast.parse(source, self.filename)
        self.globals = {
            "torch": NS(
                float32=FP,
                float=FP,
                pow=T.pow,
                rsqrt=lambda x: x.unary("rsqrt"),
                cat=cat,
                sigmoid=lambda x: activation(x, False),
                tanh=lambda x: x.unary("tanh"),
            )
        }
        self.globals["rotate_half"] = self.function(205)
        self.globals["apply_rotary_pos_emb"] = self.function(213)
        self.facts = Counter()

    def function(self, line):
        (node,) = (f for f in ast.walk(self.tree) if isinstance(f, ast.FunctionDef) and f.lineno == line)
        return self.compile_function(node, self.filename)

    def projection(self):
        path = Path(__file__).resolve().parents[2] / "checks" / "native_text.py"
        source = path.read_text()
        (node,) = (
            f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name == "project"
        )
        if sha256(ast.get_source_segment(source, node).encode()).hexdigest() != PROJECT_DIGEST:
            raise ValueError("SP reference changed, review checks.native_text.project")
        return self.compile_function(node, "checks/native_text.py")

    def compile_function(self, node, filename):
        node.decorator_list = []
        module = ast.Module([ast.parse("from __future__ import annotations").body[0], node], [])
        scope = {}
        exec(compile(module, filename, "exec"), self.globals, scope)  # noqa: S102  verified source digest
        return scope[node.name]

    def section(self, first, last, /, **scope):
        # Execute entire top-level statements between tensor boundaries.
        body = [
            n
            for n in ast.walk(self.tree)
            if isinstance(n, ast.stmt) and first <= n.lineno and n.end_lineno <= last
        ]
        indent = min(n.col_offset for n in body)
        statements = [n for n in body if n.col_offset == indent]
        statements.sort(key=lambda n: n.lineno)
        if statements[0].lineno != first or statements[-1].end_lineno != last:
            raise ValueError("invalid upstream slice")
        exec(compile(ast.Module(statements, []), self.filename, "exec"), self.globals, scope)  # noqa: S102  verified upstream digest
        return NS(**scope)

    def norm(self, weight=None, centered=False, eps=1e-5):
        obj = NS(weight=weight, with_scale=weight is not None, eps=eps)
        inner = self.function(128 if centered else 110)
        outer = self.function(131 if centered else 115)
        obj._norm = lambda x: inner(obj, x)
        return lambda x: outer(obj, x)

    def record(self, stage, **outputs):
        sums = ()
        for name, t in outputs.items():
            sums = common(sums, t.sums)
            for i, value in enumerate(t.values):
                self.facts[f"{stage}.{name}{i} {value}"] += 1
        for i, terms in enumerate(sums):
            self.facts.update(f"{stage}.sum{i} {t}" for t in terms)

    def rows(self):
        embedding = tensor("e", H).to(BF)
        gain = tensor("g", H).to(BF)
        post = self.norm(tensor("post", H).to(BF), True, 1e-8)
        pre = self.norm(gain, True)
        # The residual and incoming vision features are native BF16.
        x = tensor("x", H).to(BF)
        self.globals["super"] = lambda: NS(forward=lambda ids: embedding)
        initial = self.function(435)(NS(embed_norm=self.norm()), None)
        self.record("embed", x=initial, out=pre(initial))
        self.record("vision", x=x, out=pre(x))  # only the tower/text boundary
        # Explicitly keep the separate draft scratch FP32 up to its norm.
        draft = tensor("draft", H)
        self.record("draft", x=draft, out=self.norm(gain)(draft).to(BF))
        self.record("final", x=x, out=self.norm(gain)(x))
        # A sharded linear may finish its dot with a single FP32 addition.
        linear = (tensor("left", H) + tensor("right", H)).to(BF)
        layer = NS(
            post_attention_layernorm=post, post_feedforward_layernorm=post, pre_feedforward_layernorm=pre
        )
        attn = self.section(397, 401, self=layer, residual=x, hidden_states=linear)
        ff = self.section(403, 404, self=layer, residual=x, hidden_states=linear)
        if attn.residual != ff.hidden_states:
            raise ValueError("different attention and FFN residual contracts")
        self.record("residual", x=attn.residual, out=attn.hidden_states)
        self.record("terminal", x=ff.hidden_states, out=embedding)

        # SP is the project's extension. FP32 FMA dot, then two multiplies,
        # then a separate FP32 subtraction and BF16 restoration.
        project = self.projection()
        if project(x, 0, None, 1.0) is not x or project(x, 1, None, 0.0) is not x:
            raise ValueError("SP reference must skip layer 0 and zero strength")
        projected = project(x, 1, [tensor("v", H)], T(("scale",)))
        self.record("sp", x=projected, out=pre(projected))
        self.record("sp_final", x=projected, out=embedding)

    def qkv(self):
        obj = NS(qk_norm=self.norm(), qk_scale_factor=3.87)
        rotary = NS(inv_freq=tensor("freq", 64), attention_scaling=1.0)
        pair = self.function(196)(rotary, T((), BF), T(("position",)))
        for variant, rope in (("rope", pair), ("nope", None)):
            for h in range(16):
                result = self.section(
                    330,
                    336,
                    self=obj,
                    position_embeddings=rope,
                    query_states=tensor("p", 128, h * 128).to(BF),
                    key_states=tensor("p", 128, A).to(BF),
                )
                self.record(variant + str(h), head=result.query_states)
            self.record(variant + "16", head=result.key_states, v=tensor("p", 128, A + 128).to(BF))

    def pointwise(self):
        gate = NS(gate_proj=lambda _: tensor("p", A, A + 256).to(BF))
        attn = self.section(358, 358, self=gate, hidden_states=None, attn_output=tensor("a", A).to(BF))
        self.record("gate", out=attn.attn_output)
        mlp = NS(
            gate_proj=lambda _: tensor("p", F).to(BF),
            up_proj=lambda _: tensor("p", F, F).to(BF),
            act_fn=lambda x: activation(x, True),
            down_proj=lambda operand: operand,
        )
        self.record("mlp", out=self.function(153)(mlp, None))
        config = NS(output_multiplier=0.19611613513818404, final_logit_softcapping=20.0)
        head = NS(config=NS(text_config=config))
        lm = self.section(1178, 1181, self=head, logits=tensor("logit", 1).to(BF))
        self.record("lm", out=lm.logits)

    def attention(self):
        # One visible key. 'peak' and 'denom' stand for the entire row's
        # FP32 reductions, not a tile-local online softmax.
        cuts = {}

        def softmax(scores, dim, dtype):
            if dim != -1 or dtype != FP:
                raise ValueError("unexpected softmax")
            cuts["score"] = scores.values[0]
            mass = (scores.to(dtype) - T(("peak",))).unary("exp")
            cuts["weight"] = mass.values[0]
            return mass / T(("denom",))

        self.globals["torch"].matmul = lambda q, k: T(("dot",)).to(BF)
        self.globals["nn"] = NS(functional=NS(softmax=softmax))
        a = self.section(
            263,
            267,
            query=T((), BF),
            key_states=NS(transpose=lambda *_: None),
            scaling=128**-0.5,
            attention_mask=None,
        )
        cuts["p"] = a.attn_weights.values[0]
        for key, value in cuts.items():
            self.facts[f"attn.{key} {value}"] += 1
        # Long global attention uses separate 64-key peaks, 4096-key
        # exponential sums, then recomputes each mass before the PV cut.
        for i in range(17 * 4096):
            for key, field in (("score", f"tile{i // 64}"), ("weight", f"s{i // 4096}denom"), ("p", f"p{i}")):
                term = cuts[key].replace("dot", f"dot{i}")
                self.facts[f"long.{field} {term}"] += 1
        self.facts.update(f"long.peak tile{i}" for i in range(17 * 64))
        self.facts.update(f"long.denom slot{i}(s{i}denom)" for i in range(17))
        for path, stripes, start, end, stride in (
            ("short", 1, 0, 4096, 4096),
            ("local", 1, 3, 2051, 2064),
            ("swa", 1, 19, 2067, 2080),
            ("aligned0", 1, 0, 2048, 2304),
            ("aligned255", 1, 255, 2303, 2304),
            ("split", 2, 0, 8192, 8192),
        ):
            active = {k // 8 for k in range(start, end)}
            for s in range(stripes):
                prefix = "" if stripes == 1 else f"s{s}"
                if prefix:
                    for stat in ("peak", "denom"):
                        self.facts[f"{path}.{stat} {prefix}{stat}"] += 1
                for i in range(s * 4096, (s + 1) * 4096):
                    for key, field in (
                        ("score", prefix + "peak"),
                        ("weight", prefix + "denom"),
                        ("p", f"p{i}"),
                    ):
                        if key == "p" and i >= stride:
                            continue
                        if start <= i < end:
                            term = cuts[key].replace("dot", f"dot{i}")
                        elif key == "score":
                            continue  # -infinity is the max reduction seed
                        elif path in ("swa", "aligned0", "aligned255") and i // 8 not in active:
                            if key != "p":
                                continue
                            term = "b(#0)"  # exp(-inf - finite) / positive total
                        else:
                            term = cuts[key].replace(cuts["score"], scalar(float("-inf")))
                        self.facts[f"{path}.{field} {term}"] += 1

    def schedule(self, sp):
        """Execute the actual 52-layer model and decoder control flow at module boundaries."""
        events = []
        decoder = self.function(375)

        class State:
            def __init__(self, op):
                self.op = op
                events.append(op)

            def __add__(self, post):
                return State("add" + {"1": "0", "3": "1"}[post.op[-1]])

        def layer(i):
            def norm(index):
                return lambda _: State(f"norm{i}_{index}")

            def attention(position_embeddings, attention_mask, **inputs):
                events.extend([f"qg{i}", "rope" if position_embeddings else "nope", attention_mask, "gate"])
                return State(f"o{i}"), None

            def mlp(x):
                events.extend([f"up{i}", "silu"])
                return State(f"down{i}")

            module = NS(
                input_layernorm=norm(0),
                post_attention_layernorm=norm(1),
                pre_feedforward_layernorm=norm(2),
                post_feedforward_layernorm=norm(3),
                self_attn=attention,
                mlp=mlp,
            )

            def forward(*args, **kwargs):
                result = decoder(module, *args, **kwargs)
                return State(f"sp{(i - 1) * H}") if sp and i else result

            return forward

        config = NS(
            layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 13,
            layer_rope_theta=[500000, 500000, 500000, 0] * 13,
            num_hidden_layers=52,
        )
        model = NS(
            config=config,
            layers=[layer(i) for i in range(52)],
            embed_tokens=lambda _: State("embed"),
            rotary_emb=lambda *_: True,
            norm=lambda _: State("final"),
        )
        self.globals["BaseModelOutputWithPast"] = NS
        self.function(467)(
            model,
            input_ids=True,
            position_ids=True,
            attention_mask={"sliding_attention": "local", "full_attention": "global"},
        )
        # The rank's BF16 head is physically split into four row blocks.
        events.extend(["head0", "head1", "head2", "head3", "softcap"])
        for rows in (1, 17):
            self.facts.update(f"schedule{sp}_{rows}.{i} {event}" for i, event in enumerate(events))

    def graph(self):
        self.rows()
        self.qkv()
        self.pointwise()
        self.attention()
        self.schedule(0)
        self.schedule(1)
        return self.facts
