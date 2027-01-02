# /// script
# requires-python = ">=3.10"
# dependencies = ["z3-solver==4.15.4.0"]
# ///
"""Inductive DFlash/serial coupling and a CPU check of the actual worker."""

import os
import re
import shlex
import subprocess
import tempfile
from functools import reduce
from pathlib import Path
from typing import NamedTuple

import z3 as z


def check(label, assumptions, conclusion, *, mutant=False):
    """Free constants are arbitrary. Reject both vacuous premises and unknown."""
    solver = z.Solver()
    solver.set(timeout=15_000)
    solver.add(*assumptions)
    if solver.check() != z.sat:
        raise RuntimeError(f"{label}: inconsistent or undecided assumptions")
    solver.add(z.Not(conclusion))
    status = solver.check()
    if status != (z.sat if mutant else z.unsat):
        detail = solver.model() if status == z.sat else solver.reason_unknown()
        raise RuntimeError(f"{label}: {status}, {detail}")
    print(f"{'counterexample' if mutant else 'proved'}: {label}", flush=True)


def minimum(*args):
    return reduce(lambda a, b: z.If(a < b, a, b), args)


def eos(token):
    return z.Or(token == 200001, token == 200008)


def contains_eos(ids):
    return z.Or(*[z.Contains(ids, z.Unit(z.IntVal(t))) for t in (200001, 200008)])


def begin_guard():
    """Bind request selection to the actual worker. Conversion success is a premise."""
    root = Path(__file__).resolve().parents[2] / "cuda"
    worker = """
        if (cmd == "begin") {
            media.clear();
            forwarded = 0;
            logit_row = -1;
            REQ(cin >> variant >> control);
            REQ(variant >= 0 && variant <= 3);
            REQ((variant & 1) ? (isfinite(control) && control >= 0 && control <= 2) : control == 0);
            sampler.begin();
            if ((variant >= 2) != delta::patch.official) {
                REQ(cache.empty());
                delta::select_model(variant >= 2);
            }
        } else"""
    select = """
        inline void select_model(bool official) {
            if (official == patch.official) return;
            REQ(patch.enabled());
            for (auto &r : g) fence(r);
            const int sign = official ? 1 : -1;
            thread other([sign] { convert(g[1], sign); });
            convert(g[0], sign);
            other.join();
            patch.official = official;
        }"""
    for name, expected in (("worker.cuh", worker), ("delta.cuh", select)):
        src = re.sub(r"\s+", "", re.sub(r"//.*", "", (root / name).read_text()))
        if src.count("".join(expected.split())) != 1:
            raise RuntimeError(f"Review {name} before reusing the begin proof")

    # The initial family is Coder393. Official weights can be active only
    # after a successful conversion with the patch available.
    enabled, active, empty = z.Bools("enabled active_official cache_empty")
    v = z.Int("variant")
    scale = z.FP("scale", z.Float32())
    zero, two = (z.FPVal(n, z.Float32()) for n in (0, 2))
    plain = z.fpEQ(scale, zero)
    sp = z.And(z.fpGEQ(scale, zero), z.fpLEQ(scale, two))
    valid = z.And(v >= 0, v <= 3, z.If(v % 2 == 1, sp, plain))
    requested = v >= 2
    swap = requested != active
    admitted = z.And(valid, z.Implies(swap, z.And(empty, enabled)))
    official = z.Or(v == 2, v == 3)
    allowed = z.Or(z.And(z.Or(v == 0, v == 2), plain), z.And(z.Or(v == 1, v == 3), sp))
    inv = [z.Implies(active, enabled)]
    check("begin: four variants, legal SP strength, enabled family and empty cache on switch",
          inv, admitted == z.And(allowed, z.Implies(official, enabled), z.Or(active == official, empty)))
    check("begin: successful switch commits the requested family before sampling",
          [*inv, admitted], z.If(swap, requested, active) == official)
    check("using the SP bit to decide a weight change",
          [*inv, admitted, empty, enabled], (v % 2 == 1) == official, mutant=True)
    check("allowing a cross-family checkpoint", [*inv, valid, enabled, swap],
          empty, mutant=True)


def worker_guard(j, limit, token, proposal):
    """Read the actual short-circuit guard. Fail closed on changes to its context."""
    root = Path(__file__).resolve().parents[2]
    src = (root / "cuda/worker.cuh").read_text()
    head = """
        else if (cmd == "next") {
            int anchor, pos, limit;
            REQ(cin >> anchor >> pos >> limit && limit >= 1 && limit <= DW);
            limit = min({limit, 64 - pos % 64, cap - pos});
            auto block = propose(anchor, pos, limit);
            record_features = true;
            step(block.data(), pos, limit, limit);
            int commit = 0;
            for (int j = 0; j < limit; j++) {
                int id = sampler.sample(j, reply);
                commit++;
                if ("""
    tail = """) break; }
        commit_taps(pos, commit);
        forwarded = pos + commit;
        logit_row = commit - 1;
    }"""
    src = re.sub(r"\s+", "", re.sub(r"//.*", "", src))
    _, before, rest = src.partition("".join(head.split()))
    guard, after, _ = rest.partition("".join(tail.split()))
    terms = guard.split("||")
    if not before or not after:
        raise RuntimeError("Review the worker loop before reusing this proof")
    # Reading block[j+1] is only valid after the last-row check.
    if terms[:2] != ["j+1==limit", "id!=block[j+1]"] or not all(
            re.fullmatch("id==[0-9]+", term) for term in terms[2:]):
        raise RuntimeError("Review the worker acceptance loop and its formal translation")
    return z.Or(j + 1 == limit, token != proposal, *[token == int(t[4:]) for t in terms[2:]])


def bounds():
    n, budget, width, emitted, pos, row = z.Ints("n budget width emitted pos row")
    cap = 1_048_576
    start = [n >= 1, n + budget <= cap, 1 <= emitted, emitted < budget,
             1 <= width, width <= 16, pos == n + emitted - 1]
    limit = minimum(width, budget - emitted, 64 - pos % 64, cap - pos)
    check("legal block after first or restart", start,
          z.And(1 <= limit, limit <= width, pos + limit <= cap,
                emitted + limit <= budget, pos / 64 == (pos + limit - 1) / 64))

    active = [*start, row >= 0, row < limit]
    commit = row + 1
    after = emitted + commit
    check("commit, anchor, 64-position partition and decreasing budget", active,
          z.And(1 <= commit, commit <= limit, pos + commit == n + after - 1,
                (pos + row) / 64 == pos / 64,
                0 <= budget - after, budget - after < budget - emitted,
                z.Implies(after == budget, commit == limit)))
    check("committing an unverified suffix", [*active, commit < limit],
          pos + limit == n + after - 1, mutant=True)


# The fixed prompt (including forced tokens), model, variant and scale are
# implicit in target. Arbitrary logits, adjustments and selectors suffice:
# in particular no assumption of an ideal real softmax or an IID RNG is made.
Int, Real = z.IntSort(), z.RealSort()
Trace = z.SeqSort(Int)
Counts = z.ArraySort(Int, Int)
Logits, RNG = z.DeclareSort("Logits"), z.DeclareSort("RNG")
seeded = z.Function("seeded", z.BitVecSort(64), RNG)
advance = z.Function("advance", RNG, RNG)
word = z.Function("word", RNG, z.BitVecSort(64))
target = z.Function("target", Trace, Logits)
adjust = z.Function("adjust", Logits, Counts, Real, Real, Logits)
greedy = z.Function("greedy", Logits, Int)
draw = z.Function("draw", Logits, Real, Int, Real, Real, z.BitVecSort(53), Int)
temp, top_p, min_p, presence, frequency = z.Reals("temp top_p min_p presence frequency")
top_k = z.Int("top_k")


class State(NamedTuple):
    ids: z.SeqRef
    counts: z.ArrayRef
    rng: z.ExprRef


def sample(state, logits):
    scores = adjust(logits, state.counts, presence, frequency)
    u = z.Extract(63, 11, word(state.rng))
    chosen = z.If(temp > 0, draw(scores, temp, top_k, min_p, top_p, u), greedy(scores))
    after = State(z.Concat(state.ids, z.Unit(chosen)),
                  z.Store(state.counts, chosen, state.counts[chosen] + 1),
                  z.If(temp > 0, advance(state.rng), state.rng))
    return chosen, after


def coupled(a, b):
    return z.And(a.ids == b.ids, a.counts == b.counts, a.rng == b.rng)


def coupling():
    seed = z.BitVec("seed", 64)
    init = State(z.Empty(Trace), z.K(Int, 0), seeded(seed))
    first, s1 = sample(init, target(init.ids))
    budget = z.Int("budget")
    # A fixed prefill target, one output, no committed generated KV.
    prefill = z.Const("prefill", Logits)
    anchor0, worker1 = sample(init, prefill)
    initial = z.And(coupled(s1, worker1), s1.ids == z.Unit(anchor0), s1.counts[first] == 1,
                    z.Length(s1.ids) == 1, z.Length(s1.ids) <= budget,
                    s1.rng == z.If(temp > 0, advance(seeded(seed)), seeded(seed)))
    check("first RPC: same trace, counters, RNG and pending anchor",
          [budget >= 1, prefill == target(init.ids)], initial)
    check("same first choice suffices even with unequal prefill logits",
          [budget >= 1, first == anchor0, prefill != target(init.ids)], initial)

    ref = State(z.Const("ref", Trace), z.Const("rc", Counts), z.Const("rr", RNG))
    rpc = State(z.Const("rpc", Trace), z.Const("wc", Counts), z.Const("wr", RNG))
    # A row evaluates KV-committed tokens followed by its input (block[j]).
    kv = z.Const("committed", Trace)
    current, proposal, j, limit = z.Ints("current proposal j limit")
    row_prefix = z.Concat(kv, z.Unit(current))
    inv = [coupled(ref, rpc), row_prefix == rpc.ids, z.Not(eos(current)),
           j >= 0, j < limit]
    expected, serial = sample(ref, target(ref.ids))
    logits = z.Const("batch_row", Logits)
    token, actual = sample(rpc, logits)

    check("an EOS-free trace gains an EOS iff the new token is EOS",
          [z.Not(contains_eos(rpc.ids))], contains_eos(actual.ids) == eos(token))
    x = z.Int("id")
    emitted = z.Length(rpc.ids)
    check("per-ID counter bound", [rpc.counts[x] >= 0, rpc.counts[x] <= emitted],
          z.And(0 <= actual.counts[x], actual.counts[x] <= emitted + 1))

    # At a break commit_taps includes the current *input*. The final output
    # is still pending and becomes block[0] on restart (unless terminal).
    last = j + 1 == limit
    stop = worker_guard(j, limit, token, proposal)
    check("source guard: last row, mismatch or EOS", inv,
          stop == z.Or(last, token != proposal, eos(token)))
    anchor = z.If(stop, token, proposal)
    active = [*inv, emitted + limit - j <= budget]
    finished = z.Or(eos(expected), emitted + 1 == budget)
    post = z.And(token == expected, coupled(serial, actual), z.Length(actual.ids) == emitted + 1,
                 z.Concat(row_prefix, z.Unit(anchor)) == serial.ids,
                 z.Implies(finished, stop),
                 z.Implies(z.Not(finished), z.And(z.Not(eos(anchor)), emitted + 1 < budget)),
                 z.Implies(z.Not(stop), z.And(j + 1 < limit, token == proposal,
                                               emitted + 1 + limit - (j + 1) <= budget)))
    check("arbitrary causal target: full coupling step including EOS and budget",
          [*active, logits == target(row_prefix)], post)
    # A weaker sufficient condition if reductions differ on this input.
    check("same choice alone preserves coupling, even with unequal logits",
          [*active, token == expected, logits != target(row_prefix)], post)

    # Mutants use the first row after a legal one-token start; neither an
    # impossible history nor negative counters can witness these failures.
    fixture = [*active, coupled(ref, s1), current == 7, j == 0, limit == 2,
               logits == target(row_prefix), temp == 1, budget == 3]
    mismatch = [*fixture, token == 11, proposal == 12]
    check("continuing past mismatch", mismatch,
          z.Concat(row_prefix, z.Unit(proposal)) == serial.ids, mutant=True)
    check("counting rejected proposal", mismatch,
          z.Store(rpc.counts, proposal, rpc.counts[proposal] + 1) == serial.counts, mutant=True)
    check("extra draft RNG draw", mismatch,
          advance(actual.rng) == serial.rng, mutant=True)
    check("ignoring matched EOS", [*fixture, token == proposal, eos(token)],
          z.Or(last, token != proposal), mutant=True)
    check("allowing target to read a future draft token", mismatch,
          sample(rpc, target(z.Concat(row_prefix, z.Unit(proposal))))[0] == expected, mutant=True)


def reduction():
    # An allowed change in reduction order can cross a sampling boundary.
    fp = z.Float32()
    a, b, c, rival = [z.FPVal(x, fp) for x in (1, 2 ** -24, -1, 2 ** -25)]
    left = z.fpAdd(z.RNE(), z.fpAdd(z.RNE(), a, b), c)
    right = z.fpAdd(z.RNE(), a, z.fpAdd(z.RNE(), b, c))
    check("binary32 reassociation can flip greedy and top_k=1", [],
          z.And(z.fpLT(left, rival), z.fpGT(right, rival)))


def worker_test():
    source = Path(__file__).resolve().with_name("worker_test.cpp")
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "worker_test"
        subprocess.run([*shlex.split(os.environ.get("CXX", "c++")), "-std=c++17",
                        "-O2", str(source), "-o", str(binary)], check=True)
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    begin_guard()
    bounds()
    coupling()
    reduction()
    worker_test()
