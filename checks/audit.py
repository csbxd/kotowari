"""Check recorded regressions. This does not establish BF16 numerical equivalence."""

import json
import re
from pathlib import Path

root = Path("validation")


def records(name):
    return [json.loads(line) for line in (root / (name + ".jsonl")).read_text().splitlines()]


def verify():
    full = json.loads((root / "full/summary.json").read_text())
    log = (root / "full/run.log").read_text()
    assert (root / "full/rc").read_text().strip() == "0"
    assert all(x["correct"] for x in full["needles"]) and not full["kernel_errors"]
    assert full["greedy_match"] == [80, 64, 128]
    assert "1048576/1048576" in log and "KV populated through 1048576" in log
    assert not re.search(r"(fallback|nonfinite|mismatch)=[1-9]", log)
    assert (root / "binary.sha256").read_text().split()[0] == (
        root / "full/inputs.sha256"
    ).read_text().split()[0]
    # These tolerances track the previous dense reference. They do not
    # establish that deviations are due to reduction order alone.
    for model in ("base", "sp"):
        rows = records(model)
        assert sum(r["argmax_same"] for r in rows) == sum(r["positions"] for r in rows) == 134
        assert all(abs(r["d_nll"]) < 0.01 and r["cosine"] > 0.999 for r in rows)
    engine = records("engine")
    turns = [r for r in engine if r["test"] == "multi_turn"]
    assert len(turns) == 2
    for r in turns:
        assert r["cold_hash"] == r["hit_hash"] == r["same_hash"] and r["same_tokens"]
        assert r["hit"]["cache_n"] > 2048 and r["max_abs"] == 0
    samples = [r for r in engine if r["test"] == "coupled"]
    assert sum(r["count"] for r in samples if r["temperature"] > 0) == 384
    assert all(r["off_sha"] == r["dflash_sha"] and r["same"] for r in samples)
    unit = {r["test"]: r for r in engine}
    assert unit["max_image"]["tokens"] == 4096 and unit["max_image"]["finite"]
    assert unit["media_prefix"]["bit_equal"]
    assert (
        unit["vision"]["stable_mean"] > 0.99 and unit["vision"]["argmax"] == unit["vision"]["ref_argmax"]
    )
    answer = json.loads((root / "answer.json").read_text())
    assert (
        answer["argmax_same"] == answer["tokens"]
        and answer["engine_correct"]
        and answer["reference_correct"]
    )
    api = records("api")
    assert [r["cached"] for r in api if r["test"] == "alias"] == [0, 391, 0, 391, 0, 0, 0]
    assert sum(r["test"] == "queue" and r["cold_match"] for r in api) == 4
    assert sum(r["test"] == "visual" and r["correct"] for r in api) == 6
    assert sum(r["test"] == "effort" and r["sse_equal"] and r["answer_ok"] for r in api) == 4
    assert any(r["test"] == "tool_round_trip" and r["followup_correct"] for r in api)
    assert any(r["test"] == "abort" and r["cold_match"] for r in api)
    live = records("live")
    assert sum(r["test"] == "idle_after_image" and r["before"] == r["after"] for r in live) == 6
    assert live[-1]["match"] and live[-1]["three_keys"]
    if (root / "opencode.jsonl").exists():
        assert sum(r["correct"] for r in records("opencode")) == 2
    if (root / "service.txt").exists():
        assert "ActiveState=active" in (root / "service.txt").read_text()
    print("Recorded regression checks passed. Native BF16 equivalence remains unverified.")


if __name__ == "__main__":
    verify()
