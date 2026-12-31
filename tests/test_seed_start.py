"""scripts/seed_start.py: the start record of a run over the larger group set."""
import json
import subprocess
import sys
from pathlib import Path

from qbdvla.search.space import Config, WEIGHT_LEVELS, full_groups

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "seed_start.py"


def _source(tmp_path, verdict="safe"):
    src = tmp_path / "src"; src.mkdir()
    sel = {"ve": "W3", "llm": "W3", "ah_attn": "W8", "ah_adarms_in": "W8", "ah_adarms_post": "W8", "ah_mlp": "W4",
           "ah_plumbing": "BASELINE"}
    other = dict(sel, ve="W2")
    (src / "result.json").write_text(json.dumps({"selected": {"levels": sel, "score": 0.8, "n": 30}}))
    rows = [{"key": Config(sel).key(), "levels": sel, "successes": 7, "n": 10, "score": 0.7},          # a partial record
            {"key": Config(other).key(), "levels": other, "successes": 19, "n": 30, "score": 19 / 30, "verdict": "unsafe"},
            {"key": Config(sel).key(), "levels": sel, "successes": 24, "n": 30, "score": 0.8, "verdict": verdict}]
    (src / "probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return src, sel


def _run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


def test_start_record_has_the_key_of_the_continuation(tmp_path):
    src, sel = _source(tmp_path)
    dst = tmp_path / "dst"
    r = _run(src, dst, "pi05")
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in (dst / "probes.jsonl").open()]
    assert len(rows) == 1
    row = rows[0]
    # the continuation starts from the first level of every menu: the selected level, added groups at full precision
    start = {g.name: sel.get(g.name, WEIGHT_LEVELS[0]) for g in full_groups("pi05")}
    assert set(start) - set(sel) == {"mp", "emb"}
    assert row["key"] == Config(start).key() and row["levels"] == start
    assert (row["successes"], row["n"], row["verdict"]) == (24, 30, "safe")       # the final record, not the partial one
    # a second call leaves an existing cache alone
    (dst / "probes.jsonl").write_text((dst / "probes.jsonl").read_text() + "{}\n")
    assert _run(src, dst, "pi05").returncode == 0
    assert (dst / "probes.jsonl").read_text().endswith("{}\n")


def test_no_record_without_a_final_verdict(tmp_path):
    src, _ = _source(tmp_path, verdict="unsafe")
    dst = tmp_path / "dst"
    r = _run(src, dst, "pi05")
    assert r.returncode != 0 and not (dst / "probes.jsonl").exists()
