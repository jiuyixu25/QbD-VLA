#!/usr/bin/env python
"""Start record of a run over a larger group set.

    seed_start.py <source search dir> <new search dir> <model>

A run with ``--groups full`` starts from the allocation that the source run selected, with the added groups at full
precision. That is the configuration the source run already scored, under a longer key. This writes its record under
the new key into ``<new search dir>/probes.jsonl`` (only when that file does not exist), so that the new run does not
score its starting allocation a second time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qbdvla.search.greedy import select_point  # noqa: E402
from qbdvla.search.space import Config, full_groups  # noqa: E402


def main() -> None:
    src, dst, model = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out = dst / "probes.jsonl"
    if out.exists() and out.stat().st_size:
        print(f"{out} exists, left as it is")
        return
    r = json.loads((src / "result.json").read_text())
    sel = r.get("selected") or select_point(r)
    levels = dict(sel["levels"])
    key = Config(levels).key()
    rec = None
    for line in (src / "probes.jsonl").open():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        if x.get("key") == key:
            rec = x                                  # the last record of a configuration is its final one
    if rec is None or rec.get("verdict") not in ("safe", "anchor") or not rec.get("n"):
        raise SystemExit(f"{src}: no final record of the selected allocation ({key})")
    new = {g.name: levels.get(g.name, "BASELINE") for g in full_groups(model)}
    missing = set(levels) - set(new)
    if missing:
        raise SystemExit(f"{model}: groups {sorted(missing)} of the source run are not in the full group set")
    row = {k: v for k, v in rec.items() if k not in ("key", "levels")}
    row = {"key": Config(new).key(), "levels": new, **row, "verdict": "safe", "copied_from": str(src)}
    dst.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row) + "\n")
    print(f"{out}: start record {row['successes']}/{row['n']} from {src}")


if __name__ == "__main__":
    main()
