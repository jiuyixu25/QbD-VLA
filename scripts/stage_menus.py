#!/usr/bin/env python
"""Level menus of the stages that follow the weight stage.

Reads the allocation selected by a finished run and prints the JSON for ``qbdvla search --group-levels``. Every group
keeps its selected level as the first entry of its menu.

    stage_menus.py <search dir> act            # activation stage: under the selected weight level L of every group,
                                               # the menu L, L+A8, L+A6, L+A4
    stage_menus.py <search dir> rest <model>   # for --groups full: every group of the run keeps its selected level
                                               # (a one-entry menu), and the groups the run did not have (the
                                               # single-layer projector of pi0 and pi0.5, the token embedding table)
                                               # get the weight levels

In ``rest`` mode the levels of the added groups stop at the lowest weight bit width that the selected allocation
uses, and the levels of a token embedding table stop at ``EMB_MIN_WBITS`` (4) if that is higher. ``QBD_MIN_WBITS`` and
``QBD_EMB_MIN_WBITS`` override the two limits.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qbdvla.search.greedy import select_point  # noqa: E402

A_LADDER = (8, 6, 4)
#: lowest weight bit width in the levels of a token embedding table
EMB_MIN_WBITS = 4


def split(level: str) -> tuple[int, int]:
    """(weight bits, activation bits) of a level string, 16 = released precision."""
    key = level.upper()
    if key in ("BASELINE", "FP", "BF16", "FP32", "FP16", "NONE", "W16"):
        return 16, 16
    m = re.fullmatch(r"W(\d+)(?:A(\d+))?", key)
    if not m:
        raise SystemExit(f"cannot read level {level!r}")
    return int(m.group(1)), int(m.group(2) or 16)


def name(w: int, a: int) -> str:
    if w >= 16 and a >= 16:
        return "BASELINE"
    return f"W{w}" + (f"A{a}" if a < 16 else "")


def menus(levels: dict[str, str], ladder: str) -> dict[str, list[str]]:
    if ladder != "act":
        raise SystemExit(f"unknown ladder {ladder!r} (act, rest)")
    out = {}
    for g, lvl in levels.items():
        w, a = split(lvl)
        steps = [name(w, b) for b in A_LADDER if b < a]
        out[g] = [name(w, a)] + steps
    return out


def rest_menus(levels: dict[str, str], model: str) -> dict[str, list[str]]:
    from qbdvla.search.space import WEIGHT_LEVELS, full_groups
    out = {g: [name(*split(lvl))] for g, lvl in levels.items()}
    new = [g.name for g in full_groups(model) if g.name not in out]
    if not new:
        raise SystemExit(f"{model}: the run already has every group of the full set")
    floor = int(os.environ.get("QBD_MIN_WBITS") or min(split(lvl)[0] for lvl in levels.values()))
    table_floor = max(floor, int(os.environ.get("QBD_EMB_MIN_WBITS") or EMB_MIN_WBITS))
    tables = {g.name for g in full_groups(model) if g.embedding}
    for g in new:
        low = table_floor if g in tables else floor
        out[g] = [lv for lv in WEIGHT_LEVELS if split(lv)[0] >= low]
    return out


def main() -> None:
    run, ladder = sys.argv[1], sys.argv[2]
    r = json.loads((Path(run) / "result.json").read_text())
    sel = r.get("selected") or select_point(r)
    if ladder == "rest":
        print(json.dumps(rest_menus(sel["levels"], sys.argv[3]), sort_keys=True))
    else:
        print(json.dumps(menus(sel["levels"], ladder), sort_keys=True))


if __name__ == "__main__":
    main()
