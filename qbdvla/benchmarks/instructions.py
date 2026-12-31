"""Instruction variants of the LIBERO runner.

The task (goal predicate, scene, initial states) never changes; only the text the
policy is conditioned on does. Modes:

* ``original``   - the benchmark's official instruction.
* ``paraphrase`` - a hand-written, meaning-preserving rewrite (``variant`` picks one).
* ``swap``       - the official instruction of *another* task in the same suite
                   (``(task_id + 1 + variant) % n``). Success is still judged on the
                   original goal, so a policy that reads language should now fail
                   (it is told to do something else), while one that ignores language
                   is unaffected: ``success(original) - success(swap)`` measures
                   language reliance.
* ``shuffle``    - the original words in a deterministic random order (syntax broken,
                   bag-of-words preserved).
* ``empty``      - the empty string.
"""

from __future__ import annotations

import random

__all__ = ["MODES", "PARA_MODES", "PARAPHRASES", "perturb", "paraphrase_of", "libero_para"]

#: LIBERO-Para (Kim et al., 2026) held-out paraphrases of the LIBERO-Goal instructions, by category:
#: action expression only / object reference only / both. These modes read a fixed subset of LIBERO-Para from the
#: JSON file named by ``QBD_LIBERO_PARA_SUBSET`` (the subset is not part of this repository), and
#: ``instruction_variant`` indexes it. None of these sentences is used during allocation.
PARA_MODES = ("para_act", "para_obj", "para_comp")
MODES = ("original", "paraphrase", "swap", "shuffle", "empty") + PARA_MODES
_PARA_SUBSET: dict | None = None


def _para_subset() -> dict:
    global _PARA_SUBSET
    if _PARA_SUBSET is None:
        import json, os
        from pathlib import Path
        path = os.environ.get("QBD_LIBERO_PARA_SUBSET") or str(Path(__file__).resolve().parents[2] / "docs/method/libero_para_subset.json")
        _PARA_SUBSET = json.load(open(path))
    return _PARA_SUBSET


def libero_para(instruction: str, category: str, variant: int = 0) -> str:
    """The ``variant``-th pre-registered LIBERO-Para paraphrase of ``instruction`` in ``category``."""
    tasks = _para_subset()["tasks"]
    if instruction not in tasks:
        raise ValueError(f"no LIBERO-Para paraphrases for {instruction!r} (LIBERO-Goal instructions only)")
    lst = tasks[instruction][category]
    if not 0 <= variant < len(lst):
        raise ValueError(f"LIBERO-Para variant {variant} out of range for {instruction!r}/{category} (have {len(lst)})")
    return lst[variant]["text"]

_GOAL: dict[str, list[str]] = {
    "open the middle drawer of the cabinet": [
        "pull open the cabinet's middle drawer",
        "slide out the middle drawer in the cabinet",
    ],
    "put the bowl on the stove": [
        "place the bowl onto the stove",
        "move the bowl so it sits on the stove",
    ],
    "put the wine bottle on top of the cabinet": [
        "place the wine bottle on the cabinet top",
        "set the bottle of wine on top of the cabinet",
    ],
    "open the top drawer and put the bowl inside": [
        "open the top drawer, then place the bowl in it",
        "pull out the top drawer and put the bowl into it",
    ],
    "put the bowl on top of the cabinet": [
        "place the bowl on the cabinet top",
        "set the bowl on top of the cabinet",
    ],
    "push the plate to the front of the stove": [
        "slide the plate to the front of the stove",
        "move the plate forward to the front of the stove",
    ],
    "put the cream cheese in the bowl": [
        "place the cream cheese into the bowl",
        "drop the cream cheese inside the bowl",
    ],
    "turn on the stove": [
        "switch the stove on",
        "turn the stove on",
    ],
    "put the bowl on the plate": [
        "place the bowl onto the plate",
        "set the bowl down on the plate",
    ],
    "put the wine bottle on the rack": [
        "place the wine bottle onto the rack",
        "set the bottle of wine on the rack",
    ],
}

_SPATIAL_PREFIX = "pick up the black bowl "
_SPATIAL_SUFFIX = " and place it on the plate"


def _spatial_paraphrases(instruction: str) -> list[str] | None:
    if instruction.startswith(_SPATIAL_PREFIX) and instruction.endswith(_SPATIAL_SUFFIX):
        where = instruction[len(_SPATIAL_PREFIX):-len(_SPATIAL_SUFFIX)]
        return [f"grab the black bowl {where} and put it on the plate",
                f"place the black bowl {where} onto the plate"]
    return None


PARAPHRASES: dict[str, list[str]] = dict(_GOAL)


def paraphrase_of(instruction: str, variant: int = 0) -> str:
    key = " ".join(instruction.strip().lower().split())
    options = PARAPHRASES.get(key) or _spatial_paraphrases(key)
    if not options:
        raise KeyError(f"no paraphrase table entry for instruction {instruction!r}")
    return options[variant % len(options)]


def perturb(mode: str, instruction: str, task_id: int, suite_instructions: list[str], variant: int = 0) -> str:
    """Return the instruction the policy should be conditioned on for ``task_id``."""
    if mode == "original":
        return instruction
    if mode == "paraphrase":
        return paraphrase_of(instruction, variant)
    if mode in PARA_MODES:
        return libero_para(instruction, mode[len("para_"):], variant)
    if mode == "swap":
        n = len(suite_instructions)
        if n < 2:
            raise ValueError("swap needs at least two tasks in the suite")
        other = suite_instructions[(task_id + 1 + variant) % n]
        if other == instruction:  # identical text elsewhere in the suite; step further
            other = suite_instructions[(task_id + 2 + variant) % n]
        return other
    if mode == "shuffle":
        words = instruction.split()
        rng = random.Random(1000 * variant + task_id)
        for _ in range(20):
            rng.shuffle(words)
            if words != instruction.split():
                break
        return " ".join(words)
    if mode == "empty":
        return ""
    raise ValueError(f"unknown instruction mode {mode!r}; expected one of {MODES}")
