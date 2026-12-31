"""Task-guided bit allocation (Section 3.3 of the paper) and configuration selection (Section 3.4).

A stage starts from its initial configuration: full precision for the weight stage, an accepted allocation for a later
stage. Every candidate lowers one layer group by one level while every other group keeps its current level, and it is
scored by closed-loop task success on short evaluation batches ("probes", one episode per task, see ``probe.py``).
Candidates are tried in order of decreasing cost saving, and the first one that passes the acceptance rule of
Section 3.2 (:func:`race`) against the floor ``tau`` x the full-precision score is accepted. After every accepted move
the previously rejected moves become eligible again, because the effect of lowering a group depends on the levels of
the other groups.

Weights are quantized in place, so the runner keeps one CPU copy of every group weight and restores it between
configurations. Activation hooks are removed between configurations. Every batch result is appended to a JSONL log
keyed by configuration, which makes a run resumable: a rerun skips everything already scored.
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from ..quant.apply import remove_activation_hooks
from .space import Config, SearchSpace

log = logging.getLogger(__name__)


class _BudgetExhausted(RuntimeError):
    """Raised inside a probe block when the episode budget runs out.

    Exhaustion is a *stopping condition*, not a failure: the descent so far is a valid
    (if budget-limited) result, so ``qbd_search`` catches this, records that the run stopped on
    budget, and returns the path it has. Letting it propagate would throw away every probe
    episode spent.
    """

__all__ = ["WeightVault", "ProbeCache", "race", "qbd_search", "select_point", "SearchResult"]


class WeightVault:
    """CPU snapshot of every group layer's weights; restore() undoes quantization."""

    def __init__(self, space: SearchSpace):
        self.space = space
        self._saved: dict[str, torch.Tensor] = {}
        for g in space.groups:
            for qual, mod in space.group_layers(g.name):
                self._saved[qual] = mod.weight.detach().to("cpu", copy=True)
        log.info("weight vault: %d layers snapshotted (%.1f MB)",
                 len(self._saved),
                 sum(t.numel() * t.element_size() for t in self._saved.values()) / 2 ** 20)

    @torch.no_grad()
    def restore(self) -> None:
        for g in self.space.groups:
            for qual, mod in self.space.group_layers(g.name):
                mod.weight.data.copy_(self._saved[qual].to(mod.weight.device))
                if hasattr(mod, "_qbd_quantized_with"):
                    delattr(mod, "_qbd_quantized_with")
            remove_activation_hooks(self.space.cmap.roots(g.component))


class ProbeCache:
    """JSONL-backed memo of config -> probe result; makes searches resumable."""

    def __init__(self, path: Path):
        self.path = path
        self._mem: dict[str, dict] = {}
        if path.exists():
            for line in path.open():
                try:
                    rec = json.loads(line)
                    self._mem[rec["key"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue
            log.info("probe cache: %d entries loaded from %s", len(self._mem), path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, cfg: Config) -> dict | None:
        return self._mem.get(cfg.key())

    def put(self, cfg: Config, rec: dict) -> dict:
        rec = {"key": cfg.key(), "levels": cfg.levels, **rec}
        self._mem[cfg.key()] = rec
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec


@dataclass
class SearchResult:
    path: list[dict]        # accepted configs in order, with budgets and scores
    frontier: list[dict]    # same, deduplicated by budget (monotone)
    probes_episodes: int    # total probe episodes spent
    wall_s: float
    stopped_on_budget: bool = False   # True if the descent ended on --max-episodes, not on the space


def _no_success(rec: dict) -> bool:
    """True when a scored record holds no successful episode (for several instruction modes: in none of them)."""
    per = rec.get("per_mode")
    if per:
        return max(int(v) for v in per.values()) == 0
    return int(rec.get("successes", 0)) == 0 and int(rec.get("n", 0)) > 0


def _wilson(successes: int, n: int, z: float) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, center - half), min(1.0, center + half)


def select_point(result: dict, *, z: float = 1.28, mode: str | None = "original") -> dict:
    """The operating point reported for a search: the *cheapest* accepted configuration whose probe score is
    statistically indistinguishable from the best probe score on the accepted path, i.e. whose one-sided Wilson
    upper bound (at the racing z, 90 %) reaches that maximum. A point accepted after one block at 10/10 and a
    point raced to 27/30 are thereby compared on their uncertainty, not on raw fractions: a late move that lowers
    the probe score beyond noise (X-VLA) is not reported as the operating point, while noise-level fluctuations
    among early, expensive points do not pull the selection away from the endpoint. For searches with several
    instruction renderings the official-instruction score (``score_modes[mode]``) is used, which coincides with
    the success-only rule; the per-mode floors already guarantee the other renderings.
    Returns the path entry plus ``index``, ``best_score`` and ``rule``."""
    path = result["path"]
    # a continuation run (``ref_score`` set) starts from an allocation that an earlier run accepted, so its first
    # path entry is a compression result like the others
    from_alloc = bool(result.get("start_is_allocation"))

    def score_of(p):
        sm = p.get("score_modes") or {}
        return float(sm.get(mode, p["score"])) if mode else float(p["score"])

    best = max(score_of(p) for p in (path if from_alloc else path[1:])) if len(path) > 1 else score_of(path[0])
    cands = []
    for i, p in enumerate(path):
        if i == 0 and len(path) > 1 and not from_alloc:
            continue                            # the unquantized anchor is never a compression result
        n = int(p["n"]); k = round(score_of(p) * n)
        _, hi = _wilson(k, n, z)
        if hi >= best - 1e-9:
            cands.append((p["w_bits_eff"] + p["a_bits_eff"], -i, p))
    bud, negi, p = min(cands, key=lambda t: (t[0], t[1]))
    return {**p, "index": -negi, "best_score": best, "rule": f"cheapest accepted point whose one-sided Wilson upper bound (z={z}) on the "
            f"{mode or 'probe'} score reaches the best {mode or 'probe'} score on the path ({best:.3f})"}


def race(
    cfg: Config,
    floor: float | None,
    run_block,                    # (cfg, block_idx) -> successes out of block_size
    cache: ProbeCache,
    *,
    block_size: int,
    max_blocks: int,
    z_accept: float = 1.28,       # bound for acceptance
    z_reject: float = 1.96,       # wider bound for rejection
) -> tuple[str, dict]:
    """Acceptance rule for one configuration against the floor (Section 3.2).

    Batches are added one at a time. The configuration is accepted when the lower Wilson bound of its success rate
    (``z_accept``) reaches ``floor``, and rejected when the upper bound (``z_reject``) is at most ``floor``. After
    ``max_blocks`` batches the point estimate decides. Rejection uses the wider bound because a configuration
    accepted by mistake is still checked by the final evaluation, while a configuration rejected by mistake is
    dropped from the path. Cached counts are reused across calls, so a configuration that is tried again only
    runs the batches it still needs.
    """
    st = cache.get(cfg) or {}
    succ, n = int(st.get("successes", 0)), int(st.get("n", 0))
    per: dict[str, int] = {m: int(v) for m, v in (st.get("per_mode") or {}).items()}
    # Multi-mode probes (grounding-aware search) return one count per instruction mode and are
    # judged against one floor per mode: unsafe as soon as any mode is unsafe, safe only when
    # every mode is safe. The scalar case is the same test with a single unnamed mode.
    while True:
        if floor is None:                       # anchor mode: exhaust the budget
            if n >= max_blocks * block_size:
                verdict = "anchor"
                break
        elif n > 0:
            floors = floor if isinstance(floor, dict) else {None: floor}
            counts = per if per else {None: succ}
            if any(m not in counts for m in floors):
                raise ValueError(f"probe returned modes {sorted(counts)} but floors are for {sorted(floors)}")
            if all(_wilson(counts[m], n, z_accept)[0] >= floors[m] for m in floors):
                verdict = "safe"
                break
            if any(_wilson(counts[m], n, z_reject)[1] <= floors[m] for m in floors):
                verdict = "unsafe"
                break
            if n >= max_blocks * block_size:
                verdict = "safe" if all(counts[m] / n >= floors[m] for m in floors) else "unsafe"
                break
        got = run_block(cfg, n // block_size)
        if isinstance(got, dict):
            for m, v in got.items():
                per[m] = per.get(m, 0) + int(v)
            succ = min(per.values())
        else:
            succ += int(got)
        n += block_size
        cache.put(cfg, {"successes": succ, "n": n, "score": succ / n, **({"per_mode": dict(per)} if per else {})})
    rec = {"successes": succ, "n": n, "score": succ / max(n, 1), "verdict": verdict,
           **({"per_mode": dict(per), "score_modes": {m: v / max(n, 1) for m, v in per.items()}} if per else {})}
    cache.put(cfg, rec)
    return verdict, rec


def qbd_search(
    space: SearchSpace,
    run_block,                    # (cfg, block_idx) -> successes out of block_size
    cache: ProbeCache,
    *,
    tau: float = 0.90,
    min_anchor: float = 0.5,
    block_size: int = 10,
    max_blocks: int = 3,
    max_episodes: int = 6000,
    retry_rejected: bool = True,
    drop_zero: bool = False,
    min_saving: float = 0.0,
    order: str = "desc",
    order_seed: int = 0,
    ref_score: float | None = None,
) -> SearchResult:
    """One stage of the bit allocation.

    Candidates are tried in order of decreasing bit saving and the first one
    that passes the acceptance rule is accepted. Close calls receive more
    episodes, clear calls almost none. Rejected moves become eligible again
    after every accept (they are new joint configurations then), so a move
    that fails at first can pass after another group has changed.

    ``drop_zero`` (off by default) removes one kind of re-trial: a move whose batch had no
    successful episode is not tried again after later accepts. Such a move is rejected after one
    batch each time, so every skipped re-trial saves exactly one batch. Moves rejected with
    successes are still tried again.

    ``min_saving`` (0 by default: every move is a candidate) is the smallest cost reduction, in
    bits of the parameter-weighted cost W + A, that a move must bring to be proposed. A group that
    holds a negligible share of the parameters (the 29k-parameter output projection of the
    OpenVLA-OFT action head: at most 5e-5 bits) cannot pay for the risk of lowering it, and the
    batches of one suite cannot rule that risk out.

    ``order`` is the candidate-order ablation: ``desc`` (default) tries the largest
    saving first, ``asc`` the smallest saving first, ``random`` a fresh shuffle at
    every step (``order_seed``; the draws depend only on the seed and the step, so a
    resumed run replays the same order).

    ``ref_score`` makes the run a *continuation*: the first level of every group's menu
    is an allocation that an earlier run accepted, and the floor stays ``tau`` x the
    full-precision score of that run (``ref_score``) instead of being re-estimated from
    the starting point. The starting allocation keeps its cached record (it is scored
    against the floor only when the cache does not hold it) and is then scored on every
    batch (``max_blocks``), as the full-precision reference of a first run is: the
    reported point (:func:`select_point`) compares it with the configurations of this
    run, and a record of the one batch after which the earlier run accepted it (10/10)
    would otherwise set the best score of the path on its own.
    """
    if order not in ("desc", "asc", "random"):
        raise ValueError(f"order {order!r} not in ('desc', 'asc', 'random')")
    if min_saving < 0:
        raise ValueError(f"min_saving {min_saving!r} is negative")
    order_rng = random.Random(order_seed)
    t0 = time.time()
    spent = {"eps": 0}

    def counted_block(cfg, i):
        if spent["eps"] >= max_episodes:
            raise _BudgetExhausted(f"probe episode budget exhausted ({max_episodes})")
        got = run_block(cfg, i)
        spent["eps"] += block_size
        return got

    current = space.initial()
    if ref_score is not None:
        base = cache.get(current)
        if not base or not base.get("n") or base.get("verdict") not in ("safe", "anchor"):
            verdict, base = race(current, tau * ref_score, counted_block, cache,
                                 block_size=block_size, max_blocks=max_blocks)
            if verdict != "safe":
                raise RuntimeError(f"the starting allocation {current.pretty()} does not pass the floor "
                                   f"{tau * ref_score:.3f} ({base['successes']}/{base['n']}); a continuation "
                                   "must start from an accepted allocation")
        if int(base["n"]) < max_blocks * block_size:
            # the starting allocation on every batch (anchor mode: the cached batches count, the missing ones run)
            n0 = int(base["n"])
            try:
                _, base = race(current, None, counted_block, cache,
                               block_size=block_size, max_blocks=max_blocks)
            except _BudgetExhausted as exc:
                raise RuntimeError(f"{exc}: the budget did not cover the starting allocation on every batch; "
                                   "raise --max-episodes") from None
            log.info("QbD-VLA continuation: starting allocation scored on every batch (%d -> %d episodes)",
                     n0, base["n"])
        if base["score"] < tau * ref_score:
            log.warning("QbD-VLA continuation: the starting allocation scores %.3f on every batch, below the floor %.3f",
                        base["score"], tau * ref_score)
        log.info("QbD-VLA continuation from %s (score %.3f, n=%d)", current.pretty(), base["score"], base["n"])
        base = {**base, "score": float(ref_score), "start_score": base["score"], "start_n": base["n"]}
        base.pop("per_mode", None)
    else:
        # the anchor sets the floor -> estimate it at full budget
        try:
            _, base = race(current, None, counted_block, cache,
                           block_size=block_size, max_blocks=max_blocks)   # anchor: exhaust the budget
        except _BudgetExhausted as exc:
            raise RuntimeError(f"{exc}: the budget did not even cover the full-precision anchor; "
                               "raise --max-episodes or lower --probe-blocks/--probe-tasks") from None
    if base.get("per_mode"):
        # one relative floor per instruction mode: the official-instruction floor is exactly the
        # success-only search's, and each extra mode adds its own constraint
        floor = {m: tau * v / base["n"] for m, v in base["per_mode"].items()}
        log.info("QbD-VLA anchor per mode %s (n=%d) -> floors %s",
                 {m: round(v / base["n"], 3) for m, v in base["per_mode"].items()}, base["n"],
                 {m: round(f, 3) for m, f in floor.items()})
    else:
        floor = tau * base["score"]
        log.info("QbD-VLA anchor %.3f (n=%d) -> floor %.3f", base["score"], base["n"], floor)
    if base["score"] < min_anchor:
        # A relative criterion is meaningless when the full-precision policy itself cannot
        # solve the probe tasks (e.g. a probe horizon shorter than the tasks need): every
        # move would pass and the search degenerates to uniform lowest precision.
        raise RuntimeError(
            f"full-precision probe score {base['score']:.2f} < min_anchor {min_anchor}: the probe "
            "horizon/tasks do not let the reference policy succeed, so tau-relative acceptance "
            "is vacuous; lengthen --probe-horizon or change the probe tasks")

    path = [{"levels": dict(current.levels), "score": base.get("start_score", base["score"]),
             "n": base.get("start_n", base["n"]),
             **({"score_modes": base["score_modes"]} if base.get("score_modes") and ref_score is None else {}),
             **space.budget(current)}]
    stopped_on_budget = False
    rejected: set[tuple[str, str]] = set()   # only consulted when retry_rejected is False
    dead: set[tuple[str, str]] = set()       # rejected without a success; only filled when drop_zero is set
    while True:
        moves = space.moves(current)
        if not retry_rejected:
            moves = [m for m in moves if (m[0], m[1]) not in rejected]
        elif dead:
            moves = [m for m in moves if (m[0], m[1]) not in dead]
        b_now = space.budget(current)

        def saving(m, b_now=b_now):
            b = space.budget(m[2])
            return (b_now["w_bits_eff"] - b["w_bits_eff"]) + (b_now["a_bits_eff"] - b["a_bits_eff"])

        if min_saving > 0:
            moves = [m for m in moves if saving(m) >= min_saving]
        if not moves:
            break
        if order == "random":
            ranked = list(moves)
            order_rng.shuffle(ranked)
        else:
            ranked = sorted(moves, key=saving, reverse=(order == "desc"))
        accepted = None
        try:
            for gname, level, cfg in ranked:
                verdict, rec = race(cfg, floor, counted_block, cache,
                                    block_size=block_size, max_blocks=max_blocks)
                log.info("  race %-16s -> %-8s %s (%d/%d)", gname, level, verdict, rec["successes"], rec["n"])
                if verdict == "safe":
                    accepted = (gname, level, cfg, rec)
                    break
                rejected.add((gname, level))
                if drop_zero and _no_success(rec):
                    dead.add((gname, level))
        except _BudgetExhausted as exc:
            stopped_on_budget = True
            log.warning("QbD-VLA: %s; returning the %d-step path found so far", exc, len(path) - 1)
            break
        if accepted is None:
            log.info("QbD-VLA: no safe move; stopping at %s", current.pretty())
            break
        gname, level, cfg, rec = accepted
        current = cfg
        log.info("QbD-VLA accept %s -> %s  score %.3f  budget %s", gname, level, rec["score"], space.budget(current))
        path.append({"levels": dict(current.levels), "score": rec["score"], "n": rec["n"],
                     **({"score_modes": rec["score_modes"]} if rec.get("score_modes") else {}),
                     **space.budget(current)})

    frontier = []
    best = -1.0
    for step in reversed(path):
        if step["score"] > best:
            frontier.append(step)
            best = step["score"]
    frontier.reverse()
    return SearchResult(path=path, frontier=frontier, probes_episodes=spent["eps"],
                      wall_s=time.time() - t0, stopped_on_budget=stopped_on_budget)
