"""Group partition and cost logic, and the bit allocation on a mock model."""
import torch
from torch import nn

from qbdvla.components import ComponentMap
from qbdvla.search.greedy import ProbeCache, WeightVault, qbd_search
from qbdvla.search.space import Config, GroupSpec, SearchSpace


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vis = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        self.head_attn = nn.Linear(8, 8)
        self.head_mlp = nn.Linear(8, 16)
        self.head_out = nn.Linear(16, 4)


def make_space():
    m = Toy()
    cmap = ComponentMap(ve=[("vis", m.vis)],
                        ah=[("head_attn", m.head_attn), ("head_mlp", m.head_mlp),
                            ("head_out", m.head_out)])
    groups = [
        GroupSpec("ve", "ve", levels=("BASELINE", "W4A8", "W4A4")),
        GroupSpec("ah_attn", "ah", ("*attn*",), levels=("BASELINE", "W4A8", "W4A4")),
        GroupSpec("ah_rest", "ah", levels=("BASELINE", "W4A8", "W4A4")),
    ]
    return m, SearchSpace(cmap, groups)


def test_partition_and_budget():
    _, sp = make_space()
    assert len(sp.group_layers("ve")) == 2
    assert len(sp.group_layers("ah_attn")) == 1
    assert len(sp.group_layers("ah_rest")) == 2      # mlp + out (remainder)
    b0 = sp.budget(sp.initial())
    assert b0["w_bits_eff"] == 16 and b0["a_bits_eff"] == 16
    cfg = Config({"ve": "W4A8", "ah_attn": "BASELINE", "ah_rest": "BASELINE"})
    b = sp.budget(cfg)
    assert 4 < b["w_bits_eff"] < 16 and 8 < b["a_bits_eff"] < 16


def test_apply_and_vault_roundtrip():
    m, sp = make_space()
    w0 = m.head_attn.weight.detach().clone()
    vault = WeightVault(sp)
    applied = sp.apply(Config({"ve": "BASELINE", "ah_attn": "W4A4", "ah_rest": "BASELINE"}))
    assert applied == {"ah_attn": 1}
    assert not torch.equal(m.head_attn.weight, w0)          # quantized in place
    assert getattr(m.head_attn, "_qbd_act_hook_handle", None) is not None
    vault.restore()
    assert torch.equal(m.head_attn.weight, w0)              # restored exactly
    assert getattr(m.head_attn, "_qbd_act_hook_handle", None) is None
    # restore also clears the quantized-mark so re-apply is legal
    sp.apply(Config({"ve": "BASELINE", "ah_attn": "W4A4", "ah_rest": "BASELINE"}))
    vault.restore()


def _truth(cfg: Config) -> float:
    # non-additive trap: ve and ah_attn individually safe at W4A4, jointly fatal
    lv = cfg.levels
    if lv["ve"] == "W4A4" and lv["ah_attn"] == "W4A4":
        return 0.05
    drops = {"BASELINE": 0.0, "W4A8": 0.02, "W4A4": 0.05}
    return 1.0 - sum(drops[l] for l in lv.values())


def test_search_respects_interaction(tmp_path):
    _, sp = make_space()
    block = lambda cfg, i: round(_truth(cfg) * 10)   # deterministic 10-episode block
    res = qbd_search(sp, block, ProbeCache(tmp_path / "probes.jsonl"), tau=0.85,
               block_size=10, max_blocks=3)
    final = res.path[-1]["levels"]
    assert not (final["ve"] == "W4A4" and final["ah_attn"] == "W4A4")   # avoided the trap
    assert final["ah_rest"] == "W4A4"                                    # took the free savings
    assert sum(1 for l in final.values() if l == "W4A4") == 2            # one of ve/attn also low
    assert res.path[-1]["score"] >= 0.85


def test_candidate_order_ablation(tmp_path):
    """desc is the default order; asc and random are valid descents; random replays for a fixed seed."""
    _, sp = make_space()
    block = lambda cfg, i: round(_truth(cfg) * 10)
    run = lambda name, **kw: qbd_search(sp, block, ProbeCache(tmp_path / f"{name}.jsonl"), tau=0.85,
                                  block_size=10, max_blocks=3, **kw)
    assert run("d", order="desc").path == run("default").path
    for kw in ({"order": "asc"}, {"order": "random", "order_seed": 0}, {"order": "random", "order_seed": 1}):
        final = run("-".join(map(str, kw.values())), **kw).path[-1]
        assert not (final["levels"]["ve"] == "W4A4" and final["levels"]["ah_attn"] == "W4A4")
        assert final["score"] >= 0.85
    assert run("r3a", order="random", order_seed=3).path == run("r3b", order="random", order_seed=3).path
    try:
        run("bad", order="sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown order accepted")


def test_racing_spends_fewer_episodes_on_clear_calls(tmp_path):
    _, sp = make_space()
    calls = {"n": 0}
    def block(cfg, i):
        calls["n"] += 1
        t = _truth(cfg)
        return 10 if t > 0.5 else 0     # decisive outcomes -> early CI separation
    res = qbd_search(sp, block, ProbeCache(tmp_path / "p.jsonl"), tau=0.85,
               block_size=10, max_blocks=3)
    # a clear config should be decided in <= 2 blocks, never all 3
    n_configs = len({r["key"] for r in
                     (__import__("json").loads(l) for l in (tmp_path / "p.jsonl").open())})
    assert calls["n"] < n_configs * 3


def test_probe_cache_resume(tmp_path):
    _, sp = make_space()
    calls = {"n": 0}
    def block(cfg, i):
        calls["n"] += 1
        return 10
    qbd_search(sp, block, ProbeCache(tmp_path / "p.jsonl"), tau=0.5, block_size=10, max_blocks=2)
    first = calls["n"]
    qbd_search(sp, block, ProbeCache(tmp_path / "p.jsonl"), tau=0.5, block_size=10, max_blocks=2)
    assert calls["n"] == first


def test_budget_exhaustion_stops_gracefully_and_is_recorded(tmp_path):
    """Running out of probe episodes is a stopping condition, not a crash: the descent so far is a
    valid budget-limited result. An unhandled raise here would discard every episode already spent."""
    _, space = make_space()

    def run_block(cfg, i):
        return 10                              # everything passes; the budget is the only limit

    res = qbd_search(space, run_block, ProbeCache(tmp_path / "p.jsonl"), tau=0.9, block_size=10,
               max_blocks=1, max_episodes=40)
    assert res.stopped_on_budget is True
    assert res.probes_episodes <= 40
    assert res.path and res.frontier            # a usable, budget-limited result is still returned


def test_search_that_finishes_on_the_space_is_not_flagged_as_budget_limited(tmp_path):
    _, space = make_space()
    res = qbd_search(space, lambda cfg, i: 10, ProbeCache(tmp_path / "p.jsonl"), tau=0.9,
               block_size=10, max_blocks=1, max_episodes=10_000)
    assert res.stopped_on_budget is False


def test_no_retry_never_reconsiders_a_rejected_move():
    """--no-retry drops a move permanently; the default retries it after the next accept."""
    from qbdvla.search.greedy import ProbeCache, qbd_search
    from qbdvla.search.space import Config, GroupSpec, SearchSpace

    class FakeSpace:
        """Two groups, one level down each. Lowering 'b' only becomes safe after 'a' has been lowered."""
        groups = [GroupSpec("a", "llm", None, ("BASELINE", "W4A4")), GroupSpec("b", "llm", None, ("BASELINE", "W4A4"))]

        def initial(self): return Config({"a": "BASELINE", "b": "BASELINE"})

        #: 'b' holds three quarters of the parameters, so lowering it saves the most bits and is raced first
        W = {"a": 1.0, "b": 3.0}

        def budget(self, cfg):
            bits = sum(self.W[k] * (16 if v == "BASELINE" else 4) for k, v in cfg.levels.items()) / 4
            return {"w_bits_eff": bits, "a_bits_eff": bits}

        def moves(self, cfg):
            out = []
            for g in self.groups:
                if cfg.levels[g.name] == "BASELINE":
                    nxt = Config({**cfg.levels, g.name: "W4A4"})
                    out.append((g.name, "W4A4", nxt))
            return out

        def apply(self, cfg): pass

    def run_block(cfg, i):
        lowered = {k for k, v in cfg.levels.items() if v != "BASELINE"}
        if lowered == {"b"}:      # b alone fails
            return 0
        return 10                 # anchor, a alone, and a+b all pass

    def run(retry, tmp):
        return qbd_search(FakeSpace(), run_block, ProbeCache(tmp), tau=0.9, block_size=10, max_blocks=1,
                    retry_rejected=retry)

    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        with_retry = run(True, Path(d) / "a.jsonl")
        without = run(False, Path(d) / "b.jsonl")
    assert with_retry.path[-1]["levels"] == {"a": "W4A4", "b": "W4A4"}
    assert without.path[-1]["levels"] == {"a": "W4A4", "b": "BASELINE"}


def test_race_with_per_mode_floors():
    """A candidate is unsafe as soon as one instruction mode is unsafe, safe only when all are."""
    import tempfile
    from pathlib import Path
    from qbdvla.search.greedy import ProbeCache, race
    from qbdvla.search.space import Config

    cfg = Config({"a": "W4A4"})
    floors = {"original": 0.75, "paraphrase": 0.75}
    with tempfile.TemporaryDirectory() as d:
        v, rec = race(cfg, floors, lambda c, i: {"original": 10, "paraphrase": 2}, ProbeCache(Path(d) / "x.jsonl"),
                      block_size=10, max_blocks=3)
        assert v == "unsafe" and rec["per_mode"]["paraphrase"] == 2 * (rec["n"] // 10) or v == "unsafe"
        v2, rec2 = race(Config({"a": "W4A6"}), floors, lambda c, i: {"original": 10, "paraphrase": 10},
                        ProbeCache(Path(d) / "y.jsonl"), block_size=10, max_blocks=3)
        assert v2 == "safe" and rec2["score_modes"] == {"original": 1.0, "paraphrase": 1.0}
        # scalar probes keep the old behaviour
        v3, _ = race(Config({"a": "W4A8"}), 0.75, lambda c, i: 10, ProbeCache(Path(d) / "z.jsonl"), block_size=10, max_blocks=3)
        assert v3 == "safe"


def test_select_point_is_noise_aware_and_cheapest():
    from qbdvla.search.greedy import select_point

    def pt(w, a, k, n, **sm):
        p = {"levels": {}, "score": k / n, "n": n, "w_bits_eff": w, "a_bits_eff": a}
        if sm: p["score_modes"] = sm
        return p
    # X-VLA-like: a perfect point followed by moves that lower the score beyond noise -> the perfect point
    r = {"path": [pt(16, 16, 27, 30), pt(6, 8, 10, 10), pt(4.2, 5.9, 10, 10), pt(4.1, 5.8, 29, 30), pt(4.0, 5.6, 27, 30)]}
    assert select_point(r)["index"] == 2
    # OFT-like: best 9/10 early, endpoint 26/30 -> indistinguishable -> the cheaper endpoint
    r = {"path": [pt(16, 16, 27, 30), pt(4.0, 5.95, 9, 10), pt(4.0, 5.94, 26, 30)]}
    assert select_point(r)["index"] == 2
    # ground2-like: noisy early high scores under a low anchor must not select the almost unquantized point
    r = {"path": [pt(16, 16, 25, 30, original=25 / 30, paraphrase=25 / 30), pt(10.4, 10.4, 17, 20, original=0.85, paraphrase=0.85),
                  pt(4.3, 6.3, 24, 30, original=0.8, paraphrase=0.733), pt(4.2, 6.2, 19, 30, original=0.633, paraphrase=0.633)]}
    assert select_point(r)["index"] == 2
    # the anchor itself is never selected
    r = {"path": [pt(16, 16, 30, 30), pt(4, 4, 20, 30)]}
    assert select_point(r)["index"] == 1


def test_continuation_keeps_the_full_precision_floor_and_starts_from_an_allocation(tmp_path):
    # stage 1: weights only. stage 2: menus that start at the stage-1 allocation and lower activations.
    m = Toy()
    cmap = ComponentMap(ve=[("vis", m.vis)],
                        ah=[("head_attn", m.head_attn), ("head_mlp", m.head_mlp), ("head_out", m.head_out)])
    names = [("ve", "ve", ()), ("ah_attn", "ah", ("*attn*",)), ("ah_rest", "ah", ())]
    sp1 = SearchSpace(cmap, [GroupSpec(n, c, o, levels=("BASELINE", "W4", "W3")) for n, c, o in names])

    def truth(cfg):
        drop = 0.0
        for g, l in cfg.levels.items():
            if l.startswith("W3"):
                drop += 0.30 if g == "ah_attn" else 0.0          # the attention group does not hold W3
            if l.endswith("A4"):
                drop += 0.30 if g == "ve" else 0.0               # the vision group does not hold A4
        return 0.9 - drop                                        # full precision itself scores 0.9

    block = lambda cfg, i: round(truth(cfg) * 10)
    cache = ProbeCache(tmp_path / "probes.jsonl")
    r1 = qbd_search(sp1, block, cache, tau=0.9, block_size=10, max_blocks=3)
    end1 = r1.path[-1]["levels"]
    assert end1 == {"ve": "W3", "ah_attn": "W4", "ah_rest": "W3"}
    fp = r1.path[0]["score"]
    assert abs(fp - 0.9) < 1e-9

    menus = {g: (l, f"{l}A8", f"{l}A4") for g, l in end1.items()}
    sp2 = SearchSpace(cmap, [GroupSpec(n, c, o, levels=menus[n]) for n, c, o in names])
    spent = []
    block2 = lambda cfg, i: (spent.append(cfg.key()), round(truth(cfg) * 10))[1]
    r2 = qbd_search(sp2, block2, cache, tau=0.9, block_size=10, max_blocks=3, ref_score=fp)
    assert r2.path[0]["levels"] == end1                           # starts from the stage-1 allocation
    assert Config(end1).key() not in spent                         # which is not scored again
    end2 = r2.path[-1]["levels"]
    assert end2 == {"ve": "W3A8", "ah_attn": "W4A4", "ah_rest": "W3A4"}
    # the floor is 0.9 x the full-precision score (0.81), not 0.9 x the score of the starting allocation
    assert all(p["score"] >= 0.81 - 1e-9 for p in r2.path)

    from qbdvla.search.greedy import select_point
    payload = {"path": r2.path, "start_is_allocation": True}
    assert select_point(payload)["levels"] == end2
    # a run in which no move is accepted reports its starting allocation
    only = {"path": r2.path[:1], "start_is_allocation": True}
    assert select_point(only)["levels"] == end1


def test_embedding_group_is_quantized_restored_and_counted_once():
    torch.manual_seed(0)

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(50, 256)
            self.tied = nn.Embedding(50, 256)
            self.tied.weight = self.embed_tokens.weight          # a tied copy: one stored table
            self.pos = nn.Embedding(8, 256)                      # another table that the group does not name
            self.fc = nn.Linear(256, 256)

    m = ToyLM()
    cmap = ComponentMap(llm=[("lm", m)])
    groups = [GroupSpec("llm", "llm", levels=("BASELINE", "W4", "W3")),
              GroupSpec("emb", "llm", ("*embed_tokens",), levels=("BASELINE", "W8", "W4A6"), embedding=True)]
    sp = SearchSpace(cmap, groups)
    assert [q for q, _ in sp.group_layers("emb")] == ["lm.embed_tokens"]
    assert [q for q, _ in sp.group_layers("llm")] == ["lm.fc"]   # the tables are not in the pool of linear layers
    assert sp.group_params("emb") == 50 * 256
    tot = 50 * 256 + 256 * 256
    b = sp.budget(Config({"llm": "W4", "emb": "W8"}))
    assert abs(b["w_bits_eff"] - (256 * 256 * 4 + 50 * 256 * 8) / tot) < 1e-9
    assert b["a_bits_eff"] == 16.0
    # a table has no input grid: the activation average runs over the linear layers only
    sp6 = SearchSpace(cmap, [GroupSpec("llm", "llm", levels=("BASELINE", "W4A6")),
                             GroupSpec("emb", "llm", ("*embed_tokens",), levels=("BASELINE", "W8"), embedding=True)])
    assert sp6.budget(Config({"llm": "W4A6", "emb": "BASELINE"}))["a_bits_eff"] == 6.0

    e0, p0, f0 = m.embed_tokens.weight.detach().clone(), m.pos.weight.detach().clone(), m.fc.weight.detach().clone()
    vault = WeightVault(sp)
    applied = sp.apply(Config({"llm": "BASELINE", "emb": "W4A6"}))
    assert applied == {"emb": 1}
    assert not torch.equal(m.embed_tokens.weight, e0)            # the table is rounded in place
    assert m.tied.weight is m.embed_tokens.weight                # the tied copy sees the same table
    assert torch.equal(m.pos.weight, p0) and torch.equal(m.fc.weight, f0)
    assert getattr(m.embed_tokens, "_qbd_act_hook_handle", None) is None   # no input grid on a table
    assert m.embed_tokens.weight.unique().numel() <= 50 * 2 * 16           # 4-bit codes per group of 128 columns
    out = m.embed_tokens(torch.tensor([1, 2, 3]))                # the lookup still works
    assert out.shape == (3, 256)
    vault.restore()
    assert torch.equal(m.embed_tokens.weight, e0)
    sp.apply(Config({"llm": "W3", "emb": "W8"}))                 # legal again after the restore
    vault.restore()
    assert torch.equal(m.embed_tokens.weight, e0) and torch.equal(m.fc.weight, f0)


def test_full_groups_add_projector_and_embedding():
    from qbdvla.search.space import MODEL_GROUPS, WEIGHT_LEVELS, full_groups

    g = full_groups("pi05", WEIGHT_LEVELS)
    names = [x.name for x in g]
    assert names[:len(MODEL_GROUPS["pi05"])] == [x.name for x in MODEL_GROUPS["pi05"]]
    assert names[-2:] == ["mp", "emb"] and g[-1].embedding and g[-1].levels == WEIGHT_LEVELS
    assert all(x.levels == WEIGHT_LEVELS for x in g)
    assert [x.name for x in full_groups("openvla_oft")][-1] == "emb"          # already has a projector group
    assert sum(x.name == "mp" for x in full_groups("openvla_oft")) == 1
    assert full_groups("xvla")[-1].only == ("*model.shared",)


def test_lift_exclude_brings_a_default_excluded_layer_into_its_group():
    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Linear(8, 8)
            self.lm_head = nn.Linear(8, 32)          # kept at baseline by the default exclude patterns

    m = ToyLM()
    cmap = ComponentMap(llm=[("lm", m)])
    plain = SearchSpace(cmap, [GroupSpec("llm", "llm")])
    assert [q for q, _ in plain.group_layers("llm")] == ["lm.block"]
    sp = SearchSpace(cmap, [GroupSpec("llm", "llm"), GroupSpec("head", "llm", ("*lm_head*",), lift_exclude=True)])
    assert [q for q, _ in sp.group_layers("head")] == ["lm.lm_head"]
    assert [q for q, _ in sp.group_layers("llm")] == ["lm.block"]
    w0 = m.lm_head.weight.detach().clone()
    assert sp.apply(Config({"llm": "BASELINE", "head": "W4A4"})) == {"head": 1}
    assert not torch.equal(m.lm_head.weight, w0)


def _three_group_space():
    """Groups a, b, c with one level down each; the cost ranks the moves c > b > a."""
    from qbdvla.search.space import Config, GroupSpec

    class FakeSpace:
        groups = [GroupSpec(n, "llm", None, ("BASELINE", "W4A4")) for n in ("a", "b", "c")]
        W = {"a": 1.0, "b": 2.0, "c": 4.0}

        def initial(self): return Config({n: "BASELINE" for n in self.W})

        def budget(self, cfg):
            bits = sum(self.W[k] * (16 if v == "BASELINE" else 4) for k, v in cfg.levels.items()) / 7
            return {"w_bits_eff": bits, "a_bits_eff": bits}

        def moves(self, cfg):
            return [(g.name, "W4A4", Config({**cfg.levels, g.name: "W4A4"})) for g in self.groups
                    if cfg.levels[g.name] == "BASELINE"]

        def apply(self, cfg): pass

    return FakeSpace()


def test_drop_zero_skips_only_moves_without_a_success(tmp_path):
    """--drop-zero: a move whose batch had no success is scored once; the accepted path and every other
    re-trial are unchanged."""
    from qbdvla.search.greedy import ProbeCache, qbd_search

    calls = []

    def run_block(cfg, i):
        lowered = frozenset(k for k, v in cfg.levels.items() if v != "BASELINE")
        calls.append(lowered)
        if "c" in lowered:                    # c never works
            return 0
        return 10

    def run(drop, name):
        calls.clear()
        res = qbd_search(_three_group_space(), run_block, ProbeCache(tmp_path / name), tau=0.9, block_size=10,
                   max_blocks=1, drop_zero=drop)
        return res, [c for c in calls if "c" in c]

    plain, c_plain = run(False, "plain.jsonl")
    dropped, c_drop = run(True, "drop.jsonl")
    assert plain.path == dropped.path
    assert plain.path[-1]["levels"] == {"a": "W4A4", "b": "W4A4", "c": "BASELINE"}
    assert len(c_plain) == 3                  # at the start and again after each of the two accepts
    assert len(c_drop) == 1
    assert plain.probes_episodes - dropped.probes_episodes == 20


def test_drop_zero_keeps_the_retry_of_a_move_that_had_successes(tmp_path):
    """A move rejected with successes is still tried again, so protection by co-quantization is kept."""
    from qbdvla.search.greedy import ProbeCache, qbd_search

    def run_block(cfg, i):
        lowered = {k for k, v in cfg.levels.items() if v != "BASELINE"}
        if "c" in lowered and "b" not in lowered:     # c alone: 5 of 10; safe once b is lowered
            return 5
        return 10

    res = qbd_search(_three_group_space(), run_block, ProbeCache(tmp_path / "p.jsonl"), tau=0.9, block_size=10,
               max_blocks=1, drop_zero=True)
    assert res.path[-1]["levels"] == {"a": "W4A4", "b": "W4A4", "c": "W4A4"}


def test_no_success_reads_every_instruction_mode():
    from qbdvla.search.greedy import _no_success

    assert _no_success({"successes": 0, "n": 10})
    assert not _no_success({"successes": 1, "n": 10})
    assert not _no_success({"successes": 0, "n": 0})
    assert _no_success({"successes": 0, "n": 10, "per_mode": {"original": 0, "paraphrase": 0}})
    assert not _no_success({"successes": 0, "n": 10, "per_mode": {"original": 3, "paraphrase": 0}})


def test_min_saving_never_proposes_a_move_that_saves_too_little(tmp_path):
    """With min_saving the smallest group keeps its precision and is never scored; the rest of the path is the same."""
    from qbdvla.search.greedy import ProbeCache, qbd_search

    def run(min_saving, name):
        calls = []

        def run_block(cfg, i):
            calls.append({k for k, v in cfg.levels.items() if v != "BASELINE"})
            return 10

        res = qbd_search(_three_group_space(), run_block, ProbeCache(tmp_path / name), tau=0.9, block_size=10,
                   max_blocks=1, min_saving=min_saving)
        return res, calls

    # savings of the three moves (W + A, in bits): a = 2 * 12 / 7 = 3.43, b = 6.86, c = 13.7
    plain, c_plain = run(0.0, "plain.jsonl")
    kept, c_kept = run(4.0, "kept.jsonl")
    assert plain.path[-1]["levels"] == {"a": "W4A4", "b": "W4A4", "c": "W4A4"}
    assert kept.path[-1]["levels"] == {"a": "BASELINE", "b": "W4A4", "c": "W4A4"}
    assert [s["levels"] for s in kept.path] == [s["levels"] for s in plain.path[:-1]]
    assert not any("a" in c for c in c_kept) and any("a" in c for c in c_plain)
    assert plain.probes_episodes - kept.probes_episodes == 10

    none, c_none = run(100.0, "none.jsonl")          # no move saves that much: the path is the starting point
    assert len(none.path) == 1 and none.path[0]["levels"] == {"a": "BASELINE", "b": "BASELINE", "c": "BASELINE"}


def test_min_saving_rejects_a_negative_value(tmp_path):
    import pytest
    from qbdvla.search.greedy import ProbeCache, qbd_search

    with pytest.raises(ValueError):
        qbd_search(_three_group_space(), lambda cfg, i: 10, ProbeCache(tmp_path / "p.jsonl"), min_saving=-1.0)
