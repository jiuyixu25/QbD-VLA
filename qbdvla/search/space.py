"""Configuration space of the bit allocation (Section 3.1 of the paper).

A model is partitioned into layer **groups**: the vision encoder, the language
backbone, a multi-layer projector where one exists, and the action head split
by layer role. A **configuration** assigns each
group one **level** from a small menu (preset-style strings, highest precision
first). Applying a configuration quantizes each non-baseline group with its
level's spec, restricted to the group's layers; groups are disjoint by
construction (validated at build time), so the whole assignment is one pass of
independent `quantize_modules` calls over disjoint layer sets.

The budget of a configuration is its parameter-weighted average weight bits
and activation bits over all *quantizable* parameters (unquantized groups
count at 16). Activation traffic is proportional to layer input width × calls;
parameter count is the standard proxy and what we report.
"""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from typing import Sequence

from torch import nn

from ..components import ComponentMap
from ..quant.apply import DEFAULT_EXCLUDE_PATTERNS, iter_quantizable, quantize_modules
from ..quant.presets import parse_spec

log = logging.getLogger(__name__)

__all__ = ["coarse_groups", "full_groups", "with_menus", "GroupSpec", "SearchSpace", "Config", "MODEL_GROUPS",
           "DEFAULT_LEVELS", "WEIGHT_LEVELS"]

#: Highest precision first. "BASELINE" = leave the group unquantized.
DEFAULT_LEVELS: tuple[str, ...] = ("BASELINE", "W8A8", "W4A8", "W4A6", "W4A4")


#: Weight ladder with activations at the released precision (the cost is then the stored weight width).
WEIGHT_LEVELS: tuple[str, ...] = ("BASELINE", "W8", "W4", "W3", "W2")


@dataclass(frozen=True)
class GroupSpec:
    name: str
    component: str                      # ComponentMap component the group lives in
    only: tuple[str, ...] = ()          # patterns within the component; () = the rest
    levels: tuple[str, ...] = DEFAULT_LEVELS
    embedding: bool = False             # the group holds embedding tables (``only`` names them), not linear layers
    lift_exclude: bool = False          # ``only`` names layers that the default exclude patterns keep at baseline


@dataclass
class Config:
    """Assignment: group name -> level string (index into the group's menu)."""

    levels: dict[str, str]

    def key(self) -> str:
        return "|".join(f"{g}={l}" for g, l in sorted(self.levels.items()))

    def pretty(self) -> str:
        return ", ".join(f"{g}:{l}" for g, l in sorted(self.levels.items()))


class SearchSpace:
    def __init__(self, cmap: ComponentMap, groups: Sequence[GroupSpec]):
        self.cmap = cmap
        self.groups = list(groups)
        self._layers: dict[str, list] = {}   # group -> [(qual, module)]
        self._params: dict[str, int] = {}
        #: optional per-layer activation calibration (SmoothQuant-style smoothing/clip vectors built once from
        #: the un-quantized policy); when set, every level of the lattice is a *calibrated* RTN level
        self.act_calib: dict | None = None
        #: optional :class:`~qbdvla.quant.rotation.RotationBank`; when set, every linear layer of a
        #: quantized group is rounded in its rotated basis (weights and inputs), at every level
        self.rotation = None
        self._build()

    # ------------------------------------------------------------------ #
    def _component_layers(self, component: str):
        exclude = list(DEFAULT_EXCLUDE_PATTERNS) + list(self.cmap.exclude.get(component, []))
        allow = list(self.cmap.allow.get(component, []))
        for g in self.groups:
            if g.component == component and g.lift_exclude:
                allow += list(g.only)
        return list(iter_quantizable(self.cmap.roots(component),
                                     exclude_patterns=exclude, allow_patterns=allow))

    def _build(self) -> None:
        claimed: dict[int, str] = {}
        by_comp: dict[str, list] = {}
        for g in self.groups:
            by_comp.setdefault(g.component, None)
        for comp in by_comp:
            by_comp[comp] = self._component_layers(comp)
        # embedding groups: the tables their patterns name, outside the pools of linear layers
        for g in self.groups:
            if not g.embedding:
                continue
            if not g.only:
                raise ValueError(f"group {g.name!r}: an embedding group must name its tables")
            mine = list(iter_quantizable(self.cmap.roots(g.component), include_embedding=True,
                                         exclude_patterns=(), only_patterns=g.only))
            mine = [(q, m) for q, m in mine if isinstance(m, nn.Embedding)]
            if not mine:
                raise ValueError(f"group {g.name!r}: no embedding table matched {g.only} in {g.component!r}")
            self._layers[g.name] = mine
            self._params[g.name] = sum(m.weight.numel() for _, m in mine)
        # patterned groups claim first; pattern-less groups take the remainder
        for g in sorted((g for g in self.groups if not g.embedding), key=lambda g: (not g.only,)):
            pool = by_comp[g.component]
            mine = []
            for qual, mod in pool:
                if id(mod) in claimed:
                    continue
                if g.only and not any(fnmatch.fnmatchcase(qual, p) for p in g.only):
                    continue
                mine.append((qual, mod))
                claimed[id(mod)] = g.name
            if not mine:
                raise ValueError(f"group {g.name!r}: no layers matched {g.only} in {g.component!r}")
            self._layers[g.name] = mine
            self._params[g.name] = sum(m.weight.numel() for _, m in mine)
        n_total = sum(len(v) for v in by_comp.values())
        n_claimed = len(claimed)
        if n_claimed != n_total:
            missing = [q for comp in by_comp for q, m in by_comp[comp] if id(m) not in claimed]
            raise ValueError(f"{n_total - n_claimed} layers unclaimed by any group, e.g. {missing[:4]}")
        log.info("search space: %d groups / %d layers / %.1fM params: %s",
                 len(self._layers), n_claimed, sum(self._params.values()) / 1e6,
                 {g: len(v) for g, v in self._layers.items()})

    # ------------------------------------------------------------------ #
    def initial(self) -> Config:
        return Config({g.name: g.levels[0] for g in self.groups})

    def moves(self, cfg: Config):
        """All single-group one-level-down candidates."""
        out = []
        for g in self.groups:
            i = g.levels.index(cfg.levels[g.name])
            if i + 1 < len(g.levels):
                nxt = dict(cfg.levels)
                nxt[g.name] = g.levels[i + 1]
                out.append((g.name, g.levels[i + 1], Config(nxt)))
        return out

    def group_layers(self, name: str):
        return self._layers[name]

    def group_params(self, name: str) -> int:
        return self._params[name]

    # ------------------------------------------------------------------ #
    def budget(self, cfg: Config) -> dict[str, float]:
        tot = sum(self._params.values())
        # an embedding table is read by index, so it has no input grid: the activation average runs over the
        # groups of linear layers only (identical to the plain average when there is no embedding group)
        tot_a = sum(self._params[g.name] for g in self.groups if not g.embedding)
        wbits = abits = 0.0
        for g in self.groups:
            spec = parse_spec(cfg.levels[g.name])
            w = 16 if spec.weight is None else spec.weight.bits
            a = 16 if spec.act is None else spec.act.bits
            wbits += self._params[g.name] * w
            if not g.embedding:
                abits += self._params[g.name] * a
        return {"w_bits_eff": wbits / tot, "a_bits_eff": abits / tot_a}

    def apply(self, cfg: Config) -> dict[str, int]:
        """Quantize the model in place per ``cfg``. Caller restores weights between configs."""
        applied = {}
        for g in self.groups:
            level = cfg.levels[g.name]
            spec = parse_spec(level)
            if spec.is_baseline:
                continue
            names = [q for q, _ in self._layers[g.name]]
            # ``include_embedding`` is passed for embedding groups only
            extra = {"include_embedding": True} if g.embedding else {}
            if self.rotation is not None and not g.embedding:
                extra["rotation"] = self.rotation
            # the calibration belongs to the input grid: a weight-only level of a calibrated lattice is plain RTN
            calib = None if (g.embedding or spec.act is None) else self.act_calib
            rep = quantize_modules(self.cmap.roots(g.component), spec,
                                   only_patterns=names, exclude_patterns=(), allow_patterns=(),
                                   act_calib=calib, **extra)
            if rep.n_layers != len(names):
                raise RuntimeError(f"group {g.name}: applied {rep.n_layers} != expected {len(names)}")
            applied[g.name] = rep.n_layers
        return applied


#: Layer groups of each policy (the groups listed in the appendix of the paper).
MODEL_GROUPS: dict[str, list[GroupSpec]] = {
    "pi05": [
        GroupSpec("ve", "ve"),
        GroupSpec("llm", "llm"),
        GroupSpec("ah_attn", "ah", ("*self_attn*",)),
        GroupSpec("ah_adarms_in", "ah", ("*input_layernorm.dense*",)),
        GroupSpec("ah_adarms_post", "ah", ("*post_attention_layernorm.dense*", "*model.norm.dense*")),
        GroupSpec("ah_mlp", "ah", ("*.mlp.*",)),
        GroupSpec("ah_plumbing", "ah"),  # remainder: action/time projections
    ],
    "pi0": [
        GroupSpec("ve", "ve"),
        GroupSpec("llm", "llm"),
        GroupSpec("ah_attn", "ah", ("*self_attn*",)),
        GroupSpec("ah_mlp", "ah", ("*.mlp.*",)),
        GroupSpec("ah_plumbing", "ah"),
    ],
    "openvla_oft": [
        GroupSpec("ve", "ve"),
        GroupSpec("mp", "mp"),
        GroupSpec("llm", "llm"),
        GroupSpec("ah_fc1", "ah", ("*.fc1",)),
        GroupSpec("ah_blocks", "ah", ("*mlp_resnet_blocks*",)),
        GroupSpec("ah_fc2", "ah", ("*.fc2",)),
    ],
    "xvla": [
        GroupSpec("ve", "ve"),
        GroupSpec("llm", "llm"),
        GroupSpec("ah_qkv", "ah", ("*attn.qkv*",)),
        GroupSpec("ah_proj", "ah", ("*attn.proj*",)),
        GroupSpec("ah_fc1", "ah", ("*mlp.fc1*",)),
        GroupSpec("ah_fc2", "ah", ("*mlp.fc2*",)),
        GroupSpec("ah_rest", "ah"),
    ],
}


#: The token embedding table of each policy (tied copies count once), for allocations over all stored tensors.
EMBEDDING_TABLES: dict[str, tuple[str, ...]] = {
    "pi05": ("*embed_tokens",),
    "pi0": ("*embed_tokens",),
    "openvla_oft": ("*embed_tokens",),
    "xvla": ("*model.shared",),
}


def full_groups(model: str, levels: tuple[str, ...] | None = None) -> list[GroupSpec]:
    """The fine groups plus what they leave out of the stored model: the multi-modal projector of the pi policies
    (one linear layer, in no fine group) and the token embedding table."""
    groups = list(MODEL_GROUPS[model])
    if levels is not None:
        groups = [GroupSpec(g.name, g.component, g.only, tuple(levels), g.embedding, g.lift_exclude) for g in groups]
    lv = tuple(levels) if levels is not None else DEFAULT_LEVELS
    if model in ("pi05", "pi0") and not any(g.component == "mp" for g in groups):
        groups.append(GroupSpec("mp", "mp", levels=lv))
    groups.append(GroupSpec("emb", "llm", EMBEDDING_TABLES[model], levels=WEIGHT_LEVELS, embedding=True))
    return groups


def with_menus(groups: Sequence[GroupSpec], menus: dict[str, Sequence[str]]) -> list[GroupSpec]:
    """``groups`` with the menu of every group that ``menus`` names (the others keep theirs). A one-entry menu
    fixes its group, e.g. on the lattice that a descent with a minimum saving can reach."""
    unknown = set(menus) - {g.name for g in groups}
    if unknown:
        raise ValueError(f"unknown groups {sorted(unknown)}; known: {sorted(g.name for g in groups)}")
    empty = sorted(name for name, menu in menus.items() if len(menu) == 0)
    if empty:
        raise ValueError(f"empty menus for {empty}")
    return [GroupSpec(g.name, g.component, g.only, tuple(menus.get(g.name, g.levels)), g.embedding, g.lift_exclude)
            for g in groups]


def coarse_groups(model: str) -> list[GroupSpec]:
    """Component-granularity ablation: one group per pipeline component, same level menu.
    Derived from the fine table so the component set is identical."""
    comps = list(dict.fromkeys(g.component for g in MODEL_GROUPS[model]))
    return [GroupSpec(c, c) for c in comps]
