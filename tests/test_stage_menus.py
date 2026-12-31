"""scripts/stage_menus.py: level menus of the later stages."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stage_menus.py"


@pytest.fixture()
def menus_mod():
    spec = importlib.util.spec_from_file_location("stage_menus", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_activation_ladder_keeps_the_weight_level(menus_mod):
    out = menus_mod.menus({"llm": "W3", "ah": "BASELINE", "ve": "W4A6"}, "act")
    assert out == {"llm": ["W3", "W3A8", "W3A6", "W3A4"], "ah": ["BASELINE", "W16A8", "W16A6", "W16A4"],
                   "ve": ["W4A6", "W4A4"]}


def test_rest_ladder_stops_at_the_lowest_level_of_the_allocation(menus_mod, monkeypatch):
    monkeypatch.delenv("QBD_MIN_WBITS", raising=False)
    levels = {"ve": "W3A6", "llm": "W3A6", "ah_attn": "W3", "ah_adarms_in": "W3", "ah_adarms_post": "W3",
              "ah_mlp": "W3A8", "ah_plumbing": "W8"}
    out = menus_mod.rest_menus(levels, "pi05")
    assert out["ve"] == ["W3A6"] and out["ah_plumbing"] == ["W8"]          # the run's groups keep their level
    monkeypatch.delenv("QBD_EMB_MIN_WBITS", raising=False)
    new = sorted(set(out) - set(levels))
    assert new == ["emb", "mp"]
    assert out["mp"] == ["BASELINE", "W8", "W4", "W3"]
    assert out["emb"] == ["BASELINE", "W8", "W4"]                         # the ladder of the table stops at 4 bits

    out = menus_mod.rest_menus({**levels, "ve": "W2"}, "pi05")            # an allocation that uses W2
    assert out["mp"] == ["BASELINE", "W8", "W4", "W3", "W2"] and out["emb"] == ["BASELINE", "W8", "W4"]

    monkeypatch.setenv("QBD_MIN_WBITS", "4")
    out = menus_mod.rest_menus(levels, "pi05")
    assert all(out[g] == ["BASELINE", "W8", "W4"] for g in new)

    monkeypatch.delenv("QBD_MIN_WBITS")
    monkeypatch.setenv("QBD_EMB_MIN_WBITS", "3")                          # the ladder of the runs made before the floor
    out = menus_mod.rest_menus(levels, "pi05")
    assert all(out[g] == ["BASELINE", "W8", "W4", "W3"] for g in new)


def test_with_menus_names_known_groups_only():
    from qbdvla.search.space import GroupSpec, with_menus

    groups = [GroupSpec("a", "ve"), GroupSpec("b", "ah", ("*x*",), lift_exclude=True)]
    out = with_menus(groups, {"b": ["BASELINE"]})
    assert out[0] == groups[0] and out[1].levels == ("BASELINE",)
    assert out[1].only == ("*x*",) and out[1].lift_exclude and out[1].component == "ah"
    with pytest.raises(ValueError):
        with_menus(groups, {"c": ["BASELINE"]})
    with pytest.raises(ValueError):
        with_menus(groups, {"a": []})
