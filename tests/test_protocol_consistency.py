"""Guards on protocol constants that are easy to drift from the upstream code."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_libero_official_horizons():
    from qbdvla.benchmarks.libero import MAX_STEPS, NUM_STEPS_WAIT

    assert MAX_STEPS == {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
                         "libero_10": 520, "libero_90": 400}
    assert NUM_STEPS_WAIT == 10


def test_adapter_declared_protocols_match_their_upstream_clients():
    from qbdvla.models.openvla_oft import OpenVLAOFTAdapter
    from qbdvla.models.pi0_lerobot import Pi05Adapter
    from qbdvla.models.xvla import XVLAAdapter

    # OpenVLA-OFT: run_libero_eval.py TASK_MAX_STEPS
    assert OpenVLAOFTAdapter.libero_max_steps["libero_spatial"] == 220
    assert OpenVLAOFTAdapter.libero_camera_size == 256 and OpenVLAOFTAdapter.libero_action_mode == "delta"
    # LeRobot envs/libero.py TASK_SUITE_MAX_STEPS (spatial differs from OpenVLA's!)
    assert Pi05Adapter.libero_max_steps["libero_spatial"] == 280
    assert Pi05Adapter.libero_camera_size == 360
    # X-VLA libero_client.py LIBERO_DATASETS_HORIZON + absolute pose control
    assert XVLAAdapter.libero_max_steps["libero_spatial"] == 800
    assert XVLAAdapter.libero_max_steps["libero_10"] == 900
    assert XVLAAdapter.libero_action_mode == "absolute"
    assert XVLAAdapter.calvin_ep_len == 720          # X-VLA's client; CALVIN's own protocol is 360
    assert XVLAAdapter.vlabench_max_substeps == 10   # VLABench's own script uses 1


@pytest.mark.parametrize("name", [p.stem for p in (ROOT / "configs" / "models").glob("*.yaml")])
def test_model_configs_are_wellformed(name):
    from qbdvla.registry import MODELS

    cfg = yaml.safe_load((ROOT / "configs" / "models" / f"{name}.yaml").read_text())
    assert name in MODELS, f"{name}.yaml has no registry entry"
    for bench, entry in (cfg.get("checkpoints") or {}).items():
        assert isinstance(entry, (str, dict)) and entry, f"{name}: bad checkpoint entry for {bench}"
