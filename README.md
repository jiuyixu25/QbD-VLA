<div align="center">

# Quantize by Doing

### Task-Guided Mixed-Precision Quantization of Vision-Language-Action Models

**Jiuyi Xu**<sup>1</sup>, **Xiao Hu**<sup>2</sup>, **Meida Chen**<sup>3</sup>, **Song Wang**<sup>4</sup>, **Yang Ye**<sup>2</sup>, **Yangming Shi**<sup>1</sup>

<sup>1</sup>Colorado School of Mines &nbsp;&nbsp; <sup>2</sup>Northeastern University &nbsp;&nbsp; <sup>3</sup>USC Institute for Creative Technologies &nbsp;&nbsp; <sup>4</sup>University of Central Florida

<a href="https://arxiv.org/abs/2610.38661"><img src="https://img.shields.io/badge/arXiv-2610.38661-b31b1b.svg" alt="arXiv:2610.38661"></a>
<img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT">
<img src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg" alt="Python 3.10+">

</div>

<p align="center">
  <img src="docs/figures/overview.png" width="100%" alt="Overview of QbD-VLA">
</p>

<p align="center"><em><b>QbD-VLA.</b> A VLA policy (X-VLA) has one weight / activation bit width per group, and the
allocation shown is the one selected on LIBERO-Spatial (effective W3.00 / A5.84). A group is lowered by one level, first
in its weights and then in its activations, the policy is rolled out, and the move is kept only if its success rate
stays above the floor. On the FR3 arm the same loop runs with physical trials.</em></p>

QbD-VLA selects the weight and activation bit widths of the layer groups of a vision-language-action (VLA) policy from
**closed-loop task success** instead of a sensitivity score computed on calibration data. Starting from full precision,
it lowers one group by one level at a time, first for the weights (FP → W8 → W4 → W3) and then for the activations
(FP → A8 → A6 → A4). Each candidate is evaluated in simulation with the other groups at their current bit widths, for
one to three batches of one episode per task. The move is kept only if the success rate does not fall below 90% of that
of the full-precision policy. A rejected move becomes eligible again after every accepted one, since a change in another
group can make it acceptable. The default quantizer is round-to-nearest without calibration, and no policy is trained.

This repository contains the bit allocation, the quantizers it allocates over, adapters that run the four policies of
the paper (π0.5, OpenVLA-OFT, X-VLA and π0) through their official inference code, a LIBERO runner that follows the
official protocol, and the script that evaluates a selected configuration.

## Example rollouts

<p align="center">
  <img src="docs/figures/libero_rollouts.gif" width="100%" alt="pi0.5 in LIBERO at full precision and with uniform W4A4">
</p>

<p align="center"><em><b>Simulation.</b> π0.5 on one task of each LIBERO suite, at full precision and with uniform W4A4,
each pair from the same initial state. Uniform W4A4 yields 0% on every suite for this policy.</em></p>

<p align="center">
  <img src="docs/figures/fr3_trials.gif" width="100%" alt="FR3 trials of X-VLA and pi0.5 at full precision and with the QbD-VLA (W) allocation">
</p>

<p align="center"><em><b>Real robot.</b> X-VLA and π0.5 on an FR3 arm, on one test layout of the cube-picking task, at
full precision and with the QbD-VLA (W) allocation selected on the robot.</em></p>

On the robot, the allocation is selected with six development layouts as its only batch, and every configuration is
then run once on each of 24 test layouts. For X-VLA, QbD-VLA (W) succeeds on 21 test layouts against 19 at full
precision. For π0.5, the selected allocation passed the development layouts but succeeds on only 11 test layouts against
20 at full precision. In these failures the gripper closes too high, and the paper retains the result as a failure case.

<p align="center">
  <img src="docs/figures/robot_examples.jpg" width="100%" alt="Key frames of FR3 trials at full precision, with uniform W4 and with the QbD-VLA (W) allocation">
</p>

<p align="center"><em>The same test layout with uniform W4 added. Each trial is shown at the approach, at the first
command to close the gripper, and at its last frame.</em></p>

## Layout

```
qbdvla/
  search/greedy.py         one stage of the allocation (Section 3.3), the acceptance rule (Section 3.2) and the
                           selection of the final configuration (Section 3.4)
  search/space.py          layer groups of each policy, levels, and the cost of a configuration (Section 3.1)
  search/probe.py          the short evaluation batches: one episode per task with a shortened horizon
  search/remote_probe.py   the same batches with the simulator in separate processes
  quant/                   round-to-nearest quantization of weights and layer inputs (fake_quant.py, apply.py,
                           presets.py), the calibrated quantizer (act_calib.py) and the rotation quantizer (rotation.py)
  components.py            vision encoder, projector, language backbone and action head of a policy
  models/                  adapters: pi0 and pi0.5 (LeRobot), OpenVLA-OFT, X-VLA
  benchmarks/              the LIBERO runner (official task lists, initial states, horizons, success flag) with its
                           visual perturbations and instruction variants
  results.py               the record format of an evaluation (one header, then one line per episode)
  remote.py                policy server and client
  cli.py                   the `qbdvla` command
scripts/
  verify_config.py         evaluates one configuration under the official protocol
  stage_menus.py           level menus of the stages that follow the weight stage
  seed_start.py            copies the record of the starting allocation into a run with more groups
  env/                     environment setup per policy family, pinned to the upstream commits that were used
configs/models/*.yaml      released checkpoints and released precision of each policy
tests/                     unit tests of the quantizers, the groups, the records and the allocation (CPU only)
```

In the code, a short evaluation batch is a `probe` block, the full-precision reference is the `anchor`, and the level
`BASELINE` is the released precision.

QbD-VLA builds on [VLAQuantBench](https://github.com/jiuyixu25/VLAQuantBench)
([arXiv:2609.25376](https://arxiv.org/abs/2609.25376)): the round-to-nearest quantizer, the component decomposition, the
policy adapters and the benchmark runners follow its closed-loop protocol, and the layer groups are its group
definitions.

## Install

```
git clone https://github.com/jiuyixu25/QbD-VLA && cd QbD-VLA
pip install -e ".[dev]"                    # the package (torch, numpy, pyyaml, tqdm) and pytest, Python 3.10 or later
python -m pytest -q tests                  # unit tests, CPU only

bash scripts/env/setup_lerobot.sh          # pi0 and pi0.5 (LeRobot 0.5.2) with LIBERO
bash scripts/env/setup_openvla_oft.sh      # OpenVLA-OFT with LIBERO
bash scripts/env/setup_xvla.sh             # X-VLA
```

The policy stacks are mutually incompatible, so each script creates its own conda environment and installs this
package into it. Checkpoints are the released ones listed in `configs/models/*.yaml` and are downloaded on first use.
LIBERO needs a rendering backend, for example `MUJOCO_GL=egl` on a headless machine. The LIBERO simulator of X-VLA
runs in client processes (see `--remote-sim` below), so the environment of the client interpreter needs LIBERO and
this package.

## Settings of the paper

| Setting | Value | Where |
|---|---|---|
| Batch | one episode per task, initial state 20 + i in batch i | `--probe-from 20` |
| Batches per candidate | at most 3 | `--probe-blocks 3` |
| Horizon during allocation | 150 steps on LIBERO-Spatial | `--probe-horizon 150` |
| Floor | 0.90 times the full-precision score on the same batches | `--tau 0.90` |
| Acceptance and rejection | lower Wilson bound with z = 1.28, upper Wilson bound with z = 1.96 | `race` in `search/greedy.py` |
| Final selection | upper Wilson bound with z = 1.28 | `select_point` in `search/greedy.py` |
| Minimum full-precision score | 0.5 | `min_anchor` of `qbd_search` |
| Minimum saving of a move | 0.001 bits | `--min-saving 0.001` |
| Weight levels | FP, W8, W4, W3 | `--levels BASELINE W8 W4 W3` |
| Activation levels | FP, A8, A6, A4 | `scripts/stage_menus.py <run> act` |
| Evaluation | initial states 0 to 19 of every task, official horizon | `--episodes 20` |

## Run the allocation

The three runs below share one set of batches and one floor. Every run writes `result.json` and `probes.jsonl` into its
`--out` folder, and a stopped run continues from `probes.jsonl` when the same command is started again.

```
# 1. weight stage, from full precision
qbdvla search --model pi05 --benchmark libero --suite libero_spatial \
    --tau 0.90 --probe-from 20 --probe-blocks 3 --probe-horizon 150 --min-saving 0.001 \
    --levels BASELINE W8 W4 W3 --out search/pi05-w

# 2. activation stage under the selected weight allocation: QbD-VLA (W+A)
mkdir -p search/pi05-wa && cp search/pi05-w/probes.jsonl search/pi05-wa/
qbdvla search --model pi05 --benchmark libero --suite libero_spatial \
    --tau 0.90 --probe-from 20 --probe-blocks 3 --probe-horizon 150 --min-saving 0.001 \
    --ref-from search/pi05-w --group-levels "$(python scripts/stage_menus.py search/pi05-w act)" \
    --out search/pi05-wa

# 3. the token embedding table and the single-layer projector added to the weight allocation: QbD-VLA (W)
python scripts/seed_start.py search/pi05-w search/pi05-wf pi05
qbdvla search --model pi05 --benchmark libero --suite libero_spatial \
    --tau 0.90 --probe-from 20 --probe-blocks 3 --probe-horizon 150 --min-saving 0.001 \
    --ref-from search/pi05-w --groups full \
    --group-levels "$(python scripts/stage_menus.py search/pi05-w rest pi05)" --out search/pi05-wf
```

`--model` is one of `pi05`, `pi0`, `openvla_oft` and `xvla`. `--ref-from` keeps the floor of the weight stage, and the
copied records keep the starting allocation from being scored a second time. With `--remote-sim` the policy is served
from the search process and the simulator of every task runs in a short client process, started with the interpreter
given by `--client-python` (default: the current one). X-VLA needs this flag because its simulator stack cannot build
a second task environment in one process, and the flag can be used with the other policies as well.

`result.json` holds the settings, the groups with their parameter counts and levels, every accepted configuration with
its batch score (`path`), and the selected configuration (`selected.levels`). `probes.jsonl` holds every batch result.

The two other quantizers of the paper change the activation stage only. The calibrated quantizer adds
`--act-calib ve llm ah --act-calib-from 20` to run 2 (`ve mp llm ah` for OpenVLA-OFT), and the rotation quantizer adds
`--rotate`. The calibrated quantizer takes its statistics from two full-precision episodes and caches them under
`~/.cache/qbdvla/actcalib/`. The menus printed by `stage_menus.py` are plain JSON, so a level can be appended by hand.
The rotation quantizer of the paper has A3 after A4 in every menu.

## Evaluate a configuration

```
# the selected configuration of a run, here on LIBERO-Spatial. --groups full is needed for the configuration of run 3.
python scripts/verify_config.py --model pi05 --suite libero_spatial --episodes 20 \
    --config "$(python -c "import json; print(json.dumps(json.load(open('search/pi05-wa/result.json'))['selected']['levels']))")" \
    --out results/libero/libero_spatial/pi05/qbd-wa.jsonl

# full precision and a uniform setting
qbdvla run --model pi05 --benchmark libero --suite libero_spatial --preset BASELINE --episodes 20
qbdvla run --model pi05 --benchmark libero --suite libero_spatial --preset W4A6 --scope e2e --episodes 20
```

`--suite libero_object`, `libero_goal` and `libero_10` evaluate the same configuration on the other suites. The flags of
the calibrated and the rotation quantizer are the same as above. For X-VLA, run one task per process (`--tasks 0` to
`--tasks 9`) with the same `--out` file, which is extended by every process.

Every evaluation writes one JSONL file: a header with the model, the checkpoint, the configuration and its nominal
bits, then one record per episode with the task, the initial state, the outcome, the number of steps and the latency.
Each command prints the number of episodes and the success rate when it finishes.
`qbdvla summarize results/` tabulates the files of the uniform settings by preset. Files written by `verify_config.py`
all carry the preset label `SEARCHED`, so keep the files of different selected configurations of one policy and suite
in separate folders before summarizing them.

## Scope

This repository holds the method. The comparison allocators, the CALVIN and SIMPLER runners, the measurement of
packed memory and latency, the robot client and the evaluation records are not part of it.

The code, the evaluation records and the table scripts of the first arXiv version (October 2026) stay in the history
of this repository at commit [`4df8de3`](https://github.com/jiuyixu25/QbD-VLA/tree/4df8de383b9214ae8e789273ee5f2c94576fe455).

## Citation

```bibtex
@article{xu2026qbdvla,
  title   = {Quantize by Doing: Task-Guided Mixed-Precision Quantization of Vision-Language-Action Models},
  author  = {Xu, Jiuyi and Hu, Xiao and Chen, Meida and Wang, Song and Ye, Yang and Shi, Yangming},
  journal = {arXiv preprint arXiv:2610.38661},
  year    = {2026}
}
```

See also [`CITATION.cff`](CITATION.cff). Released under the [MIT License](LICENSE).
