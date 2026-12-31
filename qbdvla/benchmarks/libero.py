"""LIBERO runner (Liu et al., 2023) following the protocol used by OpenVLA /
OpenVLA-OFT / pi0 / pi0.5 evaluations:

* suites ``libero_spatial`` / ``libero_object`` / ``libero_goal`` / ``libero_10``
  (10 tasks each), 50 episodes per task taken from the official initial-state
  files (``task_suite.get_task_init_states``);
* ``OffScreenRenderEnv`` at 256x256, ``num_steps_wait = 10`` dummy steps after
  reset so that objects settle, then at most 220 / 280 / 300 / 520 policy steps;
* LIBERO renders images upside down; the official evaluation scripts rotate
  both cameras by 180 degrees before feeding the policy. The runner applies
  that rotation (``flip_images=True``) so adapters receive upright images;
* action: 7-D ``[dx, dy, dz, droll, dpitch, dyaw, gripper]`` with gripper
  ``-1 = open`` / ``+1 = close`` (adapters must output this convention);
* success = the environment's ``done`` flag (``env.check_success()``).

State exposed to adapters (``Observation.state``): the common 8-D proprio
vector ``[eef_pos(3), eef_axis_angle(3), gripper_qpos(2)]``; the raw robosuite
observation dict and the live env are available as ``Observation.raw["obs"]``
/ ``Observation.raw["env"]`` (X-VLA reads controller state from the latter).

Model-specific official protocols differ in details (LeRobot renders 360x360
and allows 280 steps on libero_spatial; X-VLA uses absolute pose control and
800/900-step horizons). Adapters may declare ``libero_max_steps``,
``libero_camera_size`` and ``libero_action_mode``; the runner honours them
unless ``--bench-kwargs honor_adapter_protocol=false`` / explicit overrides
are given, and records the values used in every episode record.
"""

from __future__ import annotations

import logging
import math
from typing import Any, ClassVar

import numpy as np

from ..models.base import TaskSpec, VLAAdapter
from ..profiling import LatencyMeter
from .base import BenchmarkRunner, EpisodeOutcome

__all__ = ["LiberoRunner", "MAX_STEPS", "quat2axisangle", "libero_proprio"]

log = logging.getLogger(__name__)

#: LIBERO-CF (counterfactual instructions on LIBERO layouts; github.com/yuffish/LIBERO-CF): the scene of an
#: official task with an *alternative* executable instruction whose goal predicate targets an object that was
#: background in the original task. Task files (BDDL, initial states, candidate conditions) are read from the
#: LIBERO-CF checkout (``QBD_LIBERO_CF_ROOT`` or external/LIBERO-CF/libero/libero); the policy checkpoint and
#: horizon are those of the base suite. Every episode records which candidate condition was satisfied, so a
#: policy that executes the original task instead (``cf_biased``) is distinguished from one that fails.
CF_SUITES: dict[str, str] = {
    "libero_cf_spatial": "libero_spatial",
    "libero_cf_spatial_focused": "libero_spatial",
    "libero_cf_object": "libero_object",
    "libero_cf_long": "libero_10",
    "libero_cf_ood": "libero_spatial",
}


def cf_root():
    import os
    from pathlib import Path
    return Path(os.environ.get("QBD_LIBERO_CF_ROOT") or Path(__file__).resolve().parents[2] / "external/LIBERO-CF/libero/libero")


class _CFTask:
    """One LIBERO-CF task. The instruction given to the policy is the one LIBERO-CF's own evaluation uses:
    derived from the BDDL *file name* (``grab_language_from_filename`` in its benchmark registry), e.g.
    ``pick up the black bowl on the wooden cabinet and place it on the plate``. The BDDL ``(:language ...)``
    field differs from it in several CF-Spatial tasks (two of them name a different target) and is kept only
    as ``bddl_language`` for reference."""

    def __init__(self, suite: str, bddl_file: str):
        self.problem_folder = suite
        self.bddl_file = bddl_file
        self.name = bddl_file[:-len(".bddl")]
        self.init_states_file = self.name + ".pruned_init"
        self.language = self.language_from_filename(bddl_file)
        self.bddl_language = self._bddl_language(cf_root() / "bddl_files" / suite / bddl_file)

    @staticmethod
    def language_from_filename(x: str) -> str:
        """Verbatim port of LIBERO-CF's ``grab_language_from_filename`` (lower-case task names)."""
        if x[0].isupper():  # LIBERO-100 style names
            language = " ".join(x[x.find("SCENE") + (8 if "SCENE10" in x else 7):].split("_"))
        else:
            language = " ".join(x.split("_"))
        language = language.split("-")[-1]
        return language[:language.find(".bddl")]

    @staticmethod
    def _bddl_language(path) -> str:
        import re
        m = re.search(r"\(:language\s+([^)]*)\)", path.read_text())
        return " ".join(m.group(1).split()) if m else ""


class _CFSuite:
    """Minimal stand-in for a LIBERO benchmark object, built from the LIBERO-CF task files."""

    def __init__(self, suite: str):
        self.name = suite
        folder = cf_root() / "bddl_files" / suite
        if not folder.is_dir():
            raise FileNotFoundError(f"LIBERO-CF suite folder {folder} missing; clone github.com/yuffish/LIBERO-CF into external/")
        files = sorted(p.name for p in folder.glob("*.bddl") if (cf_root() / "init_files" / suite / (p.stem + ".pruned_init")).exists())
        self.tasks = [_CFTask(suite, f) for f in files]
        self.n_tasks = len(self.tasks)

    def get_task(self, i):
        return self.tasks[i]


MAX_STEPS: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
NUM_STEPS_WAIT = 10
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
IMAGE_SIZE = 256


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite convention ``(x, y, z, w)`` -> axis-angle (3,)."""
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def libero_proprio(obs: dict[str, Any]) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            quat2axisangle(obs["robot0_eef_quat"]).astype(np.float32),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
        ]
    )


class LiberoRunner(BenchmarkRunner):
    name: ClassVar[str] = "libero"
    primary_metric: ClassVar[str] = "success_rate"

    def __init__(
        self,
        suite: str,
        *,
        flip_images: bool = True,
        camera_size: int | None = None,
        action_mode: str | None = None,
        honor_adapter_protocol: bool = True,
        instruction_mode: str = "original",
        instruction_variant: int = 0,
        perturb: str | None = None,
        perturb_level: float = 1.0,
        perturb_seed: int = 0,
        **kwargs: Any,
    ):
        if suite not in self.suites():
            raise ValueError(f"unknown LIBERO suite {suite!r}; expected one of {self.suites()}")
        super().__init__(suite, **kwargs)
        self.flip_images = flip_images
        self.camera_size = camera_size  # None -> adapter preference or IMAGE_SIZE
        self.action_mode = action_mode  # None -> adapter preference or "delta"
        #: if True, an adapter may declare its model's official LIBERO protocol
        #: (``libero_max_steps``, ``libero_camera_size``, ``libero_action_mode``); the
        #: values actually used are recorded in every episode record.
        self.honor_adapter_protocol = honor_adapter_protocol
        #: instruction-grounding: condition the policy on a perturbed instruction
        #: while the goal predicate, scene and initial states stay official.
        from .instructions import MODES
        if instruction_mode not in MODES:
            raise ValueError(f"instruction_mode {instruction_mode!r} not in {MODES}")
        self.instruction_mode = instruction_mode
        self.instruction_variant = int(instruction_variant)
        #: evaluation under visual shift: ``light`` | ``texture`` | ``camera`` | ``noise`` (see ``perturb.py``).
        #: The perturbation of an episode is drawn from (perturb_seed, task, initial state) alone, so every
        #: policy and configuration sees the same perturbed scene; tasks, initial states and success stay official.
        from .perturb import KINDS as _PERTURB_KINDS
        if perturb is not None and perturb not in _PERTURB_KINDS:
            raise ValueError(f"perturb {perturb!r} not in {_PERTURB_KINDS}")
        self.perturb = perturb
        self.perturb_level = float(perturb_level)
        self.perturb_seed = int(perturb_seed)
        self._noise: tuple[float, Any] | None = None   # (sigma, rng) of the current episode
        self._adapter_max_steps: dict[str, int] = {}
        self._benchmark = None
        self._env_cache: dict[int, Any] = {}
        self._init_states_cache: dict[int, Any] = {}

    # ------------------------------------------------------------------ #
    def configure_for(self, adapter: VLAAdapter) -> None:
        """Adopt the adapter's official LIBERO conventions unless overridden explicitly."""
        if not self.honor_adapter_protocol:
            return
        if self.camera_size is None:
            self.camera_size = getattr(adapter, "libero_camera_size", None) or IMAGE_SIZE
        if self.action_mode is None:
            self.action_mode = getattr(adapter, "libero_action_mode", None) or "delta"
        if self.max_steps_override is None:
            self._adapter_max_steps = dict(getattr(adapter, "libero_max_steps", {}) or {})

    def _effective(self) -> None:
        if self.camera_size is None:
            self.camera_size = IMAGE_SIZE
        if self.action_mode is None:
            self.action_mode = "delta"

    @classmethod
    def suites(cls) -> tuple[str, ...]:
        return ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90") + tuple(CF_SUITES)

    @property
    def is_cf(self) -> bool:
        return self.suite in CF_SUITES

    @property
    def base_suite(self) -> str:
        return CF_SUITES.get(self.suite, self.suite)

    @classmethod
    def default_episodes_per_task(cls) -> int:
        return 50

    # ------------------------------------------------------------------ #
    def _suite(self):
        if self._benchmark is None:
            if self.is_cf:
                self._benchmark = _CFSuite(self.suite)
            else:
                from libero.libero import benchmark  # type: ignore

                self._benchmark = benchmark.get_benchmark_dict()[self.suite]()
        return self._benchmark

    def _cf_conditions(self, task: TaskSpec) -> list[list[str]]:
        """Candidate goal conditions of a LIBERO-CF task, as predicate triples (LIBERO-CF's conditions JSON)."""
        import json
        path = cf_root() / "conditions" / f"{self.suite}.json"
        db = json.load(open(path)) if path.exists() else {}
        conds = db.get(f"{self.suite}/{task.extra['bddl_file']}", [])
        return [c.split() for c in conds]

    def _cf_target(self, task: TaskSpec) -> list[str] | None:
        """The condition the counterfactual *instruction* asks for, read from the JSON file named by
        ``QBD_LIBERO_CF_TARGETS``. LIBERO-CF's BDDL goal is the original task's goal in most
        CF-Spatial tasks, so success is judged against this condition, not against the BDDL goal."""
        import json, os
        from pathlib import Path
        path = os.environ.get("QBD_LIBERO_CF_TARGETS") or str(Path(__file__).resolve().parents[2] / "docs/method/libero_cf_targets.json")
        db = json.load(open(path)) if os.path.exists(path) else {}
        entry = db.get("tasks", db).get(f"{self.suite}/{task.extra['bddl_file']}")
        return entry["target"].split() if entry else None

    def tasks(self) -> list[TaskSpec]:
        suite = self._suite()
        specs = []
        from .instructions import perturb
        languages = [suite.get_task(t).language for t in range(suite.n_tasks)]
        for tid in range(suite.n_tasks):
            task = suite.get_task(tid)
            specs.append(
                TaskSpec(
                    benchmark=self.name,
                    suite=self.suite,
                    task_id=tid,
                    task_name=task.name,
                    instruction=perturb(self.instruction_mode, task.language, tid, languages, self.instruction_variant),
                    max_steps=self.max_steps(self._adapter_max_steps.get(self.suite, self._adapter_max_steps.get(self.base_suite, MAX_STEPS[self.base_suite]))),
                    extra={"bddl_file": task.bddl_file, "problem_folder": task.problem_folder,
                           "init_states_file": task.init_states_file},
                )
            )
        return specs

    def run(self, adapter: VLAAdapter, writer=None, **kwargs):  # type: ignore[override]
        self.configure_for(adapter)
        self._effective()
        return super().run(adapter, writer, **kwargs)

    def _init_states(self, task: TaskSpec):
        """Official 50 initial states per task, loaded directly (``torch.load`` needs
        ``weights_only=False`` on torch >= 2.6, which LIBERO's own helper omits)."""
        if task.task_id not in self._init_states_cache:
            import os

            import torch
            from libero.libero import get_libero_path  # type: ignore

            root = str(cf_root() / "init_files") if self.is_cf else get_libero_path("init_states")
            path = os.path.join(root, task.extra["problem_folder"], task.extra["init_states_file"])
            self._init_states_cache = {task.task_id: torch.load(path, weights_only=False)}
        return self._init_states_cache[task.task_id]

    def _make_env(self, task: TaskSpec):
        if task.task_id in self._env_cache:
            return self._env_cache[task.task_id]
        from libero.libero import get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore
        import os

        root = str(cf_root() / "bddl_files") if self.is_cf else get_libero_path("bddl_files")
        bddl = os.path.join(root, task.extra["problem_folder"], task.extra["bddl_file"])
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.camera_size, camera_widths=self.camera_size)
        env.seed(self.seed)
        # keep a single live env (MuJoCo contexts are expensive); close the previous one
        for old in self._env_cache.values():
            try:
                old.close()
            except Exception:  # pragma: no cover
                pass
        self._env_cache = {task.task_id: env}
        return env

    def _images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        agent = obs["agentview_image"]
        wrist = obs["robot0_eye_in_hand_image"]
        if self.flip_images:
            agent = agent[::-1, ::-1]
            wrist = wrist[::-1, ::-1]
        if self._noise is not None:
            from .perturb import noisy
            sigma, rng = self._noise
            agent, wrist = noisy(agent, sigma, rng), noisy(wrist, sigma, rng)
        return {
            "agentview": np.ascontiguousarray(agent),
            "wrist": np.ascontiguousarray(wrist),
        }

    def run_episode(self, adapter: VLAAdapter, task: TaskSpec, episode: int, meter: LatencyMeter) -> EpisodeOutcome:
        self._effective()
        env = self._make_env(task)
        init_states = self._init_states(task)
        env.reset()
        obs = env.set_init_state(init_states[episode % len(init_states)])
        pert = None
        self._noise = None
        if self.perturb:
            # the model was rebuilt by reset(), so the perturbation is applied afresh; the policy's first
            # observation comes after the settling steps below and is rendered from the perturbed scene
            from . import perturb as _perturb
            pert = _perturb.draw(self.perturb, seed=self.perturb_seed, task_id=task.task_id,
                                 episode=episode % len(init_states), level=self.perturb_level)
            pert["applied"] = _perturb.apply(env, pert)
            if self.perturb == "noise":
                self._noise = (pert["sigma"], np.random.default_rng(pert["noise_seed"]))
                pert["applied"] = {"views": ["agentview", "wrist"], "raw_obs": True}
        adapter.reset(task)

        frames = [] if self.video_dir else None
        t = 0
        steps = 0
        success = False
        max_t = task.max_steps + NUM_STEPS_WAIT
        # LIBERO-CF: every candidate condition of the layout is checked each step; the episode ends as soon
        # as one holds (the counterfactual goal = success; any other = the policy executed a different task)
        cf_conds = self._cf_conditions(task) if self.is_cf else []
        cf_target = self._cf_target(task) if self.is_cf else None
        if self.is_cf and cf_target is None:
            raise RuntimeError(f"no instructed condition registered for {self.suite}/{task.extra['bddl_file']}; add it to the file named by QBD_LIBERO_CF_TARGETS")
        if cf_target and cf_target not in cf_conds:
            cf_conds.append(cf_target)
        cf_satisfied: list[str] = []
        cf_touched: set[str] = set()
        cf_bddl_goal = False
        while t < max_t:
            if t < NUM_STEPS_WAIT:
                obs, _, done, _ = env.step(DUMMY_ACTION)
                t += 1
                if t == NUM_STEPS_WAIT and self.action_mode == "absolute":
                    for robot in env.env.robots:  # OSC_POSE consumes absolute [pos, axis-angle] targets
                        robot.controller.use_delta = False
                continue
            images = self._images(obs)
            ctrl = env.env.robots[0].controller
            raw = {
                "obs": {k: np.asarray(v) for k, v in obs.items()},
                "env": env,
                "controller": {"ee_pos": np.asarray(ctrl.ee_pos), "ee_ori_mat": np.asarray(ctrl.ee_ori_mat)},
            }
            if self._noise is not None:
                # sensor noise covers both cameras for every adapter: one that takes a view from the raw
                # observation (X-VLA: the wrist view) gets the noised image too, in the simulator's orientation
                back = (lambda a: a[::-1, ::-1]) if self.flip_images else (lambda a: a)
                raw["obs"]["agentview_image"] = np.ascontiguousarray(back(images["agentview"]))
                raw["obs"]["robot0_eye_in_hand_image"] = np.ascontiguousarray(back(images["wrist"]))
            observation = self.make_obs(images, task.instruction, libero_proprio(obs), steps, raw)
            with meter.measure():
                action = adapter.act(observation, task)
            action = np.asarray(action, dtype=np.float64).reshape(-1)
            if action.shape[0] != 7:
                raise ValueError(f"LIBERO expects a 7-D action, adapter returned shape {action.shape}")
            obs, _, done, _ = env.step(action.tolist())
            if frames is not None:
                frames.append(images["agentview"])
            t += 1
            steps += 1
            if cf_conds:
                cf_touched |= self._cf_contacts(env, cf_conds)
                cf_satisfied = [" ".join(c) for c in cf_conds if self._cf_holds(env, c)]
                cf_bddl_goal = bool(done)
                if cf_satisfied or done:
                    # success = the instructed condition holds; any other candidate (incl. the BDDL goal, which
                    # is the original task's goal in most CF-Spatial tasks) means a different task was executed
                    success = " ".join(cf_target) in cf_satisfied
                    break
                continue
            if done:
                success = True
                break
        if frames is not None:
            self._save_video(frames, task, episode, success)
        return EpisodeOutcome(
            success=success,
            steps=steps,
            extra={"max_steps": task.max_steps, "camera_size": self.camera_size, "action_mode": self.action_mode,
                   "init_state_id": episode % len(init_states),
                   "instruction_mode": self.instruction_mode, "instruction": task.instruction,
                   **({"perturb": pert} if pert else {}),
                   **({"cf_target": " ".join(cf_target), "cf_conditions": [" ".join(c) for c in cf_conds],
                       "cf_satisfied": cf_satisfied,
                       # 'biased' = a registered non-target candidate (or the BDDL goal) was completed and the
                       # instructed one was not; registered candidates only, not every possible wrong behaviour
                       "cf_biased": (bool(cf_satisfied) or cf_bddl_goal) and not success,
                       "cf_other_satisfied": bool([c for c in cf_satisfied if c != " ".join(cf_target)]) or (cf_bddl_goal and not success),
                       "cf_bddl_goal": cf_bddl_goal, "cf_touched": sorted(cf_touched),
                       "cf_touched_target": cf_target[1] in cf_touched,
                       "cf_contact_error": self._cf_contact_error,
                       "bddl_language": getattr(self._suite().get_task(task.task_id), "bddl_language", None)} if cf_conds else {})},
        )

    @staticmethod
    def _cf_holds(env, cond: list[str]) -> bool:
        try:
            return bool(env.env._eval_predicate(cond))
        except Exception as e:  # unknown object / predicate in a condition: report once, never crash a rollout
            log.warning("cannot evaluate condition %s: %s", cond, e)
            return False

    _cf_contact_error: str | None = None

    def _cf_contacts(self, env, conds: list[list[str]]) -> set[str]:
        """Names of condition subject objects (first argument) currently in contact with the gripper: our own
        target-contact diagnostic (robosuite ``check_contact`` between the gripper model and the object model),
        not a port of LIBERO-CF's contact scan. A failure is recorded once (``cf_contact_error``) instead of being
        silently reported as 'not touched'."""
        touched = set()
        try:
            base = env.env
            gripper = base.robots[0].gripper
            for c in conds:
                obj = c[1] if len(c) >= 2 else None
                if obj in base.objects_dict and base.check_contact(gripper, base.objects_dict[obj]):
                    touched.add(obj)
        except Exception as e:
            if self._cf_contact_error is None:
                self._cf_contact_error = f"{type(e).__name__}: {e}"
                log.warning("target-contact diagnostic failed: %s", self._cf_contact_error)
        return touched

    def _save_video(self, frames: list[np.ndarray], task: TaskSpec, episode: int, success: bool) -> None:
        try:
            import imageio.v2 as imageio  # type: ignore
            import os

            os.makedirs(self.video_dir, exist_ok=True)  # type: ignore[arg-type]
            path = os.path.join(self.video_dir, f"{task.suite}_t{task.task_id}_e{episode}_{'ok' if success else 'fail'}.mp4")  # type: ignore[arg-type]
            imageio.mimwrite(path, frames, fps=30)
        except Exception as e:  # pragma: no cover
            log.warning("could not save video: %s", e)

    def close(self) -> None:
        for env in self._env_cache.values():
            try:
                env.close()
            except Exception:  # pragma: no cover
                pass
        self._env_cache.clear()
