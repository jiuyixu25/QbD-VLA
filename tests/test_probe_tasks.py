import pytest
from qbdvla.benchmarks.base import TaskSpec
from qbdvla.search.probe import select_probe_tasks


class FakeRunner:
    suite = "fake"

    def __init__(self, spec):  # spec: list of (family, n_episodes)
        self._tasks = [TaskSpec(benchmark="f", suite="fake", task_id=i, task_name=f"t{i}",
                                instruction="", max_steps=10, extra={"family": fam, "n_episodes": n})
                       for i, (fam, n) in enumerate(spec)]

    def tasks(self):
        return list(self._tasks)

    def episodes_for(self, task):
        return list(range(int(task.extra["n_episodes"])))


SPEC = [("a", 60)] * 10 + [("b", 25)] * 10 + [("c", 9)] * 10 + [("d", 1)] * 10


def test_filters_tasks_without_enough_episodes():
    r = FakeRunner(SPEC)
    picked = select_probe_tasks(r, 100, blocks=3, episodes_from=0)
    assert all(int(t.extra["n_episodes"]) >= 3 for t in picked)
    assert len(picked) == 30  # the 1-episode family is unusable for 3 blocks


def test_stratifies_across_families_and_is_deterministic():
    r = FakeRunner(SPEC)
    picked = select_probe_tasks(r, 6, blocks=3, episodes_from=0, seed=0)
    assert len(picked) == 6
    fams = {t.extra["family"] for t in picked}
    assert fams == {"a", "b", "c"}                      # every usable family represented
    again = select_probe_tasks(r, 6, blocks=3, episodes_from=0, seed=0)
    assert [t.task_id for t in picked] == [t.task_id for t in again]
    assert picked == sorted(picked, key=lambda t: t.task_id)


def test_respects_episodes_from_offset():
    r = FakeRunner(SPEC)
    picked = select_probe_tasks(r, 100, blocks=3, episodes_from=20)
    assert all(int(t.extra["n_episodes"]) >= 23 for t in picked)   # the 60- and 25-episode families
    assert len(picked) == 20
    with pytest.raises(ValueError, match="no task"):
        select_probe_tasks(r, 5, blocks=3, episodes_from=100)


def test_run_block_takes_minimum_over_instruction_modes():
    """A grounding-aware probe block scores every instruction mode and keeps the worst."""
    from qbdvla.search.probe import make_run_block

    class Runner:
        instruction_mode = "original"

        def tasks(self):
            return [TaskSpec(benchmark="f", suite="fake", task_id=i, task_name=f"t{i}", instruction=self.instruction_mode,
                             max_steps=10, extra={}) for i in range(4)]

        def run(self, adapter, writer, *, tasks, episodes, log_every):
            tasks = tasks or self.tasks()
            succ = {"original": 4, "paraphrase": 1}[tasks[0].instruction]
            return {"success_rate": {"point": succ / len(tasks), "n": len(tasks)}}

    class Space:
        def apply(self, cfg): pass

    class Vault:
        def restore(self): pass

    class Cfg:
        def pretty(self): return "cfg"

    runner = Runner()
    plain = make_run_block(None, runner, Space(), Vault(), episodes_from=20)
    assert plain(Cfg(), 0) == 4
    ground = make_run_block(None, runner, Space(), Vault(), episodes_from=20, instruction_modes=("original", "paraphrase"),
                            modes_objective="min")
    assert ground(Cfg(), 0) == 1
    assert runner.instruction_mode == "original"  # restored after the block
    subset = make_run_block(None, runner, Space(), Vault(), episodes_from=20, tasks=runner.tasks()[:2],
                            instruction_modes=("original", "paraphrase"), modes_objective="min")
    assert subset(Cfg(), 0) == 1
    # default objective: one count per mode, so the search can hold each mode to its own floor
    floors = make_run_block(None, runner, Space(), Vault(), episodes_from=20, instruction_modes=("original", "paraphrase"))
    assert floors(Cfg(), 0) == {"original": 4, "paraphrase": 1}


def test_libero_cf_suites_list_tasks_from_the_checkout():
    import pytest
    from qbdvla.benchmarks.libero import CF_SUITES, cf_root, _CFSuite, LiberoRunner

    if not cf_root().is_dir():
        pytest.skip("LIBERO-CF checkout missing")
    assert set(CF_SUITES) <= set(LiberoRunner.suites())
    s = _CFSuite("libero_cf_spatial")
    assert s.n_tasks == 15 and s.get_task(0).language.lower().startswith("pick")
    assert _CFSuite("libero_cf_object").n_tasks == 10
    r = LiberoRunner("libero_cf_object", episodes_per_task=2)
    tasks = r.tasks()
    assert len(tasks) == 10 and tasks[0].max_steps == r.max_steps(280)   # base suite horizon (libero_object)
    conds = r._cf_conditions(tasks[0])
    assert conds and all(len(c) == 3 for c in conds)
