from qbdvla.benchmarks.instructions import MODES, PARAPHRASES, paraphrase_of, perturb

GOAL = list(PARAPHRASES)
SPATIAL = ["pick up the black bowl between the plate and the ramekin and place it on the plate",
           "pick up the black bowl next to the ramekin and place it on the plate"]


def test_paraphrase_covers_goal_suite_and_spatial_pattern():
    assert len(GOAL) == 10
    for i, ins in enumerate(GOAL):
        for v in (0, 1):
            p = perturb("paraphrase", ins, i, GOAL, v)
            assert p != ins and p.strip()
    assert paraphrase_of(SPATIAL[0], 0) == "grab the black bowl between the plate and the ramekin and put it on the plate"


def test_swap_is_another_task_and_deterministic():
    for i, ins in enumerate(GOAL):
        s = perturb("swap", ins, i, GOAL)
        assert s in GOAL and s != ins
        assert s == perturb("swap", ins, i, GOAL)
    assert perturb("swap", GOAL[0], 0, GOAL, 1) != perturb("swap", GOAL[0], 0, GOAL, 0)


def test_shuffle_empty_original():
    ins = GOAL[3]
    sh = perturb("shuffle", ins, 3, GOAL)
    assert sorted(sh.split()) == sorted(ins.split()) and sh != ins
    assert perturb("empty", ins, 3, GOAL) == ""
    assert perturb("original", ins, 3, GOAL) == ins
    assert {"original", "paraphrase", "swap", "shuffle", "empty"} <= set(MODES)
