import json
import numpy as np
import pytest

from self_repair.arena import Arena, ARMS, Attacker, returns, train_arm
from self_repair.cli import main
from self_repair.dynamics import Dynamics, trajectory
from self_repair.functional import TrialResult
from self_repair.study import decode


def test_delayed_credit():
    assert returns([0, 0, 1], 0.5) == [0.25, 0.5, 1]
    assert returns([0, 0, 1], 0) == [0, 0, 1]


def test_learned_transition_is_recursive_and_bounded():
    t = TrialResult(
        "B/S",
        "",
        "square_moore",
        "wrap",
        (8, 8),
        0,
        0.35,
        "flip",
        0,
        5,
        32,
        0.5,
        distances=[16, 8, 4, 2, 1],
        density_distances=[0.0] * 5,
        valid=True,
    )
    model = Dynamics(18)
    g = decode(0, 8)
    assert model.audit(g, [t]) is None
    model.update(g, [t])
    coef = model.coef.copy()
    audit = model.audit(g, [t])
    assert audit["mae"][0] < audit["persistence_mae"][0]
    assert len(audit["mae_by_step"]) == 5
    assert np.array_equal(model.coef, coef)
    assert trajectory(t)[0].tolist() == [0.5, 0.0]
    out = model.rollout(np.zeros((2, 18)), [[0, 0], [1, 1]], 20)
    assert np.all(out[0] == 0)
    assert np.all((out >= 0) & (out <= 1))
    assert np.all(out[:, :, 1] <= out[:, :, 0])
    t.valid = False
    model.update(g, [t])
    assert model.samples == 5
    assert model.audit(g, [t]) is None


def test_attack_reward():
    policy = Attacker(18, np.random.default_rng(7), True)
    policy.choose(decode(1, 8))
    t = TrialResult(
        "B/S", "", "square_moore", "wrap", (8, 8), 0, 0.35, "flip", 0, 5, 0, 0.0
    )
    assert policy.learn([t]) == 0
    assert not policy.weights.any()
    t.valid = True
    assert policy.learn([t]) == 1
    assert policy.weights[policy.index, 0] > 0


def test_arena_cli(tmp_path):
    assert (
        main(
            [
                "arena",
                "--episodes",
                "2",
                "--depth",
                "3",
                "--size",
                "8",
                "--warmup",
                "1",
                "--horizon",
                "5",
                "--repeats",
                "1",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "arena.json").read_text(encoding="utf8"))
    runs = report["runs"]
    assert tuple(r["arm"] for r in runs) == ARMS
    assert (tmp_path / "index.html").read_text(encoding="utf8").count("<details>") == 4
    for r in runs:
        assert r["search_steps"] == 6 * 12 * 12
        assert r["verification_steps"] == 96 * 12
        assert {t["seed"] for t in r["trials"]} == set(range(44, 48))
        assert (
            r["selected_bits"]
            == max(r["history"], key=lambda h: h["anchor"]["score"])["bits"]
        )
        assert np.any(r["attacker_weights"]) == (r["arm"] == "duel")
        assert np.any(r["designer_weights"])
        assert (r["audit"] is not None) == (r["arm"] in ("forecast", "duel"))
        assert r["history"][0]["forecast"] is None
        for j in (0, 3):
            path = r["history"][j : j + 3]
            assert len({h["edit"] for h in path}) == 3
            for a, b in zip(path, path[1:]):
                assert a["bits"] ^ b["bits"] == 1 << b["edit"]
                gamma = 0 if r["arm"] == "immediate" else 0.9
                assert a["return"] == pytest.approx(a["reward"] + gamma * b["return"])
            assert path[-1]["reward"] == path[-1]["return"]
    assert runs[0]["history"][0]["bits"] == runs[-1]["history"][0]["bits"]
    spec = Arena(episodes=2, depth=3, size=8, warmup=1, horizon=5, repeats=1)
    result, _ = train_arm(spec, 0, "duel", spec.panels(0)[0])
    assert result["history"] == runs[-1]["history"]


@pytest.mark.parametrize(
    "spec",
    [
        Arena(depth=1),
        Arena(depth=19),
        Arena(size=9),
        Arena(repeats=0),
        Arena(discount=1.1),
        Arena(horizon=4),
    ],
)
def test_invalid_spec(spec):
    with pytest.raises(ValueError):
        spec.panels(0)
