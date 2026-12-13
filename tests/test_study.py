import json

import numpy as np
import pytest

from self_repair.cli import main
from self_repair.damage import Damage
from self_repair.functional import evaluate_repair
from self_repair.rules import TotalisticRule
from self_repair.study import METHODS, Study, decode, discover, run_study
from self_repair.tessellation import Tessellation


def test_high_counts_roundtrip():
    genome = decode((1 << 10) | (1 << 24) | (1 << 25), 12)
    assert genome.to_bs() == "B[10]/S[11][12]"
    assert TotalisticRule.from_bs(genome.to_bs()).birth == {10}
    assert TotalisticRule.from_bs(genome.to_bs()).survival == {11, 12}
    assert TotalisticRule.from_bs("B10/S").birth == {0, 1}


def test_transient_extinction_invalidates_trial():
    # Checkerboard -> empty -> saturated -> four surviving corners.
    state = np.indices((8, 8)).sum(axis=0) % 2
    from self_repair.functional import RecoveryConfig

    trial = evaluate_repair(
        TotalisticRule.from_bs("B0/S2"),
        state.shape,
        0,
        Damage.parse("flip:0.2"),
        initial_state=state,
        boundary="dead",
        tessellation="square_von_neumann",
        warmup=0,
        horizon=3,
        recovery=RecoveryConfig(sustain=1),
    )
    assert trial.degenerate_reason == "reference_died"
    assert 0 < trial.reference_density_end < 1


def test_paired_study(tmp_path):
    assert (
        main(
            [
                "study",
                "--budget",
                "5",
                "--bootstrap",
                "2",
                "--size",
                "8",
                "--warmup",
                "1",
                "--horizon",
                "5",
                "--repeats",
                "1",
                "--finalists",
                "1",
                "--output",
                str(tmp_path),
            ]
        )
        == 0
    )
    runs = json.loads((tmp_path / "study.json").read_text(encoding="utf8"))["runs"]
    assert [r["method"] for r in runs] == list(METHODS)
    assert (tmp_path / "index.html").read_text(encoding="utf8").count("<details>") == 5
    for r in runs:
        assert r["search_steps"] == 5 * 8 * 12
        assert r["verification_steps"] == 96 * 12
        assert r["history"][:2] == runs[0]["history"][:2]
        assert len({h["rule"] for h in r["history"]}) == 5
        v = r["verified"][0]
        assert v["train_score"] == max(h["score"] for h in r["history"])
        assert len(v["conditions"]) == 24
        assert {t["seed"] for t in v["trials"]} == set(range(44, 48))
        assert all(len(t["distances"]) == 5 for t in v["trials"])
        assert (r["history"][-1]["prediction"] is not None) == (
            r["method"] in ("fixed", "adaptive")
        )


def test_replay():
    spec = Study(budget=10, bootstrap=3, size=8, warmup=1, horizon=5)
    train, test = spec.panels(0)
    assert set(train.seeds).isdisjoint(test.seeds)
    assert discover(train, spec, "adaptive", 0) == discover(train, spec, "adaptive", 0)


@pytest.mark.parametrize(
    "spec",
    [
        Study(budget=257, tessellation=Tessellation.TRIANGULAR),
        Study(repeats=0),
        Study(horizon=4),
        Study(size=9),
        Study(finalists=0),
    ],
)
def test_bad_protocol(spec):
    with pytest.raises(ValueError):
        run_study(spec)
