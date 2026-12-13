"""Paired rule discovery experiments with a sealed verification panel."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .damage import Damage
from .search import GenomeEvaluation, RuleGenome, SearchConfig, evaluate_genome
from .surrogate import RidgeSurrogate, genome_features
from .tessellation import Boundary, Tessellation

METHODS = ("random", "evolution", "policy", "fixed", "adaptive")


@dataclass(frozen=True)
class Study:
    budget: int = 32
    bootstrap: int = 8
    finalists: int = 3
    repeats: int = 3
    seed: int = 42
    size: int = 16
    warmup: int = 12
    horizon: int = 24
    tessellation: Tessellation = Tessellation.SQUARE_MOORE

    def panels(self, repeat: int) -> tuple[SearchConfig, SearchConfig]:
        common = dict(
            tessellation=self.tessellation, warmup=self.warmup, horizon=self.horizon
        )
        start = self.seed + 6 * repeat
        train = SearchConfig(
            **common,
            sizes=((self.size, self.size),),
            seeds=(start, start + 1),
            damages=(Damage.parse("flip:0.05"), Damage.parse("disk:2")),
        )
        test = SearchConfig(
            **common,
            sizes=((self.size, self.size), (2 * self.size, 2 * self.size)),
            seeds=tuple(range(start + 2, start + 6)),
            boundaries=tuple(Boundary),
            damages=(
                *train.damages,
                Damage.parse("flip:0.15"),
                Damage.parse("stripe:2:row"),
            ),
        )
        return train, test


def metrics(evaluation: GenomeEvaluation) -> dict:
    """Count only valid trials with exact agreement for the final five steps."""
    groups = defaultdict(list)
    for t in evaluation.trials:
        key = f"{t.shape[0]}x{t.shape[1]} · {t.boundary} · {t.damage}"
        groups[key].append(float(t.valid and t.distances[-5:] == [0] * 5))
    rates = {k: float(np.mean(v)) for k, v in groups.items()}
    mean = float(np.mean(list(rates.values())))
    worst = min(rates.values())
    quality = evaluation.coverage * evaluation.quality
    return dict(
        rule=evaluation.genome.to_bs(),
        coverage=evaluation.coverage,
        recovery=mean,
        worst=worst,
        quality=quality,
        conditions=rates,
        score=0.5 * mean + 0.3 * worst + 0.2 * quality,
    )


def decode(bits: int, m: int) -> RuleGenome:
    def counts(offset):
        return frozenset(i for i in range(m + 1) if bits & (1 << (offset + i)))

    return RuleGenome(counts(0), counts(m + 1), m)


def unseen(rng, seen, space):
    while True:
        bits = int(rng.integers(space))
        if bits not in seen:
            return bits


def predictions(rows, candidates, adaptive):
    """Estimate exact score and, for adaptive search, penalize predicted weak conditions."""
    X = np.stack([r["features"] for r in rows])

    def predict(y):
        return RidgeSurrogate(alpha=4).fit(X, np.asarray(y)).predict(candidates)

    mu, sigma = predict([r["score"] for r in rows])
    if not adaptive:
        return mu, mu
    rates = np.array([list(r["conditions"].values()) for r in rows])
    lower = []
    for y in rates.T:
        mean, std = predict(y)
        lower.append(mean - 0.25 * std)
    return mu, mu + 0.2 * sigma + 0.4 * np.min(lower, axis=0)


def discover(config: SearchConfig, spec: Study, method: str, repeat: int):
    rng = np.random.default_rng([spec.seed, repeat])
    m = config.max_neighbors
    width = 2 * (m + 1)
    space = 1 << width
    seen = set()
    rows = []
    weights = np.zeros(width)
    steps = 0
    for i in range(spec.budget):
        gradient = None
        prediction = None
        parent = None
        if i < spec.bootstrap or method == "random":
            bits = unseen(rng, seen, space)
        else:
            # Expand the strongest parent that still has an untested edit.
            for parent in sorted(rows, key=lambda r: -r["score"]):
                moves = [parent["bits"] ^ (1 << j) for j in range(width)]
                moves = [b for b in moves if b not in seen]
                if moves:
                    break
            if not moves:
                bits = unseen(rng, seen, space)
                parent = None
            elif method == "evolution":
                bits = moves[int(rng.integers(len(moves)))]
            else:
                features = np.stack([genome_features(decode(b, m)) for b in moves])
                actions = features[:, :width]
                logits = actions @ weights
                mu = None
                if method in ("fixed", "adaptive"):
                    adaptive = method == "adaptive"
                    data = rows if adaptive else rows[: spec.bootstrap]
                    mu, priority = predictions(data, features, adaptive)
                    logits += 6 * priority
                probs = np.exp(logits - logits.max())
                probs /= probs.sum()
                j = int(rng.choice(len(moves), p=probs))
                bits = moves[j]
                gradient = actions[j] - probs @ actions
                if mu is not None:
                    prediction = float(mu[j])
        genome = decode(bits, m)
        exact = evaluate_genome(genome, config)
        steps += sum(t.exact_steps for t in exact.trials)
        row = metrics(exact)
        if gradient is not None:
            # REINFORCE with the parent's exact score as an action-independent baseline.
            weights += 2.0 * (row["score"] - parent["score"]) * gradient
        rows.append(
            dict(
                **row,
                bits=bits,
                features=genome_features(genome),
                parent=parent["rule"] if parent else None,
                prediction=prediction,
            )
        )
        seen.add(bits)
    for row in rows:
        del row["features"]
    return rows, steps, weights.tolist()


def run_study(spec: Study, progress: Callable[[str], None] | None = None) -> dict:
    train, _ = spec.panels(0)
    if not 2 <= spec.bootstrap < spec.budget <= 1 << (2 * (train.max_neighbors + 1)):
        raise ValueError("require 2 <= bootstrap < budget <= number of possible rules")
    if not 1 <= spec.finalists <= spec.budget or spec.repeats < 1:
        raise ValueError("invalid finalist or repeat count")
    if (
        spec.size < 8
        or spec.size % 2
        or spec.seed < 0
        or spec.horizon < 5
        or spec.warmup < 0
    ):
        raise ValueError(
            "use even size >= 8, horizon >= 5 and nonnegative warmup and seed"
        )
    runs = []
    for repeat in range(spec.repeats):
        train, test = spec.panels(repeat)
        for method in METHODS:
            if progress:
                progress(f"Repeat {repeat + 1}/{spec.repeats} · {method}")
            start = perf_counter()
            rows, steps, weights = discover(train, spec, method, repeat)
            shortlist = sorted(rows, key=lambda r: -r["score"])[: spec.finalists]
            search_seconds = perf_counter() - start
            verified = []
            test_steps = 0
            for entry in shortlist:
                exact = evaluate_genome(decode(entry["bits"], test.max_neighbors), test)
                test_steps += sum(t.exact_steps for t in exact.trials)
                result = metrics(exact)
                verified.append(
                    dict(
                        **result,
                        train_score=entry["score"],
                        confirmed=result["worst"] >= 0.5 and result["recovery"] >= 0.8,
                        trials=[t.to_dict(include_series=True) for t in exact.trials],
                    )
                )
            runs.append(
                dict(
                    method=method,
                    repeat=repeat,
                    search_steps=steps,
                    verification_steps=test_steps,
                    search_seconds=search_seconds,
                    history=rows,
                    weights=weights,
                    verified=verified,
                )
            )
    return dict(
        schema=1, config=asdict(spec), recovery=asdict(train.recovery), runs=runs
    )
