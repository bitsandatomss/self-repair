"""Matched ablations of sequential design, coarse forecasting and learned damage."""

from dataclasses import dataclass, replace, asdict
from statistics import mean

import numpy as np

from .damage import Damage
from .dynamics import Dynamics, bits_of
from .search import evaluate_genome
from .study import Study, decode, metrics
from .tessellation import Tessellation

ARMS = ("immediate", "delayed", "forecast", "duel")
ATTACKS = ("flip:0.10", "kill:0.10", "lesion:0.10", "stripe:1:col", "scramble:0.10")


@dataclass(frozen=True)
class Arena:
    episodes: int = 6
    depth: int = 4
    repeats: int = 2
    seed: int = 42
    size: int = 16
    warmup: int = 12
    horizon: int = 24
    tessellation: Tessellation = Tessellation.SQUARE_MOORE
    discount: float = 0.9

    def panels(self, repeat):
        spec = Study(
            size=self.size,
            seed=self.seed,
            warmup=self.warmup,
            horizon=self.horizon,
            tessellation=self.tessellation,
        )
        train, test = spec.panels(repeat)
        if not 2 <= self.depth <= 2 * (train.max_neighbors + 1):
            raise ValueError("depth must be between 2 and the rule bit count")
        if (
            min(self.episodes, self.repeats) < 1
            or self.seed < 0
            or not 0 < self.discount <= 1
        ):
            raise ValueError(
                "use positive episodes/repeats, seed >= 0 and discount in (0,1]"
            )
        if self.size < 8 or self.size % 2 or self.horizon < 5 or self.warmup < 0:
            raise ValueError("use even size >= 8, horizon >= 5 and warmup >= 0")
        return train, test


def returns(rewards, discount):
    out = []
    value = 0.0
    for reward in reversed(rewards):
        value = reward + discount * value
        out.append(value)
    return out[::-1]


def softmax(logits):
    values = np.exp(logits - logits.max())
    return values / values.sum()


class Attacker:
    """Separate contextual softmax policy with its own RNG and moving baseline."""

    def __init__(self, width, rng, enabled):
        self.weights = np.zeros((len(ATTACKS), width + 1))
        self.rng = rng
        self.enabled = enabled
        self.baseline = 0.0

    def choose(self, genome):
        self.context = np.r_[1.0, bits_of(genome) / np.sqrt(self.weights.shape[1] - 1)]
        self.probs = softmax(self.weights @ self.context)
        self.index = int(self.rng.choice(len(ATTACKS), p=self.probs))
        return ATTACKS[self.index]

    def learn(self, trials):
        # No reward for making the reference degenerate or missing live cells.
        reward = mean(1 - t.quality if t.valid else 0.0 for t in trials)
        if self.enabled:
            gradient = np.eye(len(ATTACKS))[self.index] - self.probs
            self.weights += (
                0.5 * (reward - self.baseline) * np.outer(gradient, self.context)
            )
            self.baseline += 0.1 * (reward - self.baseline)
        return reward


def containment(trials):
    """Distinguish partial containment even when clipped repair quality is zero."""
    return mean(
        t.initial_distance / (t.initial_distance + t.residual_distance)
        if t.valid
        else 0.0
        for t in trials
    )


def train_arm(spec, repeat, arm, train):
    m = train.max_neighbors
    width = 2 * (m + 1)
    starts, edits, damage = [
        np.random.default_rng([spec.seed, repeat, k]) for k in range(3)
    ]
    model = Dynamics(width)
    attacker = Attacker(width, damage, arm == "duel")
    weights = np.zeros(width)
    history = []
    steps = 0
    baseline = np.zeros(spec.depth)
    for episode in range(spec.episodes):
        bits = int(starts.integers(1 << width))
        available = list(range(width))
        gradients = []
        path = []
        for step in range(spec.depth):
            candidates = [decode(bits ^ (1 << j), m) for j in available]
            actions = np.stack([bits_of(g) for g in candidates])
            logits = actions @ weights
            forecasts = None
            if arm in ("forecast", "duel") and model.samples:
                # A standardized hypothetical perturbation for every candidate.
                initial = np.tile([0.05, 0.01], (len(actions), 1))
                forecasts = model.rollout(actions, initial, spec.horizon)[
                    :, -5:, 0
                ].mean(axis=1)
                logits -= 4 * forecasts
            probs = softmax(logits)
            pick = int(edits.choice(len(actions), p=probs))
            gradients.append(actions[pick] - probs @ actions)
            edit = available.pop(pick)
            bits ^= 1 << edit
            genome = candidates[pick]
            attack = attacker.choose(genome)
            anchor = evaluate_genome(genome, train)
            challenge = evaluate_genome(
                genome, replace(train, damages=(Damage.parse(attack),))
            )
            trials = anchor.trials + challenge.trials
            steps += sum(t.exact_steps for t in trials)
            fixed = metrics(anchor)
            stress = metrics(challenge)
            partial = 0.7 * containment(anchor.trials) + 0.3 * containment(
                challenge.trials
            )
            reward = (
                0.9 * (0.7 * fixed["score"] + 0.3 * stress["score"]) + 0.1 * partial
            )
            attack_reward = attacker.learn(challenge.trials)
            path.append(
                dict(
                    episode=episode,
                    step=step,
                    bits=bits,
                    rule=genome.to_bs(),
                    edit=edit,
                    probability=float(probs[pick]),
                    attack=attack,
                    attack_probs=attacker.probs.tolist(),
                    attack_reward=attack_reward,
                    anchor=fixed,
                    challenge=stress,
                    containment=partial,
                    reward=reward,
                    forecast=float(forecasts[pick]) if forecasts is not None else None,
                    attack_trials=[
                        t.to_dict(include_series=True) for t in challenge.trials
                    ],
                )
            )
            if arm in ("forecast", "duel"):
                model.update(genome, trials)
        credit = returns(
            [row["reward"] for row in path], 0 if arm == "immediate" else spec.discount
        )
        for j, (row, value) in enumerate(zip(path, credit)):
            row["return"] = value
            weights += 0.5 * (value - baseline[j]) * gradients[j]
            baseline[j] += 0.25 * (value - baseline[j])
        history.extend(path)
    # Compare candidates on identical anchors, independent of the attack they drew.
    best = max(history, key=lambda row: row["anchor"]["score"])
    return dict(
        arm=arm,
        repeat=repeat,
        history=history,
        search_steps=steps,
        designer_weights=weights.tolist(),
        attacker_weights=attacker.weights.tolist(),
        transitions=model.samples,
        coefficients=model.coef.tolist() if model.samples else None,
        selected_bits=best["bits"],
    ), model


def run_arena(spec: Arena, progress=None):
    spec.panels(0)
    runs = []
    for repeat in range(spec.repeats):
        train, test = spec.panels(repeat)
        for arm in ARMS:
            if progress:
                progress(f"Repeat {repeat + 1}/{spec.repeats} · {arm}")
            result, model = train_arm(spec, repeat, arm, train)
            genome = decode(result["selected_bits"], train.max_neighbors)
            verified = evaluate_genome(genome, test)
            result.update(
                verified=metrics(verified),
                verification_steps=sum(t.exact_steps for t in verified.trials),
                trials=[t.to_dict(include_series=True) for t in verified.trials],
                audit=model.audit(genome, verified.trials),
            )
            runs.append(result)
    return dict(schema=1, config=asdict(spec), attacks=list(ATTACKS), runs=runs)
