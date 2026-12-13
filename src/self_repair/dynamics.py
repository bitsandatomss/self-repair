"""Online two-variable transition model for paired automaton trajectories."""

import numpy as np

from .functional import TrialResult
from .search import RuleGenome


def bits_of(genome: RuleGenome) -> np.ndarray:
    return np.array(
        [
            i in counts
            for counts in (genome.birth, genome.survival)
            for i in range(genome.max_neighbors + 1)
        ],
        dtype=float,
    )


def trajectory(trial: TrialResult) -> np.ndarray:
    area = trial.shape[0] * trial.shape[1]
    return np.column_stack(
        (
            np.asarray([trial.initial_distance, *trial.distances]) / area,
            [trial.initial_density_gap, *trial.density_distances],
        )
    )


def features(states, rules):
    # Multiplying by disagreement preserves the absorbing zero-error state.
    h, gap = states.T
    return np.column_stack((h, gap, h * h, h * gap, h[:, None] * rules))


class Dynamics:
    """Ridge sufficient statistics updated only with exact training transitions."""

    def __init__(self, width: int):
        self.gram = 0.05 * np.eye(width + 4)
        self.rhs = np.zeros((width + 4, 2))
        self.coef = np.zeros_like(self.rhs)
        self.samples = 0

    def update(self, genome: RuleGenome, trials: list[TrialResult]):
        for t in trials:
            if not t.valid:
                continue
            states = trajectory(t)
            x = features(states[:-1], bits_of(genome))
            self.gram += x.T @ x
            self.rhs += x.T @ states[1:]
            self.samples += len(x)
        if self.samples:
            self.coef = np.linalg.solve(self.gram, self.rhs)

    def rollout(self, rules, initial, horizon):
        state = np.asarray(initial, dtype=float)
        predictions = []
        for _ in range(horizon):
            state = np.clip(features(state, rules) @ self.coef, 0, 1)
            state[:, 1] = np.minimum(state[:, 0], state[:, 1])
            predictions.append(state)
        return np.stack(predictions, axis=1)

    def audit(self, genome, trials):
        actual = [trajectory(t) for t in trials if t.valid]
        if not actual or not self.samples:
            return None
        states = np.stack(actual)
        predicted = self.rollout(bits_of(genome), states[:, 0], states.shape[1] - 1)
        errors = np.abs(predicted - states[:, 1:])
        persistence = np.abs(states[:, :1] - states[:, 1:])
        return dict(
            valid_trials=len(actual),
            mae_by_step=errors.mean(axis=0).tolist(),
            mae=errors.mean(axis=(0, 1)).tolist(),
            persistence_mae=persistence.mean(axis=(0, 1)).tolist(),
        )
