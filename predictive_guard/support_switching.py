"""Continuous position forecasts with fixed or state-dependent mode transitions."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


MODES = ("supported_rest", "supported_motion", "falling")
STEP_S = .05
GRAVITY = 9.81
MEASUREMENT_NOISE = np.diag(np.square([.005, .003]))
MEASURE = np.eye(4)[[0, 2]]
INITIAL_COVARIANCE = np.diag(np.square([.01, .09, .005, .10]))
PROCESS_NOISE = np.array([
    np.diag(np.square([.004, .08, .002, .035])),
    np.diag(np.square([.006, .14, .003, .045])),
    np.diag(np.square([.009, .16, .008, .12])),
])


def transition_features(mean, pusher, command):
    """Use estimated position relative to the edge and the issued push velocity."""
    rear, speed = mean[..., 0], mean[..., 1]
    travel = np.minimum(np.maximum(pusher + command * STEP_S - rear, 0.), .08)
    return np.stack((np.clip(rear / .05, -6., 6.),
                     np.clip(speed / .3, -4., 4.),
                     np.clip((rear + speed * STEP_S) / .05, -6., 6.),
                     travel / .05), axis=-1)


@dataclass
class ModeTransitions:
    fixed: np.ndarray
    coefficients: np.ndarray | None = None

    def matrix(self, means, pusher, command):
        if self.coefficients is None:
            return self.fixed
        features = transition_features(means[:2], pusher, command)
        design = np.column_stack((np.ones(2), features))
        logits = np.einsum("ij,ijk->ik", design, self.coefficients)
        matrix = self.fixed.copy()
        matrix[:2] = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        return matrix


def fit_fixed_transitions(sources, targets):
    """Estimate a fixed transition matrix with a half-count prior."""
    counts = np.full((3, 3), .5)
    np.add.at(counts, (sources, targets), 1.)
    counts[2] = [0., 0., 1.]
    fixed = counts / counts.sum(axis=1, keepdims=True)
    return ModeTransitions(fixed), counts


def fit_dependent_transitions(fixed, sources, targets, features):
    """Learn changes to the fixed transition logits from measured evidence."""
    coefficients = []
    for mode in range(2):
        selected = sources == mode
        design = np.column_stack((np.ones(selected.sum()), features[selected]))
        outcome = np.eye(3)[targets[selected]]
        prior = np.log(fixed.fixed[mode])
        initial = np.vstack((prior, np.zeros((features.shape[1], 3))))
        observed = outcome.sum(axis=0) > 0
        adjustable = np.broadcast_to(observed, initial.shape)

        def objective(flat):
            weights = initial.copy()
            weights[adjustable] = flat
            logits = design @ weights
            log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
            regularized = weights - initial
            penalty = 2. * np.square(regularized).sum()
            gradient = design.T @ (np.exp(log_prob) - outcome) + 4. * regularized
            return -(log_prob * outcome).sum() + penalty, gradient[adjustable]

        if observed.sum() > 1:
            result = minimize(objective, initial[adjustable], jac=True, method="L-BFGS-B",
                              options={"maxiter": 240})
            if not result.success:
                raise RuntimeError(f"Transition fit for {MODES[mode]} failed: {result.message}")
            initial[adjustable] = result.x
        coefficients.append(initial)
    return ModeTransitions(fixed.fixed, np.array(coefficients))


@dataclass
class ModeEstimate:
    probabilities: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    @classmethod
    def initialize(cls, measurement):
        initial = np.array([measurement[0], 0., measurement[1], 0.])
        return cls(np.array([.94, .06, 0.]), np.tile(initial, (3, 1)),
                   np.tile(INITIAL_COVARIANCE, (3, 1, 1)))

    def predict(self, transitions, pusher, command):
        """Mix predecessor states, then propagate each destination model."""
        transition = transitions.matrix(self.means, pusher, command)
        joint = self.probabilities[:, None] * transition
        probabilities = joint.sum(axis=0)
        mixing = np.divide(joint, probabilities, out=np.eye(3), where=probabilities > 0)
        means = mixing.T @ self.means
        offsets = self.means[:, None] - means
        covariance = (mixing[..., None, None] * (
            self.covariances[:, None] + offsets[..., None] * offsets[..., None, :])).sum(axis=0)

        models = np.tile(np.eye(4), (3, 1, 1))
        damping = np.array([.18, .90, 1.])
        models[:, 0, 1] = .5 * STEP_S * (1 + damping)
        models[:, 1, 1] = damping
        models[2, 2, 3] = STEP_S
        models[:2, 3, 3] = 0.
        push_fraction = np.clip((pusher + command * STEP_S - means[:2, 0] + .004) / .015, 0., 1.)
        velocity_delta = push_fraction * np.maximum(command - damping[:2] * means[:2, 1], 0.)
        means = (models @ means[..., None])[..., 0]
        means[:2, 0] += .5 * STEP_S * velocity_delta
        means[:2, 1] += velocity_delta
        means[2, 2:] -= GRAVITY * np.array([.5 * STEP_S**2, STEP_S])
        return ModeEstimate(probabilities, means,
                            models @ covariance @ models.transpose(0, 2, 1) + PROCESS_NOISE)

    def observe(self, measurement):
        if not np.all(np.isfinite(measurement)):
            return self
        residual = measurement - self.means @ MEASURE.T
        projected = self.covariances @ MEASURE.T
        innovation = MEASURE @ projected + MEASUREMENT_NOISE
        gain = np.linalg.solve(innovation, projected.transpose(0, 2, 1)).transpose(0, 2, 1)
        squared = np.einsum("ij,ij->i", residual,
                            np.linalg.solve(innovation, residual[..., None])[..., 0])
        log_likelihood = -.5 * (squared + np.linalg.slogdet(innovation)[1])
        log_likelihood -= log_likelihood.max()
        probabilities = self.probabilities * np.exp(np.maximum(log_likelihood, -700.))
        posterior = self.means + (gain @ residual[..., None])[..., 0]
        transform = np.eye(4) - gain @ MEASURE
        covariance = (transform @ self.covariances @ transform.transpose(0, 2, 1)
                      + gain @ MEASUREMENT_NOISE @ gain.transpose(0, 2, 1))
        return ModeEstimate(probabilities / probabilities.sum(), posterior, covariance)


def forecast(estimate, transitions, pusher, commands):
    """Return cumulative loss-of-support probability and per-mode position estimates."""
    estimates = []
    for command in commands:
        estimate = estimate.predict(transitions, pusher, command)
        estimates.append(estimate)
        pusher += command * STEP_S
    probabilities = np.array([item.probabilities for item in estimates])
    positions = np.array([item.means[:, [0, 2]] for item in estimates])
    return probabilities, positions
