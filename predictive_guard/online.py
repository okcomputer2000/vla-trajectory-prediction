"""Background incremental fitting with validation and fresh version-bound calibration."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import copy
from dataclasses import dataclass
import threading
from typing import Callable

import numpy as np

from .calibration import Calibration, calibrate
from .adaptive import AdaptiveJointPredictor
from .data import Episode, require_disjoint
from .models import CoupledDynamics
from .pipeline import PredictiveGuard
from .training import evaluate, fit


@dataclass(frozen=True)
class UpdateResult:
    accepted: bool
    previous_model_id: str
    candidate_model_id: str
    baseline_loss: float
    candidate_loss: float
    reason: str


class OnlineAdapter:
    """Submit complete measured trajectory groups from a collector, never predictions.

    Incremental optimization occurs on a private model copy. The serving pair
    and its calibration are published together after independent validation.
    This is continual system identification, not an online safety theorem.
    """

    def __init__(self, guard: PredictiveGuard, active_model: CoupledDynamics, calibration: Calibration,
                 *, max_loss_ratio: float = 1.05, max_pending_updates: int = 1, fast_adaptation: bool = True,
                 calibrator: Callable[[CoupledDynamics, list[Episode]], Calibration] | None = None) -> None:
        if active_model.model_id != calibration.model_id or not active_model.fitted:
            raise ValueError("online adaptation needs a trained, calibrated starting snapshot")
        if calibration.scope != "full_trajectory" and calibrator is None:
            raise ValueError("background margin-calibrated retraining needs the deployment's rule-aware calibrator")
        if not np.isfinite(max_loss_ratio) or max_loss_ratio <= 0 or max_pending_updates < 1:
            raise ValueError("positive update acceptance ratio and queue bound are required")
        self.guard, self.active_model, self.calibration = guard, active_model, calibration
        self.max_loss_ratio = max_loss_ratio
        self.fast_adaptation = fast_adaptation
        self.calibrator = calibrator
        self._used_evaluation_groups = set(calibration.groups) | set(active_model.selection_groups)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dynamics-update")
        self._slots = threading.BoundedSemaphore(max_pending_updates)
        self._lock = threading.Lock()
        self._closed = False
        self._publish(active_model, calibration)

    def _publish(self, model: CoupledDynamics, calibration: Calibration) -> None:
        predictor = AdaptiveJointPredictor(model, calibration) if self.fast_adaptation else model
        self.guard.replace_bundle(predictor, calibration)

    def submit(self, training: list[Episode], calibration: list[Episode], validation: list[Episode],
               *, epochs: int = 2, learning_rate: float = 1e-4, seed: int = 0) -> Future[UpdateResult]:
        """Nonblocking submission; reject excess jobs rather than accumulate old updates."""
        require_disjoint(training, calibration, validation)
        if not training or not calibration or not validation:
            raise ValueError("independent measured train/calibration/validation groups are required")
        with self._lock:
            if self._closed:
                raise RuntimeError("online adapter is closed")
            if not self._slots.acquire(blocking=False):
                raise RuntimeError("update queue is full; retain active models and collect newer data")
            try:
                future = self._executor.submit(self._update, list(training), list(calibration), list(validation),
                                               epochs, learning_rate, seed)
            except BaseException:
                self._slots.release()
                raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def _update(self, training: list[Episode], calibration: list[Episode], validation: list[Episode],
                epochs: int, learning_rate: float, seed: int) -> UpdateResult:
        active = self.active_model
        heldout = {episode.group for episode in calibration + validation}
        if heldout & (self._used_evaluation_groups | set(active.training_groups)):
            raise ValueError("online validation/calibration requires fresh independent groups")
        self._used_evaluation_groups.update(heldout)
        baseline = evaluate(active, validation)
        candidate = copy.deepcopy(active)
        fit(candidate, training, epochs=epochs, learning_rate=learning_rate, seed=seed, warm_start=True)
        updated = evaluate(candidate, validation)
        accepted = updated <= self.max_loss_ratio * baseline + 1e-8
        candidate.selection_groups = tuple(sorted(set(candidate.selection_groups) | {episode.group for episode in validation}))
        previous_id, candidate_id = active.model_id, candidate.model_id
        if not accepted:
            return UpdateResult(False, previous_id, candidate_id, baseline, updated, "held-out prediction error increased beyond the acceptance ratio")
        new_calibration = (self.calibrator(candidate, calibration) if self.calibrator is not None else
                           calibrate(candidate, calibration, alpha=self.calibration.alpha))
        if new_calibration.scope != self.calibration.scope:
            raise ValueError("updated calibration changed the monitored scope")
        self._publish(candidate, new_calibration)
        self.active_model, self.calibration = candidate, new_calibration
        return UpdateResult(True, previous_id, candidate_id, baseline, updated, "validated model pair and fresh calibration published atomically")

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "OnlineAdapter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
