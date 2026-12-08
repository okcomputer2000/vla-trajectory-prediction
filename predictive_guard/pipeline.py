"""Snapshot-based analysis of the still-unexecuted part of an action chunk."""

from __future__ import annotations

import threading
import time
from dataclasses import replace
from typing import Any, Callable, Mapping

import numpy as np

from .calibration import Calibration
from .protocols import ActionChunkPolicy, JointMarkovPredictor
from .safety import check_observed_support, check_steps, constraint_signature
from .types import ActionChunk, ActionSpec, GeometrySpec, GuardReport, PredictionTrace, SafetyLabel, StateHistory, StepDecision


class PredictiveGuard:
    """Analysis only. A report never sends or authorizes controller commands."""

    def __init__(self, predictor: JointMarkovPredictor, calibration: Calibration | None,
                 geometry: GeometrySpec, action_spec: ActionSpec, *, max_state_age_s: float = 0.1,
                 deadline_s: float | None = None) -> None:
        if not np.isfinite(max_state_age_s) or max_state_age_s <= 0:
            raise ValueError("state freshness budget must be finite and positive")
        if deadline_s is not None and (not np.isfinite(deadline_s) or deadline_s <= 0):
            raise ValueError("analysis deadline must be finite and positive")
        self._bundle = (predictor, calibration)
        self._lock = threading.Lock()
        self.geometry, self.action_spec = geometry, action_spec
        self.max_state_age_s, self.deadline_s = max_state_age_s, deadline_s

    def replace_bundle(self, predictor: JointMarkovPredictor, calibration: Calibration) -> None:
        """Publish an independently trained/calibrated snapshot between analyses."""
        if predictor.model_id != calibration.model_id:
            raise ValueError("updated model requires its own matching calibration")
        if predictor.action_spec != self.action_spec:
            raise ValueError("updated model action semantics differ from the active guard")
        with self._lock:
            self._bundle = (predictor, calibration)

    def observe_transition(self, before: StateHistory, executed_action: np.ndarray, after: StateHistory) -> None:
        """Update the active fast heads with a measured, already executed transition."""
        for snapshot in (before, after):
            if self.geometry.require_perception and snapshot.perception is None:
                raise ValueError("online updates require sensor-estimated transition endpoints")
            if snapshot.perception is not None and (not snapshot.perception.ego_valid or snapshot.times[-1] - snapshot.perception.observed_at > self.max_state_age_s):
                raise ValueError("online update endpoint has degraded or stale ego estimation")
        with self._lock:
            predictor, calibration = self._bundle
        updater = getattr(predictor, "update_transition", None)
        if updater is None:
            raise ValueError("active predictor has no online adaptation heads")
        updater(before, executed_action, after)
        if calibration is not None and calibration.scope == "safety_margin":
            base = getattr(predictor, "base", None)
            if base is None:
                raise ValueError("margin adaptation requires an explicit calibration anchor")
            anchor = base.predict(before, np.asarray(executed_action)[None])
            actual = PredictionTrace(after.robot[-1:], after.environment[-1:], anchor.robot_scale, anchor.environment_scale,
                                     anchor.model_id, anchor.period_s)
            zero = replace(calibration, scope="full_trajectory", multiplier=0, margin_error_m=None)
            geometry = replace(self.geometry, observation_error_m=0)
            predicted_step = check_steps(before, anchor, geometry, zero)[0]
            actual_step = check_steps(before, actual, geometry, zero)[0]
            error = predicted_step.witness["nominal_clearance_m"] - actual_step.witness["nominal_clearance_m"]
            if error > calibration.margin_error_m + 1e-8:
                predictor.invalidate_calibration()

    def inspect(self, chunk: ActionChunk, history: StateHistory, *, checked_at: float,
                already_executed_steps: int = 0) -> GuardReport:
        started = time.perf_counter()
        if not np.isfinite(checked_at) or not isinstance(already_executed_steps, int) or not 0 <= already_executed_steps <= len(chunk.actions):
            raise ValueError("finite check time and a valid executed-prefix count are required")
        with self._lock:
            predictor, calibration = self._bundle
        remaining = chunk.actions[already_executed_steps:]
        trace = None
        def unknown(reason: str) -> tuple[StepDecision, ...]:
            return tuple(StepDecision(already_executed_steps + offset, float(history.times[-1] + offset * chunk.spec.period_s),
                                      float(history.times[-1] + (offset + 1) * chunk.spec.period_s), SafetyLabel.UNKNOWN, reason)
                         for offset in range(len(remaining)))
        problem = None
        if chunk.spec != self.action_spec or predictor.action_spec != self.action_spec:
            problem = "action units/controller identity or sampling period mismatch"
        elif history.times[-1] > checked_at + 1e-6 or checked_at - history.times[-1] > self.max_state_age_s:
            problem = "current robot snapshot is stale or from the future"
        elif self.geometry.require_perception and history.perception is None:
            problem = "sensor-estimated ego state and observed scene evidence are required"
        elif history.perception is not None and (not history.perception.ego_valid or checked_at - history.perception.observed_at > self.max_state_age_s):
            problem = "ego state estimation is degraded or stale"
        elif np.any(checked_at - history.observed_at > self.max_state_age_s) or not np.all(history.valid):
            problem = "environment tracks are stale or missing"
        elif chunk.observation_time > history.times[-1] + 1e-6:
            problem = "current state precedes the observation used by the policy"
        elif calibration is None or calibration.model_id != predictor.model_id:
            problem = "missing calibration or model changed after calibration"
        elif len(remaining) > calibration.horizon:
            problem = "remaining horizon exceeds calibration support"
        elif calibration.scope == "safety_margin" and constraint_signature(self.geometry) not in calibration.constraint_signatures:
            problem = "margin calibration does not cover the configured safety constraints"
        if not len(remaining):
            decisions = ()
        elif problem:
            decisions = unknown(problem)
        else:
            try:
                trace = predictor.predict(history, remaining)
                if len(trace.robot_mean) != len(remaining) or not np.isclose(trace.period_s, chunk.spec.period_s):
                    raise ValueError("predictor returned mismatched horizon or period")
                decisions = check_steps(history, trace, self.geometry, calibration, first_step=already_executed_steps)
                decisions = check_observed_support(history, trace, self.geometry, calibration, decisions)
            except (ValueError, RuntimeError, FloatingPointError) as error:
                decisions, trace = unknown(f"prediction unavailable: {error}"), None
        elapsed = time.perf_counter() - started
        if not getattr(predictor, "calibration_is_current", True):
            decisions = tuple(StepDecision(decision.step_index, decision.start_time, decision.end_time,
                                           SafetyLabel.UNKNOWN if decision.label == SafetyLabel.SAFE else decision.label,
                                           "observed prediction error exceeded calibration; recalibration required" if decision.label == SafetyLabel.SAFE else decision.reason,
                                           decision.witness) for decision in decisions)
        oldest_age = max(checked_at - history.times[-1], float(np.max(checked_at - history.observed_at)))
        if len(remaining) and (oldest_age + elapsed > self.max_state_age_s or
                               (self.deadline_s is not None and elapsed > self.deadline_s)):
            decisions = unknown("analysis result missed its freshness/deadline budget")
        blocked = next((decision.step_index for decision in decisions if decision.label != SafetyLabel.SAFE), None)
        risk = next((decision.step_index for decision in decisions if decision.label == SafetyLabel.RISK), None)
        prefix = len(remaining) if blocked is None else blocked - already_executed_steps
        scope = ("configured geometric rules with a calibrated one-sided safety-margin error; no execution authorization"
                 if calibration is not None and calibration.scope == "safety_margin" else
                 "configured sphere/linear-motion constraints and prediction region; no execution authorization")
        if history.perception is not None:
            scope += "; sensor-estimated ego state and observed ground geometry; no water-semantic guarantee"
        return GuardReport(decisions, trace, blocked, risk, prefix, already_executed_steps, checked_at, elapsed, scope)

    def propose_and_inspect(self, policy: ActionChunkPolicy, observation: Mapping[str, Any], *, observation_time: float,
                            latest_history: Callable[[], StateHistory], clock: Callable[[], float],
                            already_executed_steps: int = 0) -> tuple[ActionChunk, GuardReport]:
        chunk = policy.propose(observation, observation_time=observation_time)
        history = latest_history()
        return chunk, self.inspect(chunk, history, checked_at=clock(), already_executed_steps=already_executed_steps)
