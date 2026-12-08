"""Stage interfaces; controller and feedback interfaces have no implementations."""

from typing import Any, Mapping, Protocol

from .types import ActionChunk, ActionSpec, GuardReport, PredictionTrace, StateHistory


class ActionChunkPolicy(Protocol):
    def propose(self, observation: Mapping[str, Any], *, observation_time: float) -> ActionChunk: ...


class JointMarkovPredictor(Protocol):
    @property
    def action_spec(self) -> ActionSpec: ...

    @property
    def model_id(self) -> str: ...

    def predict(self, history: StateHistory, actions: Any) -> PredictionTrace: ...


class ControllerGateway(Protocol):
    """Stage four architecture only. No implementation is provided."""

    def dispatch(self, chunk: ActionChunk, report: GuardReport) -> None: ...


class FeedbackReplanner(Protocol):
    """Stages four and five architecture only. No implementation is provided."""

    def replan(self, task: str, report: GuardReport) -> ActionChunk: ...
