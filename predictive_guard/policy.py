"""Local OpenPI inference adapter; imports its official client on connection."""

from typing import Any, Mapping

import numpy as np

from .types import ActionChunk, ActionSpec


class OpenPIPolicy:
    def __init__(self, client: Any, spec: ActionSpec, name: str = "pi05") -> None:
        self.client = client
        self.spec = spec
        self.name = name

    @classmethod
    def connect(cls, spec: ActionSpec, host: str = "127.0.0.1", port: int = 8000) -> "OpenPIPolicy":
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("only a local OpenPI server is supported")
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        return cls(WebsocketClientPolicy(host=host, port=port), spec)

    def propose(self, observation: Mapping[str, Any], *, observation_time: float) -> ActionChunk:
        response = self.client.infer(dict(observation))
        if "actions" not in response:
            raise ValueError("OpenPI returned no action chunk")
        return ActionChunk(
            np.asarray(response["actions"]), self.spec, observation_time, self.name,
            {"timing": response.get("policy_timing", {}), "source": "local_openpi"},
        )
