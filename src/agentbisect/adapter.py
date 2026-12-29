"""Capture an external runner by candidate and replay it with the usual driver."""

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Protocol

from .agent import AgentRunner, ToolProvider
from .capture import capture
from .mock_tools import DivergenceError, RecordingToolProvider
from .types import AgentConfig, Candidate, RunBundle, ToolStep, Trace


class CaptureAdapter(Protocol):
    """Produce a standard bundle for one candidate."""

    def capture(self, candidate: Candidate) -> RunBundle: ...


class _ObservedTools:
    def __init__(self, tools: ToolProvider) -> None:
        self.provider = RecordingToolProvider(tools.call)

    def call(self, tool: str, args: dict[str, Any]) -> Any:
        # A runner can edit nested arguments or the returned object in place.
        # Keep the receipt independent of those edits.
        return deepcopy(self.provider.call(tool, deepcopy(args)))


def _receipt(step: ToolStep) -> str:
    # Provider indices count calls. Trace indices also count intervening LLM turns.
    return json.dumps(step.model_dump(mode="json", exclude={"index"}), sort_keys=True)


@dataclass(frozen=True)
class RunnerAdapter:
    """Use the executor only for capture. Replay receives the driver's mock tools."""

    runner: AgentRunner
    executor: Callable[[str, dict[str, Any]], Any]

    def capture(self, candidate: Candidate) -> RunBundle:
        return capture(self, candidate.config, self.executor, label=candidate.ref)

    def run(self, config: AgentConfig, tools: ToolProvider) -> Trace:
        observed = _ObservedTools(tools)
        trace = self.runner.run(config, observed)
        for actual, claimed in zip_longest(observed.provider.records, trace.tool_steps()):
            if actual is None or claimed is None or _receipt(actual) != _receipt(claimed):
                # Abort capture, or let replay turn this into SKIP before judging.
                mismatch = actual if actual is not None else claimed
                assert mismatch is not None
                raise DivergenceError(mismatch.tool, mismatch.args)
        return trace
