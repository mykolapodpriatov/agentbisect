"""An external capture must behave like a native one during bisect."""

from pathlib import Path

import pytest

from agentbisect.adapter import CaptureAdapter, RunnerAdapter
from agentbisect.agent import ToolProvider
from agentbisect.agent.fake import FakeAgent
from agentbisect.bundle import BUNDLE_FILENAME, load_bundle, save_bundle
from agentbisect.driver import make_verdict_fn, run_bisection
from agentbisect.mock_tools import DivergenceError
from agentbisect.oracle import AssertionOracle
from agentbisect.report import render_markdown
from agentbisect.types import AgentConfig, Candidate, ToolStep, Trace, Verdict


def revision(i: int, prompt: str) -> Candidate:
    config = AgentConfig(
        system_prompt=prompt,
        model="offline",
        params={
            "program": [{"tool": "kb"}, {"llm": "checking"}, {"tool": "kb"}],
            "final": "refund={prompt_has:refund}",
        },
    )
    return Candidate(axis="prompts", ref=f"prompt-{i}", order=i, config=config)


def test_saved_capture_bisects_without_live_tools(tmp_path: Path) -> None:
    candidates = [revision(0, "refund policy"), revision(1, "policy"), revision(2, "help")]
    replies = iter(["first", "second"])
    runner = RunnerAdapter(FakeAgent(), lambda name, args: next(replies))
    adapter: CaptureAdapter = runner
    baseline = adapter.capture(candidates[0])
    assert baseline.label == "prompt-0"
    assert [step.output for step in baseline.trace.tool_steps()] == ["first", "second"]
    path = save_bundle(baseline, tmp_path / "first")
    restored = load_bundle(path)
    other = save_bundle(restored, tmp_path / "again")
    assert (other / BUNDLE_FILENAME).read_bytes() == (path / BUNDLE_FILENAME).read_bytes()

    # The executor is exhausted. Another tool execution would raise StopIteration.
    oracle = AssertionOracle(lambda trace, _: trace.final_output == "refund=yes")
    report = render_markdown(run_bisection(runner, restored, candidates, oracle))
    assert "First bad change: `prompt-1`" in report
    assert "Last good: `prompt-0`" in report


class WrongResult:
    def run(self, config: AgentConfig, tools: ToolProvider) -> Trace:
        result = tools.call("kb", {})
        result["policy"] = "invented"
        return Trace(steps=(ToolStep(index=0, tool="kb", output=result),))


def test_fabricated_output_never_reaches_the_oracle() -> None:
    candidate = revision(0, "refund")
    baseline = RunnerAdapter(FakeAgent(), lambda *_: {"policy": "real"}).capture(candidate)
    runner = RunnerAdapter(WrongResult(), lambda *_: {"policy": "real"})
    with pytest.raises(DivergenceError):
        runner.capture(candidate)
    oracle = AssertionOracle(lambda *_: pytest.fail("judged an invented tool result"))
    assert make_verdict_fn(runner, baseline, oracle)(candidate) == Verdict.SKIP


@pytest.mark.parametrize("fault", ["omitted", "extra", "wrong_type"])
def test_capture_requires_one_matching_receipt_per_call(fault: str) -> None:
    class Incomplete:
        def run(self, config: AgentConfig, tools: ToolProvider) -> Trace:
            if fault != "extra":
                tools.call("kb", {})
            if fault == "omitted":
                return Trace()
            output = "1.5" if fault == "wrong_type" else 1.5
            return Trace(steps=(ToolStep(index=0, tool="kb", output=output),))

    with pytest.raises(DivergenceError):
        RunnerAdapter(Incomplete(), lambda *_: 1.5).capture(revision(0, "refund"))
