"""evaluate()/aevaluate() must not mutate the metric objects the caller passes in.

Regression tests for #2227: ``evaluate`` used to write the llm onto the
caller's metric and reset it to ``None`` when it finished, so two overlapping
calls sharing one metric instance made the slower one fail with NaN scores.
"""

from __future__ import annotations

import json
import threading

import pytest
from langchain_core.outputs import Generation, LLMResult

from ragas import EvaluationDataset, evaluate
from ragas.llms.base import BaseRagasLLM
from ragas.metrics import Faithfulness

_DATASET = [
    {
        "user_input": "Where is Paris?",
        "response": "Paris is in France.",
        "retrieved_contexts": ["Paris is in France."],
    }
]


class _ScriptedLLM(BaseRagasLLM):
    """Answers the two Faithfulness prompts, optionally hooking the first call."""

    def __init__(self, on_first_call=None, before_verdicts=None):
        super().__init__()
        self._on_first_call = on_first_call
        self._before_verdicts = before_verdicts
        self._first_call_done = False

    def generate_text(self, *args, **kwargs):  # pragma: no cover - async only
        raise NotImplementedError

    def is_finished(self, response: LLMResult) -> bool:
        return True

    async def agenerate_text(
        self, prompt, n=1, temperature=0.01, stop=None, callbacks=None
    ) -> LLMResult:
        if "verdict" in prompt.to_string().lower():
            if self._before_verdicts is not None:
                self._before_verdicts()
            out = {
                "statements": [
                    {"statement": "Paris is in France.", "reason": "r", "verdict": 1}
                ]
            }
        else:
            out = {"statements": ["Paris is in France."]}
            if self._on_first_call is not None and not self._first_call_done:
                self._first_call_done = True
                self._on_first_call()
        return LLMResult(generations=[[Generation(text=json.dumps(out))]])


def _run(metric, llm) -> list[dict]:
    result = evaluate(
        EvaluationDataset.from_list(_DATASET),
        [metric],
        llm=llm,
        show_progress=False,
        raise_exceptions=False,
        allow_nest_asyncio=False,
    )
    return result.scores


def test_evaluate_leaves_callers_metric_untouched():
    metric = Faithfulness()
    assert metric.llm is None

    scores = _run(metric, _ScriptedLLM())

    assert scores == [{"faithfulness": 1.0}]
    assert metric.llm is None


def test_evaluate_does_not_replace_an_llm_the_caller_set():
    own_llm = _ScriptedLLM()
    metric = Faithfulness(llm=own_llm)

    scores = _run(metric, _ScriptedLLM())

    assert scores == [{"faithfulness": 1.0}]
    assert metric.llm is own_llm


def test_overlapping_evaluate_calls_can_share_a_metric():
    shared = Faithfulness()
    first_done = threading.Event()
    second_started = threading.Event()
    results: dict[str, list[dict]] = {}
    errors: list[BaseException] = []

    def run_second():
        try:
            # Its judge only answers after the first evaluate() has returned.
            llm = _ScriptedLLM(before_verdicts=lambda: first_done.wait(timeout=20))
            second_started.set()
            results["second"] = _run(shared, llm)
        except BaseException as e:  # pragma: no cover - surfaced below
            errors.append(e)

    second = threading.Thread(target=run_second)

    def start_second():
        second.start()
        assert second_started.wait(timeout=20)

    results["first"] = _run(shared, _ScriptedLLM(on_first_call=start_second))
    first_done.set()
    second.join(timeout=30)

    assert not errors
    assert results["first"] == [{"faithfulness": 1.0}]
    assert results["second"] == [{"faithfulness": 1.0}]
    assert shared.llm is None


@pytest.mark.asyncio
async def test_aevaluate_leaves_callers_metric_untouched():
    from ragas import aevaluate

    metric = Faithfulness()

    with pytest.warns(DeprecationWarning):
        result = await aevaluate(
            EvaluationDataset.from_list(_DATASET),
            [metric],
            llm=_ScriptedLLM(),
            show_progress=False,
            raise_exceptions=False,
        )

    assert result.scores == [{"faithfulness": 1.0}]
    assert metric.llm is None
