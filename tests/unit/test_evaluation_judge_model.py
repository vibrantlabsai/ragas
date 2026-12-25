"""Served-model recording on EvaluationResult (vibrantlabsai/ragas#3222).

Runs `evaluate()` fully offline against a mock OpenAI transport and checks
the served snapshot lands on the result and in `to_pandas()` — the exact
repro from the issue, plus the case where the provider moves the alias to a
new snapshot mid-run.
"""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from ragas import aevaluate, evaluate
from ragas.callbacks import ChainRun
from ragas.dataset_schema import EvaluationDataset, EvaluationResult
from ragas.llms import llm_factory
from ragas.metrics import AspectCritic


def _mock_openai_client(snapshot=None, snapshots=None):
    """OpenAI client whose transport serves `snapshot`, or cycles `snapshots`."""
    state = {"n": 0}

    def handler(request):
        if snapshots is not None:
            model = snapshots[state["n"] % len(snapshots)]
        else:
            model = snapshot
        state["n"] += 1
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"reason": "ok", "verdict": 1}),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    return OpenAI(
        api_key="sk-test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _dataset(n_rows=1):
    return EvaluationDataset.from_list(
        [{"user_input": "hi", "response": "hello"} for _ in range(n_rows)]
    )


def _result(judge_models):
    # EvaluationResult needs at least one root trace (see parse_run_traces).
    root = ChainRun(
        run_id="root",
        parent_run_id=None,
        name="ragas evaluation",
        inputs={},
        metadata={},
    )
    return EvaluationResult(
        scores=[{"polite": 1}],
        dataset=_dataset(),
        binary_columns=["polite"],
        ragas_traces={"root": root},
        judge_models=judge_models,
    )


def test_to_pandas_adds_judge_model_column():
    result = _result(["gpt-4o-mini-2024-07-18"])

    df = result.to_pandas()

    assert df["judge_model"].tolist() == ["gpt-4o-mini-2024-07-18"]


def test_to_pandas_omits_judge_model_column_when_unknown():
    result = _result([])

    df = result.to_pandas()

    assert "judge_model" not in df.columns


def test_to_pandas_joins_multiple_judge_models():
    result = _result(["gpt-4o-mini-2024-07-18", "gpt-4o-mini-2026-11-01"])

    df = result.to_pandas()

    assert df["judge_model"].tolist() == [
        "gpt-4o-mini-2024-07-18, gpt-4o-mini-2026-11-01"
    ]


@pytest.mark.parametrize(
    "snapshot",
    ["gpt-4o-mini-2024-07-18", "gpt-4o-mini-2026-11-01"],
)
def test_evaluate_records_served_snapshot(snapshot):
    llm = llm_factory("gpt-4o-mini", client=_mock_openai_client(snapshot))

    with pytest.warns(DeprecationWarning):
        result = evaluate(
            _dataset(),
            metrics=[AspectCritic(name="polite", definition="Is it polite?")],
            llm=llm,
            show_progress=False,
        )

    assert result.scores == [{"polite": 1}]
    assert result.judge_models == [snapshot]
    dump = json.dumps(result.to_pandas().to_dict(), default=str)
    assert snapshot in dump


def test_to_pandas_keeps_metric_named_judge_model():
    result = _result(["snapshot-A"])
    result.scores = [{"judge_model": 1}]

    df = result.to_pandas()

    assert df["judge_model"].tolist() == [1]
    assert result.judge_models == ["snapshot-A"]


def test_evaluate_reused_llm_reports_only_this_runs_snapshot():
    llm = llm_factory(
        "gpt-4o-mini",
        client=_mock_openai_client(snapshots=["snapshot-A", "snapshot-B"]),
    )

    with pytest.warns(DeprecationWarning):
        first = evaluate(
            _dataset(),
            metrics=[AspectCritic(name="polite", definition="Is it polite?")],
            llm=llm,
            show_progress=False,
        )
        second = evaluate(
            _dataset(),
            metrics=[AspectCritic(name="polite", definition="Is it polite?")],
            llm=llm,
            show_progress=False,
        )

    assert first.judge_models == ["snapshot-A"]
    assert second.judge_models == ["snapshot-B"]


def test_evaluate_records_both_snapshots_when_alias_moves_mid_run():
    llm = llm_factory(
        "gpt-4o-mini",
        client=_mock_openai_client(
            snapshots=["gpt-4o-mini-2024-07-18", "gpt-4o-mini-2026-11-01"]
        ),
    )

    with pytest.warns(DeprecationWarning):
        result = evaluate(
            _dataset(n_rows=2),
            metrics=[AspectCritic(name="polite", definition="Is it polite?")],
            llm=llm,
            show_progress=False,
        )

    assert result.judge_models == [
        "gpt-4o-mini-2024-07-18",
        "gpt-4o-mini-2026-11-01",
    ]
    assert (
        result.to_pandas()["judge_model"].tolist()
        == ["gpt-4o-mini-2024-07-18, gpt-4o-mini-2026-11-01"] * 2
    )


    def test_aevaluate_overlapping_runs_sharing_llm_report_only_own_snapshot():
    # ZrsMaaa's repro on #3232: hold A's response until B finishes; A must
    # not report B's snapshot. The mock handler must be async: httpx calls
    # it inline, so a blocking wait would stall the event loop B needs.
    async def run_both():
        release_a = asyncio.Event()
        a_started = asyncio.Event()
        state = {"n": 0}

        async def handler(request):
            state["n"] += 1
            if state["n"] == 1:
                a_started.set()
                await release_a.wait()
                model = "snapshot-A"
            else:
                model = "snapshot-B"
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"reason": "ok", "verdict": 1}),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

        client = AsyncOpenAI(
            api_key="sk-test",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        llm = llm_factory("gpt-4o-mini", client=client)

        task_a = asyncio.create_task(
            aevaluate(
                _dataset(),
                metrics=[AspectCritic(name="polite", definition="Is it polite?")],
                llm=llm,
                show_progress=False,
            )
        )
        try:
            await asyncio.wait_for(a_started.wait(), timeout=10)
            second = await aevaluate(
                _dataset(),
                metrics=[AspectCritic(name="polite", definition="Is it polite?")],
                llm=llm,
                show_progress=False,
            )
        finally:
            release_a.set()
        first = await task_a
        return first, second

    with pytest.warns(DeprecationWarning):
        first, second = asyncio.run(run_both())

    assert first.judge_models == ["snapshot-A"]
    assert second.judge_models == ["snapshot-B"]
