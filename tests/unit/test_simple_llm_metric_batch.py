import pytest

from ragas.metrics import DiscreteMetric


class Judge:
    def __init__(self, verdict: str):
        self.verdict = verdict

    def generate(self, prompt, response_model):
        return response_model(value=self.verdict, reason=prompt)

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, ["pass", "fail", "pass"]),
        ({"llm": Judge("fail")}, ["fail", "fail", "fail"]),
    ],
    ids=["per-input", "batch-override"],
)
async def test_batch_score_llm_selection(use_async, kwargs, expected):
    metric = DiscreteMetric(name="quality", prompt="Evaluate {response}")
    inputs = [
        {"response": "A", "llm": Judge("pass")},
        {"response": "B", "llm": Judge("fail")},
        {"response": "C"},
    ]
    original = [row.copy() for row in inputs]

    if use_async:
        results = await metric.abatch_score(inputs, **kwargs)
    else:
        results = metric.batch_score(inputs, **kwargs)

    assert [result.value for result in results] == expected
    assert inputs == original
