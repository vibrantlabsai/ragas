from types import SimpleNamespace

import pytest

from ragas.metrics._string import ExactMatch


@pytest.mark.parametrize(
    "original", [{}, {"question": "logged query", "ground_truth": "logged value"}]
)
def test_evaluation_does_not_publish_reference_in_run_outputs(original):
    pytest.importorskip("langchain.chains.base")
    from ragas.integrations.langchain import EvaluatorChain

    outputs = {"answer": "seven", **original}
    run = SimpleNamespace(outputs=outputs.copy())
    example = SimpleNamespace(
        inputs={"question": "count?"}, outputs={"ground_truth": "seven"}
    )
    chain = EvaluatorChain(metric=ExactMatch())

    assert chain.evaluate_run(run, example).score == 1.0
    assert run.outputs == outputs
    example.outputs["ground_truth"] = "eight"
    assert chain.evaluate_run(run, example).score == 0.0
    assert run.outputs == outputs
