from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import SummaryScore


def _score_with_answers(answers):
    outputs = iter(
        [
            {"keyphrases": ["Paris", "1985"]},
            {"questions": ["Did the museum open in Paris?", "Did it open in 1985?"]},
            {"answers": answers},
        ]
    )

    def generate(prompt, response_model):
        return response_model.model_validate(next(outputs))

    llm = Mock(spec=InstructorBaseRagasLLM)
    llm.agenerate.side_effect = generate
    metric = SummaryScore(llm=llm, length_penalty=False)
    return metric.score(
        reference_contexts=["The museum opened in Paris in 1985."],
        response="The museum opened in Paris.",
    ).value


@pytest.mark.parametrize("invalid_answer", ["yes", "2", ""])
def test_summary_score_rejects_non_binary_answers(invalid_answer):
    with pytest.raises(ValidationError) as exc_info:
        _score_with_answers(["1", invalid_answer])

    assert exc_info.value.errors()[0]["loc"] == ("answers", 1)


def test_summary_score_counts_binary_answers():
    assert _score_with_answers(["1", "0"]) == 0.5
