import pytest
from pydantic import BaseModel

from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics._instance_specific_rubrics import InstanceRubrics, ScoreFeedback


class _CapturingLLM(InstructorBaseRagasLLM):
    is_async = True

    def __init__(self):
        self.prompts = []

    def generate(self, prompt: str, response_model: type[BaseModel]):
        self.prompts.append(prompt)
        return ScoreFeedback(feedback="ok", score=5)

    async def agenerate(self, prompt: str, response_model: type[BaseModel]):
        self.prompts.append(prompt)
        return ScoreFeedback(feedback="ok", score=5)


@pytest.mark.asyncio
async def test_instance_rubrics_none_user_input_with_contexts():
    llm = _CapturingLLM()
    metric = InstanceRubrics(llm=llm)
    await metric._ascore(
        row={
            "user_input": None,
            "retrieved_contexts": ["ctx-1", "ctx-2"],
            "response": "some response",
            "reference": None,
            "rubrics": {"score1_description": "bad", "score5_description": "great"},
        },
        callbacks=[],
    )
    assert len(llm.prompts) == 1
    assert "None answer using context:" not in llm.prompts[0]
    assert "answer using context: ctx-1" in llm.prompts[0]
    assert "ctx-2" in llm.prompts[0]


@pytest.mark.asyncio
async def test_instance_rubrics_user_input_with_contexts():
    llm = _CapturingLLM()
    metric = InstanceRubrics(llm=llm)
    await metric._ascore(
        row={
            "user_input": "What is it?",
            "retrieved_contexts": ["ctx-1"],
            "response": "some response",
            "reference": None,
            "rubrics": {"score1_description": "bad", "score5_description": "great"},
        },
        callbacks=[],
    )
    assert len(llm.prompts) == 1
    assert "What is it? answer using context: ctx-1" in llm.prompts[0]
