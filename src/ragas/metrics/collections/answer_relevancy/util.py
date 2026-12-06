"""Answer Relevancy prompt classes and models."""

from pydantic import BaseModel, Field

from ragas.prompt.metrics.base_prompt import BasePrompt


class AnswerRelevanceInput(BaseModel):
    """Input model for answer relevance evaluation."""

    response: str = Field(
        ..., description="The response/answer to generate questions from"
    )


class AnswerRelevanceOutput(BaseModel):
    """Structured output for answer relevance question generation."""

    question: str = Field(
        ..., description="Question that can be answered from the response"
    )
    noncommittal: int = Field(
        ...,
        description="1 if the response gives no substantive answer, 0 otherwise",
    )


class AnswerRelevancePrompt(BasePrompt[AnswerRelevanceInput, AnswerRelevanceOutput]):
    """Answer relevance evaluation prompt with structured input/output."""

    input_model = AnswerRelevanceInput
    output_model = AnswerRelevanceOutput

    instruction = """Generate a question that can be answered by the substantive information in the response.
Give noncommittal as 1 only if the response gives no substantive answer (for example, it is entirely evasive, vague, or ambiguous).
If the response substantively answers one part and abstains on another, give noncommittal as 0 and generate a question about the part it answers.
Examples of noncommittal answers: "I don't know", "I'm not sure", "It depends"."""

    examples = [
        (
            AnswerRelevanceInput(response="Albert Einstein was born in Germany."),
            AnswerRelevanceOutput(
                question="Where was Albert Einstein born?",
                noncommittal=0,
            ),
        ),
        (
            AnswerRelevanceInput(
                response="The capital of France is Paris, a city known for its architecture and culture."
            ),
            AnswerRelevanceOutput(
                question="What is the capital of France?",
                noncommittal=0,
            ),
        ),
        (
            AnswerRelevanceInput(
                response="The library closes at 6 p.m. I don't know whether it is open on public holidays."
            ),
            AnswerRelevanceOutput(
                question="What time does the library close?",
                noncommittal=0,
            ),
        ),
        (
            AnswerRelevanceInput(
                response="I don't know about the groundbreaking feature of the smartphone invented in 2023 as I am unaware of information beyond 2022."
            ),
            AnswerRelevanceOutput(
                question="What was the groundbreaking feature of the smartphone invented in 2023?",
                noncommittal=1,
            ),
        ),
    ]
