# cetra

[cetra](https://cetra.sh) is an open-source LLM observability and evaluation platform that runs as one binary, self-hosted or on cetra Cloud, and ingests OpenTelemetry traces over OTLP.

This tutorial traces the evaluator LLM calls of a Ragas metric in cetra and sends each metric result to cetra as a score on the trace. Ragas writes no spans of its own: the cetra SDK instruments the OpenAI client that the metric's judge uses.

## Setting Up cetra

Install the cetra SDK with its OpenAI instrumentation, and Ragas:

```bash
pip install "cetra-sdk[openai]" ragas
```

Create an `sk-cetra-...` API key in your cetra project and set the following environment variables (refer to the [cetra documentation](https://cetra.sh/docs/integrations/ragas/) for more details):

```bash
export CETRA_API_KEY=<your-api-key>
export CETRA_BASE_URL=http://localhost:8080  # Only when self-hosting
export OPENAI_API_KEY=<your-openai-api-key>
```

## Tracing ragas metrics

Call `cetra.init` before creating the client, and score inside a span so the score has a trace to attach to:

```python
import asyncio

import cetra
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric

cetra.init(instrument=["openai"])

metric = DiscreteMetric(
    name="correctness",
    prompt="Is {response} right for {question}?",
    allowed_values=["pass", "fail"],
)


async def main() -> None:
    question = "What is the capital of France?"
    response = "Paris."
    async with cetra.span("ragas", input={"question": question, "response": response}):
        result = await metric.ascore(
            llm=llm_factory("gpt-4o-mini", client=AsyncOpenAI()),
            question=question,
            response=response,
        )
        cetra.score(
            trace_id=cetra.current_trace_id(),
            name=metric.name,
            value=result.value,
            reason=result.reason,
        )


asyncio.run(main())
cetra.flush()
```

In cetra, the trace of the `ragas` span holds the judge's model call as an `llm` span, with the model, the token counts and the cost. The trace also gets a `correctness` score with the judge's value (`pass` or `fail`) and its reasoning. A numeric Ragas metric gives a numeric score the same way.
