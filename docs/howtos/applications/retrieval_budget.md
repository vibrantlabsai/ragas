# Compare retrieval cutoffs under a context budget

A retriever may return the right evidence at rank three even when the prompt only fits the first two chunks. Measure [ID-based context recall](../../concepts/metrics/available_metrics/context_recall.md) on the chunks that reach the model. Use the same questions and ranked results for every setting.

This offline example reserves space for the instructions, question and answer first. The remaining budget applies to context. The token counts are synthetic. In a real run, measure the rendered chunks, including separators, with the generation model's tokenizer. Use a common ID namespace for the references and the retrieval index.

```python
from statistics import mean

from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.metrics._context_recall import IDBasedContextRecall

rows = EvaluationDataset.from_list(
    [
        {
            "user_input": "Which stops changed?",
            "retrieved_context_ids": ["map", "update", "schedule"],
            "reference_context_ids": ["map", "schedule"],
        },
        {
            "user_input": "When does the train leave?",
            "retrieved_context_ids": ["update", "schedule"],
            "reference_context_ids": ["schedule"],
        },
    ]
)
tokens = {"map": 40, "update": 30, "schedule": 40}
metric = IDBasedContextRecall()


def evaluate(rows, k, budget):
    if not rows or k < 1 or budget < 0:
        raise ValueError("Provide rows, a positive cutoff and a non-negative budget")
    scores, costs = [], []
    for row in rows:
        if not row.reference_context_ids or row.retrieved_context_ids is None:
            raise ValueError("Each question needs reference IDs and a retrieval list")
        kept = []
        used = 0
        for chunk in row.retrieved_context_ids[:k]:
            size = tokens[chunk]
            if used + size > budget:
                break
            kept.append(chunk)
            used += size
        sample = SingleTurnSample(
            retrieved_context_ids=kept,
            reference_context_ids=row.reference_context_ids,
        )
        scores.append(metric.single_turn_score(sample))
        costs.append(used)
    return mean(scores), mean(costs)


for k, budget in [(1, 80), (2, 80), (3, 80), (3, 110)]:
    recall, cost = evaluate(rows, k, budget)
    print(k, budget, recall, cost)
```

| Cutoff | Token budget | Mean recall | Mean tokens used |
| --- | --- | --- | --- |
| 1 | 80 | 0.25 | 35 |
| 2 | 80 | 0.75 | 70 |
| 3 | 80 | 0.75 | 70 |
| 3 | 110 | 1.00 | 90 |

At 80 tokens, the third chunk for the first question would cost 110 tokens in total. Raising the cutoff alone has no effect. Raising the budget to 110 recovers the missing evidence at an average cost of 20 extra tokens per question.

The packing policy takes a prefix of whole chunks and stops at the first overflow. Replace that loop if your application skips oversized chunks or reranks after retrieval. Each question has equal weight. Empty retrievals contribute zero recall, and missing references require annotation before scoring. Check answer quality separately since including an ID does not guarantee the model used its contents.
