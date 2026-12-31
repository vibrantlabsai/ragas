# Keep related cases together in a time-based split

Suppose you tune a retrieval prompt on support tickets and later evaluate it on
new tickets. A reopened ticket or a paraphrase of its question can put almost
the same example on both sides of a random split. A date cutoff alone still
leaks information if the ticket spans that cutoff.

This guide measures performance on **new case families**. Assign each example
a stable family ID before splitting. For example, use a common ticket ID for a
conversation and all of its paraphrases. Record the date the **complete labeled
example became available**, including any later corrections. Use one time zone.

## Split the source records before creating datasets

Freeze a cutoff. Use families wholly before it for development and families
wholly on or after it for evaluation. Set aside every family that straddles the
cutoff. Keep example IDs alongside each dataset so you can reproduce the split.

```python
from collections import defaultdict
from datetime import date

from ragas import EvaluationDataset


def split_cases(rows, cutoff):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        key, family = row["id"], row["family"]
        if not key.strip() or key in seen or not family.strip():
            raise ValueError("Expected unique example IDs and nonempty families")
        seen.add(key)
        groups[family].append(row)

    buckets = {"dev": [], "eval": [], "held_out": []}
    for group in groups.values():
        days = [date.fromisoformat(row["available"]) for row in group]
        if max(days) < cutoff:
            bucket = "dev"
        elif min(days) >= cutoff:
            bucket = "eval"
        else:
            bucket = "held_out"
        buckets[bucket].extend(group)

    for group in buckets.values():
        group.sort(key=lambda row: row["id"])
    return buckets


def dataset(rows):
    if not rows:
        raise ValueError("No usable rows in this split")
    return EvaluationDataset.from_list(
        [{"user_input": row["question"], "reference": row["answer"]} for row in rows]
    )


rows = [
    {
        "id": "a",
        "family": "1",
        "available": "2025-01-02",
        "question": "ETA?",
        "answer": "Friday",
    },
    {
        "id": "b",
        "family": "2",
        "available": "2025-01-03",
        "question": "Sent?",
        "answer": "Yes",
    },
    {
        "id": "c",
        "family": "2",
        "available": "2025-02-05",
        "question": "Shipped?",
        "answer": "Yes",
    },
    {
        "id": "d",
        "family": "3",
        "available": "2025-02-01",
        "question": "Size?",
        "answer": "Small",
    },
]
parts = split_cases(rows, date(2025, 2, 1))
manifest = {name: [r["id"] for r in group] for name, group in parts.items()}
assert manifest == {"dev": ["a"], "eval": ["d"], "held_out": ["b", "c"]}
dev = dataset(parts["dev"])
evaluation = dataset(parts["eval"])
assert len(dev) == len(evaluation) == 1
```

## Interpret the excluded rows

Half the rows in this toy dataset come from a family that crosses the cutoff.
Report that count and the number of families in each bucket. Long-running cases
can be harder than new ones. If repeat cases matter, measure them separately
under an explicit policy about what history is available.

Save the manifest, cutoff and input snapshot together. A late annotation can
move a family across the boundary on a later run. Freeze evaluation references
before tuning, and keep their answer text out of demonstrations and retrieval
indexes. This split cannot detect duplicate questions under unrelated IDs.

See [Evaluation Dataset](../../concepts/components/eval_dataset.md) for adding
responses and retrieved contexts before scoring.
