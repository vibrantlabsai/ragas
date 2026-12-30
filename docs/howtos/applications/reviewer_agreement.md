# Check reviewer agreement before aligning a judge

If reviewers disagree about what counts as a correct answer, tuning a judge to
one reviewer can hide an ambiguous rubric. Have two reviewers label the same
frozen sample independently. Keep the question, response, supporting context
and rubric version identical for each case ID.

## Measure how much of the sample was reviewed

This offline example uses `ExactMatch` for nominal labels. Replace the two lists
with rows from your exports. An explicit `unsure` is a valid label here. A
missing row means the reviewer has yet to label that case. Decide how to treat
abstentions before collecting labels.

```python
from collections import Counter

from ragas.metrics.collections import ExactMatch


def compare_reviews(case_ids, left_rows, right_rows):
    cases = set(case_ids)
    if not cases or len(cases) != len(case_ids):
        raise ValueError("Supply a nonempty sample of unique case IDs")

    def index(rows):
        labels = {}
        for case, label in rows:
            if case not in cases or case in labels:
                raise ValueError(f"Unknown or duplicate case ID {case}")
            if label not in {"pass", "fail", "unsure"}:
                raise ValueError(f"Invalid label for {case}")
            labels[case] = label
        return labels

    left, right = index(left_rows), index(right_rows)
    paired = [c for c in case_ids if c in left and c in right]
    n = len(paired)
    metric = ExactMatch()
    disagreements = [
        c
        for c in paired
        if metric.score(reference=left[c], response=right[c]).value == 0
    ]
    agreed = n - len(disagreements)
    a = Counter(left[c] for c in paired)
    b = Counter(right[c] for c in paired)
    expected = sum(a[label] * b[label] for label in a)
    denominator = n * n - expected
    return {
        "paired": n,
        "coverage": n / len(case_ids),
        "missing_left": [c for c in case_ids if c not in left],
        "missing_right": [c for c in case_ids if c not in right],
        "disagreements": disagreements,
        "agreement": agreed / n if n else None,
        "kappa": (n * agreed - expected) / denominator if denominator else None,
    }


report = compare_reviews(
    ["a", "b", "c", "d", "e"],
    [("a", "pass"), ("b", "fail"), ("c", "unsure"), ("d", "pass"), ("e", "fail")],
    [("d", "fail"), ("c", "unsure"), ("a", "pass"), ("b", "fail")],
)
assert report["coverage"] == 0.8
assert report["missing_right"] == ["e"]
assert report["disagreements"] == ["d"]
assert report["agreement"] == 0.75
assert report["kappa"] == 7 / 11
```

## Read the results

Both reviewers labeled four of five cases. They agreed on three of those four,
including the shared abstention on **c**. The missing label on **e** reduces
coverage. Check whether difficult examples are disproportionately absent before
interpreting the agreement rate.

Cohen's kappa adjusts the observed agreement for the agreement expected from
the two label distributions. In this sample the expected fraction is
`(2×1 + 1×2 + 1×1) / 16 = 5/16`, so kappa is `(12 − 5) / (16 − 5) = 7/11`.
With no paired rows, both agreement measures are undefined. If both reviewers
give every paired case the same single label, raw agreement is 1 and kappa is
undefined. The example returns `None` for undefined values.

## Prepare references for judge alignment

1. Recover the missing review for **e**. Ask both reviewers which evidence drove
   their different labels on **d**. Record the resolution and rubric version.
2. Inspect **c** even though the labels agree. A shared abstention still needs
   adjudication before it can serve as a binary target.
3. Preserve the original labels. Store the adjudicated target separately and
   reserve a fresh sample for testing changes to the rubric or judge.

Continue with [aligning an LLM as a judge](align-llm-as-judge.md) once you have
reviewed reference labels.
