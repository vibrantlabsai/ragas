# Judge Agreement

`JudgeAgreement` measures how closely the categorical labels from an LLM judge match reference labels for the same items. The reference labels can come from human reviewers or from a second judge. The metric is deterministic and does not make any LLM calls; both sets of labels are inputs.

The metric returns Cohen's kappa as its value. Kappa corrects observed agreement for the agreement expected from the two raters' label frequencies:

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

where $p_o$ is the fraction of items assigned the same label by both raters and $p_e$ is the expected agreement from their marginal label distributions.

- `1.0` means perfect agreement.
- `0.0` means agreement equal to the chance baseline implied by the label frequencies.
- A negative value means the raters agree less than that baseline.

## Example

```python
from ragas.metrics.collections import JudgeAgreement

metric = JudgeAgreement()

result = await metric.ascore(
    judge_labels=["pass", "pass", "fail", "fail"],
    reference_labels=["pass", "fail", "fail", "fail"],
)
print(f"Cohen's kappa: {result.value}")
print(f"Observed agreement: {metric.last_result.observed_agreement}")
```

Output:

```text
Cohen's kappa: 0.5
Observed agreement: 0.75
```

!!! note "Synchronous Usage"
    You can use the `.score()` method instead of `.ascore()` in synchronous code:

    ```python
    result = metric.score(
        judge_labels=["pass", "pass", "fail", "fail"],
        reference_labels=["pass", "fail", "fail", "fail"],
    )
    ```

## Worked calculation

Suppose the judge and reference labels for ten items are:

| Rater | Labels |
| --- | --- |
| Judge | pass, pass, pass, pass, fail, fail, fail, fail, pass, pass |
| Reference | pass, pass, pass, pass, pass, fail, fail, fail, fail, fail |

The raters agree on seven items, so $p_o = 0.7$. The judge labels 60% of the items `pass` and 40% `fail`, while the reference labels each category 50% of the time. Therefore:

$$
p_e = (0.6 \times 0.5) + (0.4 \times 0.5) = 0.5
$$

$$
\kappa = \frac{0.7 - 0.5}{1 - 0.5} = 0.4
$$

The structured result is available through `metric.last_result` after scoring. It includes observed agreement, expected agreement, the number of items, and agreement for each label. For a label, agreement for that label is the fraction of items labelled with that category by either rater for which both raters used the category. In the worked example, it is `4/7` for `pass` and `3/6 = 1/2` for `fail`.

You can also call the underlying calculation directly:

```python
from ragas.metrics.collections.judge_agreement import compute_judge_agreement

agreement = compute_judge_agreement(judge_labels, reference_labels)
print(agreement.kappa)
print(agreement.per_label_agreement)
```

## Input requirements and edge cases

The two label sequences must:

- contain labels for the same items, in the same order;
- have the same length, and that length is not zero;
- contain hashable labels and no missing values (`None`, `NaN`, `pd.NA`, or `NaT`).

Lists and tuples are the expected inputs; other ordered iterables of labels, such as NumPy arrays and pandas Series, are also accepted. Unordered containers such as sets are not accepted, because the labels are paired by position.

Labels can be strings, numbers, booleans, or other hashable categorical values. This metric implements the unweighted form of Cohen's kappa for nominal categories; it does not treat nearby numeric scores as partial agreement.

When both raters use one identical label for every item, agreement expected by chance is 1 and Cohen's kappa is mathematically undefined. `JudgeAgreement` uses the disclosed convention of returning `1.0` for that case because observed agreement is perfect.
