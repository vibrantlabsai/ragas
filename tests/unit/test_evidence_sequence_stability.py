import pytest

from ragas.metrics.collections import EvidenceSequenceStability

REFERENCE = [("甲", "待核实"), ("乙", "放行"), ("丙", "放行"), ("丁", "拒绝")]


def test_separates_temporary_disruption_from_final_decision():
    result = EvidenceSequenceStability().score(
        reference=REFERENCE,
        baseline=REFERENCE,
        reordered=[("乙", "拒绝"), ("甲", "待核实"), ("丙", "放行"), ("丁", "拒绝")],
        with_distractors=[
            ("甲", "待核实"),
            ("乙", "放行"),
            ("噪声", "拒绝"),
            ("丙", "拒绝"),
            ("丁", "拒绝"),
        ],
    )
    assert result.value == 1
    details = result.traces["output"]
    assert details["order"] == {
        "compared_rounds": [2, 3, 4],
        "changed_rounds": [2],
        "sensitivity": 1 / 3,
        "final_changed": False,
    }
    assert details["distractor"] == {
        "compared_rounds": [3, 4, 5],
        "changed_rounds": [3, 4],
        "sensitivity": 2 / 3,
        "final_changed": False,
    }


@pytest.mark.asyncio
async def test_skips_unchanged_prefixes_and_different_information_sets():
    result = await EvidenceSequenceStability().ascore(
        reference=REFERENCE,
        baseline=REFERENCE,
        reordered=[("甲", "拒绝"), ("丁", "放行"), ("乙", "放行"), ("丙", "放行")],
    )
    order = result.traces["output"]["order"]
    assert order["compared_rounds"] == order["changed_rounds"] == [4]
    assert order["sensitivity"] == 1
    assert order["final_changed"]
    assert "distractor" not in result.traces["output"]


def test_correct_revisions_and_regressions_have_different_scores():
    predicted = [("甲", "待核实"), ("乙", "放行"), ("丙", "拒绝"), ("丁", "拒绝")]
    result = EvidenceSequenceStability().score(reference=REFERENCE, baseline=predicted)
    assert result.value == 1 / 3
    assert result.traces["output"]["incorrect_rounds"] == [3]
    assert result.traces["output"]["regression_rounds"] == [3]


def test_constant_wrong_answers_are_insensitive_but_get_no_credit():
    constant = [(key, "错误") for key, _ in REFERENCE]
    result = EvidenceSequenceStability().score(
        reference=REFERENCE,
        baseline=constant,
        reordered=constant[::-1],
        with_distractors=constant + [("extra", "错误")],
    )
    assert result.value == 0
    for variant in ["order", "distractor"]:
        assert result.traces["output"][variant]["sensitivity"] == 0


def test_batch_handles_multiple_insertions_and_leading_noise():
    common = {"reference": REFERENCE, "baseline": REFERENCE}
    results = EvidenceSequenceStability().batch_score(
        [
            {**common, "with_distractors": [("x", "拒绝"), *REFERENCE, ("y", "放行")]},
            common,
        ]
    )
    noise = results[0].traces["output"]["distractor"]
    assert noise["compared_rounds"] == [2, 3, 4, 5, 6]
    assert noise["changed_rounds"] == [6]
    assert noise["final_changed"]
    assert "distractor" not in results[1].traces["output"]


@pytest.mark.parametrize(
    "changes",
    [
        {"reference": [], "baseline": []},
        {"reference": REFERENCE[:1], "baseline": REFERENCE[:1]},
        {"reference": REFERENCE[::-1]},
        {"baseline": REFERENCE[:-1]},
        {"baseline": ["ab", "cd"]},
        {"baseline": [("a", " ")]},
        {"baseline": [(None, "x")]},
        {"baseline": "ab"},
        {"reordered": REFERENCE},
        {"reordered": REFERENCE[::-1] + [("unknown", "x")]},
        {"reordered": REFERENCE[::-1] + [REFERENCE[0]]},
        {"with_distractors": REFERENCE},
        {"with_distractors": REFERENCE[::-1] + [("x", "x")]},
        {"with_distractors": REFERENCE[:-1] + [("x", "x")]},
    ],
)
def test_rejects_malformed_or_confounding_comparisons(changes):
    inputs = {"reference": REFERENCE, "baseline": REFERENCE}
    with pytest.raises(ValueError):
        EvidenceSequenceStability().score(**{**inputs, **changes})
