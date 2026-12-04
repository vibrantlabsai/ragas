"""Tests for JudgeAgreement metric (collections implementation)."""

from decimal import Decimal

import pytest

from ragas.metrics.collections import JudgeAgreement
from ragas.metrics.collections.judge_agreement import (
    cohens_kappa,
    compute_judge_agreement,
)


@pytest.fixture
def judge_agreement():
    """Fixture providing a JudgeAgreement instance."""
    return JudgeAgreement()


class TestJudgeAgreementCollections:
    """Test cases for JudgeAgreement from collections."""

    def test_init_default_values(self, judge_agreement):
        """Test initialization with default values."""
        assert judge_agreement.name == "judge_agreement"
        assert judge_agreement.allowed_values == (-1.0, 1.0)
        assert judge_agreement.last_result is None

    @pytest.mark.asyncio
    async def test_perfect_agreement(self, judge_agreement):
        """Test that identical labels produce kappa and agreement of 1."""
        labels = ["pass", "fail", "pass", "fail"]

        result = await judge_agreement.ascore(
            judge_labels=labels,
            reference_labels=labels,
        )

        assert result.value == pytest.approx(1.0)
        assert judge_agreement.last_result is not None
        assert judge_agreement.last_result.observed_agreement == 1.0
        assert judge_agreement.last_result.expected_agreement == 0.5

    def test_chance_agreement(self):
        """Test a sequence whose observed agreement equals chance."""
        result = compute_judge_agreement(
            judge_labels=["pass", "fail", "pass", "fail"],
            reference_labels=["pass", "pass", "fail", "fail"],
        )

        # Both raters use each label twice, so expected agreement is
        # (1/2 * 1/2) + (1/2 * 1/2) = 1/2. They agree on two of four
        # items, so kappa = (1/2 - 1/2) / (1 - 1/2) = 0.
        assert result.observed_agreement == pytest.approx(0.5)
        assert result.expected_agreement == pytest.approx(0.5)
        assert result.kappa == pytest.approx(0.0)

    def test_systematic_disagreement(self):
        """Test that complete disagreement can produce a negative kappa."""
        result = compute_judge_agreement(
            judge_labels=["fail", "fail", "pass", "pass"],
            reference_labels=["pass", "pass", "fail", "fail"],
        )

        # Observed agreement is 0 and expected agreement is 1/2, so
        # kappa = (0 - 1/2) / (1 - 1/2) = -1.
        assert result.kappa == pytest.approx(-1.0)

    def test_single_label_convention(self):
        """Test the disclosed convention for the undefined case where only one label is used."""
        result = compute_judge_agreement(
            judge_labels=["pass", "pass", "pass"],
            reference_labels=["pass", "pass", "pass"],
        )

        # Expected agreement is 1, making the kappa denominator zero.
        # JudgeAgreement defines this perfect agreement case as 1.0.
        assert result.observed_agreement == 1.0
        assert result.expected_agreement == 1.0
        assert result.kappa == 1.0

    def test_hand_computed_worked_example(self):
        """Test an example with ten items calculated independently by hand."""
        judge_labels = [
            "pass",
            "pass",
            "pass",
            "pass",
            "fail",
            "fail",
            "fail",
            "fail",
            "pass",
            "pass",
        ]
        reference_labels = [
            "pass",
            "pass",
            "pass",
            "pass",
            "pass",
            "fail",
            "fail",
            "fail",
            "fail",
            "fail",
        ]

        result = compute_judge_agreement(judge_labels, reference_labels)

        # Hand calculation:
        # - The raters agree on 7 of 10 items, so observed agreement = 0.7.
        # - The judge uses pass 6 times and fail 4 times; the reference
        #   uses each 5 times. Expected agreement is therefore
        #   (0.6 * 0.5) + (0.4 * 0.5) = 0.5.
        # - Kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4.
        # - For pass, both agree on 4 items out of 7 items labelled pass by
        #   either rater, giving 4/7. For fail, both agree on 3 out of 6,
        #   giving 1/2.
        assert result.num_items == 10
        assert result.observed_agreement == pytest.approx(0.7)
        assert result.expected_agreement == pytest.approx(0.5)
        assert result.kappa == pytest.approx(0.4)
        assert result.per_label_agreement["pass"].agreement == pytest.approx(4 / 7)
        assert result.per_label_agreement["fail"].agreement == pytest.approx(1 / 2)

    def test_cohens_kappa_helper(self):
        """Test the convenience helper against the structured calculation."""
        judge_labels = ["yes", "no", "yes"]
        reference_labels = ["yes", "yes", "yes"]

        assert cohens_kappa(judge_labels, reference_labels) == pytest.approx(
            compute_judge_agreement(judge_labels, reference_labels).kappa
        )

    def test_result_to_dict(self):
        """Test that the structured result can be represented as a dict."""
        result = compute_judge_agreement(
            judge_labels=["pass", "fail"],
            reference_labels=["pass", "pass"],
        )

        result_dict = result.to_dict()

        assert result_dict["num_items"] == 2
        assert result_dict["labels"] == ["pass", "fail"]
        assert result_dict["per_label_agreement"]["pass"]["agreed_count"] == 1

    def test_mismatched_lengths(self):
        """Test that paired sequences must have the same length."""
        with pytest.raises(ValueError, match="must have the same length"):
            compute_judge_agreement(
                judge_labels=["pass", "fail"],
                reference_labels=["pass"],
            )

    def test_empty_inputs(self):
        """Test that empty paired sequences are rejected."""
        with pytest.raises(ValueError, match="must not be empty"):
            compute_judge_agreement(judge_labels=[], reference_labels=[])

    @pytest.mark.parametrize(
        "judge_labels,reference_labels",
        [
            ([None, "fail"], ["pass", "fail"]),
            (["pass", "fail"], ["pass", None]),
            ([["pass"], "fail"], ["pass", "fail"]),
        ],
    )
    def test_missing_and_unhashable_labels(self, judge_labels, reference_labels):
        """Test that missing and unhashable labels are rejected."""
        with pytest.raises(ValueError):
            compute_judge_agreement(judge_labels, reference_labels)

    def test_string_is_not_a_label_sequence(self):
        """Test that one string is not silently treated as many labels."""
        with pytest.raises(ValueError, match="must be a sequence"):
            compute_judge_agreement(
                judge_labels="pass",
                reference_labels=["p", "a", "s", "s"],
            )

    def test_numeric_and_boolean_labels(self):
        """Test that numeric and boolean labels are supported."""
        numeric = compute_judge_agreement(
            judge_labels=[1, 0, 1],
            reference_labels=[1, 0, 0],
        )
        assert numeric.kappa == pytest.approx(0.4)

        boolean_labels = [True, False, True, False]
        boolean = compute_judge_agreement(
            judge_labels=boolean_labels,
            reference_labels=boolean_labels,
        )
        assert boolean.kappa == pytest.approx(1.0)

    def test_sync_score_method(self, judge_agreement):
        """Test the synchronous score method highlighted in the docs."""
        result = judge_agreement.score(
            judge_labels=["pass", "pass", "fail", "fail"],
            reference_labels=["pass", "fail", "fail", "fail"],
        )

        assert result.value == pytest.approx(0.5)
        assert judge_agreement.last_result is not None
        assert judge_agreement.last_result.observed_agreement == pytest.approx(0.75)

    def test_numpy_and_pandas_inputs(self):
        """Test that NumPy arrays and pandas Series are accepted."""
        np = pytest.importorskip("numpy")
        pd = pytest.importorskip("pandas")

        judge_labels = [
            "pass",
            "pass",
            "pass",
            "pass",
            "fail",
            "fail",
            "fail",
            "fail",
            "pass",
            "pass",
        ]
        reference_labels = [
            "pass",
            "pass",
            "pass",
            "pass",
            "pass",
            "fail",
            "fail",
            "fail",
            "fail",
            "fail",
        ]

        from_array = compute_judge_agreement(
            judge_labels=np.array(judge_labels),
            reference_labels=np.array(reference_labels),
        )
        from_series = compute_judge_agreement(
            judge_labels=pd.Series(judge_labels),
            reference_labels=pd.Series(reference_labels),
        )

        # Same worked example computed by hand as above: kappa = 0.4.
        assert from_array.kappa == pytest.approx(0.4)
        assert from_series.kappa == pytest.approx(0.4)

    def test_sklearn_cross_check_when_available(self):
        """Compare the worked example with scikit-learn when installed."""
        cohen_kappa_score = pytest.importorskip(
            "sklearn.metrics", reason="scikit-learn is not installed"
        ).cohen_kappa_score

        judge_labels = [
            "pass",
            "pass",
            "pass",
            "pass",
            "fail",
            "fail",
            "fail",
            "fail",
            "pass",
            "pass",
        ]
        reference_labels = [
            "pass",
            "pass",
            "pass",
            "pass",
            "pass",
            "fail",
            "fail",
            "fail",
            "fail",
            "fail",
        ]

        assert compute_judge_agreement(
            judge_labels, reference_labels
        ).kappa == pytest.approx(cohen_kappa_score(reference_labels, judge_labels))

    @pytest.mark.parametrize(
        "judge_labels,reference_labels",
        [
            ({"pass", "fail"}, ["pass", "fail"]),
            (frozenset(["pass", "fail"]), ["pass", "fail"]),
            (["pass", "fail"], {"pass", "fail"}),
        ],
    )
    def test_unordered_containers_rejected(self, judge_labels, reference_labels):
        """Test that unordered containers are rejected as label inputs."""
        # Labels are paired by position, so an unordered container such as
        # a set cannot say which judge label belongs with which reference
        # label; converting it to a list would impose an arbitrary order
        # and produce an arbitrary kappa.
        with pytest.raises(ValueError, match="ordered sequence"):
            compute_judge_agreement(
                judge_labels=judge_labels,
                reference_labels=reference_labels,
            )

    def test_nan_labels_rejected(self):
        """Test that NaN labels are rejected instead of corrupting agreement."""
        # NaN is not equal to itself, so a NaN label can never register as
        # agreement; identical sequences containing NaN must raise rather
        # than report a corrupted agreement value.
        with pytest.raises(ValueError, match="NaN"):
            compute_judge_agreement(
                judge_labels=[1.0, float("nan")],
                reference_labels=[1.0, float("nan")],
            )
        with pytest.raises(ValueError, match="NaN"):
            compute_judge_agreement(
                judge_labels=["pass", "fail"],
                reference_labels=["pass", float("nan")],
            )

    def test_nan_from_numpy_and_pandas_rejected(self):
        """Test that NaN arriving via NumPy or pandas inputs is rejected."""
        np = pytest.importorskip("numpy")
        pd = pytest.importorskip("pandas")

        with pytest.raises(ValueError, match="NaN"):
            compute_judge_agreement(
                judge_labels=np.array([1.0, np.nan]),
                reference_labels=np.array([1.0, np.nan]),
            )
        # A numeric pandas Series represents a missing value as NaN.
        with pytest.raises(ValueError, match="NaN"):
            compute_judge_agreement(
                judge_labels=pd.Series([1.0, None]),
                reference_labels=pd.Series([1.0, None]),
            )

    def test_disjoint_label_sets(self):
        """Test label sets that share no label at all."""
        result = compute_judge_agreement(
            judge_labels=["a", "b"],
            reference_labels=["c", "d"],
        )

        # The raters never agree, and because no label is used by both
        # raters, agreement expected by chance is also 0, so kappa is 0.
        assert result.observed_agreement == 0.0
        assert result.expected_agreement == 0.0
        assert result.kappa == 0.0
        assert set(result.per_label_agreement) == {"a", "b", "c", "d"}
        assert all(
            agreement.agreement == 0.0
            for agreement in result.per_label_agreement.values()
        )

    def test_pd_na_labels_rejected(self):
        """Test that pd.NA labels are rejected instead of crashing."""
        # pd.NA is the missing sentinel of the pandas string and nullable
        # dtypes. It passes a validation that checks only for None and
        # NaN because it is
        # hashable, and its equality has no truth value, so the agreement
        # sum used to crash with a TypeError on identical inputs.
        pd = pytest.importorskip("pandas")

        with pytest.raises(ValueError, match="missing"):
            compute_judge_agreement(
                judge_labels=pd.Series(["pass", pd.NA, "fail"], dtype="string"),
                reference_labels=["pass", "pass", "fail"],
            )
        with pytest.raises(ValueError, match="missing"):
            compute_judge_agreement(
                judge_labels=[1, 2, 1],
                reference_labels=pd.Series([1, pd.NA, 1], dtype="Int64"),
            )

    def test_nat_labels_rejected(self):
        """Test that NaT labels are rejected instead of silently scoring."""
        # NaT is not equal to itself, so a NaT label could never register
        # as agreement; identical sequences containing NaT used to return
        # a corrupted kappa instead of raising.
        pd = pytest.importorskip("pandas")

        with pytest.raises(ValueError, match="missing"):
            compute_judge_agreement(
                judge_labels=[pd.NaT, "pass", "fail"],
                reference_labels=["pass", "pass", "fail"],
            )
        with pytest.raises(ValueError, match="missing"):
            compute_judge_agreement(
                judge_labels=pd.Series(
                    pd.to_datetime(["2024-01-01", None, "2024-01-02"])
                ),
                reference_labels=pd.Series(
                    pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-02"])
                ),
            )

    def test_numpy_nat_labels_rejected(self):
        """Test that NumPy NaT labels are rejected in every unit form."""
        np = pytest.importorskip("numpy")

        with pytest.raises(ValueError, match="missing"):
            compute_judge_agreement(
                judge_labels=np.array(
                    ["2024-01-01", "NaT", "2024-01-02"], dtype="datetime64[ns]"
                ),
                reference_labels=np.array(
                    ["2024-01-01", "2024-01-03", "2024-01-02"], dtype="datetime64[ns]"
                ),
            )
        with pytest.raises(ValueError, match="missing"):
            compute_judge_agreement(
                judge_labels=[np.timedelta64("NaT", "ns"), "pass"],
                reference_labels=["pass", "pass"],
            )

    def test_nan_in_other_numeric_types_rejected(self):
        """Test that NaN is rejected in numeric types beyond float."""
        # The previous check tested only the Python float type, so NaN
        # arriving as a narrower or wider NumPy float, as a Decimal, or
        # inside a complex value passed validation and silently corrupted
        # the agreement statistics on identical inputs.
        np = pytest.importorskip("numpy")

        for nan_label in (
            np.float32("nan"),
            np.float16("nan"),
            np.longdouble("nan"),
            Decimal("NaN"),
            complex(float("nan"), 0.0),
            np.complex128(complex(float("nan"), 0.0)),
        ):
            with pytest.raises(ValueError, match="NaN"):
                compute_judge_agreement(
                    judge_labels=[nan_label, "pass"],
                    reference_labels=[nan_label, "pass"],
                )

    def test_datetime_labels_are_scored(self):
        """Test that genuine datetime labels remain valid labels."""
        # Datetime values are hashable categorical labels under the
        # metric's contract; only their missing form, NaT, is rejected.
        pd = pytest.importorskip("pandas")

        result = compute_judge_agreement(
            judge_labels=pd.Series(
                pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"])
            ),
            reference_labels=pd.Series(
                pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-01"])
            ),
        )
        assert result.kappa == 1.0

    def test_missing_spelling_strings_are_labels(self):
        """Test that the strings 'nan', '<NA>', and 'NaT' are labels."""
        # A string spelling is indistinguishable from a genuine label a
        # caller may legitimately use, and unlike the native sentinels it
        # is equal to itself, so agreement on it is well defined. Only
        # the native missing sentinels are rejected.
        for spelling in ("nan", "<NA>", "NaT"):
            result = compute_judge_agreement(
                judge_labels=[spelling, "pass", spelling],
                reference_labels=[spelling, "pass", spelling],
            )
            assert result.kappa == 1.0
