"""Unit tests for metric validators."""

import pytest

from ragas.metrics import MetricResult, numeric_metric
from ragas.metrics.validators import (
    DiscreteValidator,
    NumericValidator,
    RankingValidator,
    get_metric_type_name,
    get_validator_for_allowed_values,
)


class _DummyNumeric(NumericValidator):
    def __init__(self, name: str, allowed_values):
        self.name = name
        self.allowed_values = allowed_values


class _DummyRanking(RankingValidator):
    def __init__(self, name: str, allowed_values):
        self.name = name
        self.allowed_values = allowed_values


class TestNumericValidatorBoolHandling:
    """NumericValidator must reject bool values instead of treating them as ints."""

    @pytest.mark.parametrize("value", [True, False])
    @pytest.mark.parametrize("allowed_values", [(0.0, 1.0), (0, 1), range(0, 5)])
    def test_rejects_bool_values(self, value, allowed_values):
        validator = _DummyNumeric("score", allowed_values)
        error = validator.validate_result_value(value)

        assert error is not None
        assert "expected a numeric value" in error

    @pytest.mark.parametrize("value", [0, 1, 0.0, 0.5, 1.0])
    def test_accepts_valid_numeric_values(self, value):
        validator = _DummyNumeric("score", (0.0, 1.0))
        assert validator.validate_result_value(value) is None

    @pytest.mark.parametrize("value", [0, 1, 4])
    def test_accepts_valid_int_values_in_range(self, value):
        validator = _DummyNumeric("score", range(0, 5))
        assert validator.validate_result_value(value) is None

    @pytest.mark.parametrize("value", [True, False])
    def test_numeric_metric_decorator_rejects_bool_return(self, value):
        @numeric_metric(name="accuracy", allowed_values=(0, 1))
        def my_metric(x: int) -> float:
            return value  # type: ignore[return-value]

        result = my_metric.score(x=1)

        assert isinstance(result, MetricResult)
        assert result.value is None
        assert result.reason is not None
        assert "expected a numeric value" in result.reason


class TestRankingAndHelpersBoolHandling:
    """RankingValidator and type helpers must not treat bool as int."""

    @pytest.mark.parametrize("allowed_values", [True, False])
    def test_ranking_validator_ignores_bool_allowed_values(self, allowed_values):
        validator = _DummyRanking("rank", allowed_values)
        assert validator.validate_result_value("not_a_list") is None
        assert validator.validate_result_value([1, 2, 3]) is None

    def test_ranking_validator_still_validates_int_allowed_values(self):
        validator = _DummyRanking("rank", 2)
        assert validator.validate_result_value([1, 2]) is None
        assert validator.validate_result_value([1]) is not None
        assert validator.validate_result_value("bad") is not None

    @pytest.mark.parametrize("allowed_values", [True, False])
    def test_get_validator_does_not_treat_bool_as_ranking(self, allowed_values):
        assert get_validator_for_allowed_values(allowed_values) is DiscreteValidator

    @pytest.mark.parametrize("allowed_values", [True, False])
    def test_get_metric_type_name_does_not_treat_bool_as_ranking(self, allowed_values):
        assert get_metric_type_name(allowed_values) == "CustomMetric"

    def test_int_still_maps_to_ranking(self):
        assert get_validator_for_allowed_values(3) is RankingValidator
        assert get_metric_type_name(3) == "RankingMetric"
