import warnings

import pytest

from ragas.metrics._aspect_critic import AspectCritic
from ragas.metrics._simple_criteria import SimpleCriteriaScore

METRICS = [AspectCritic, SimpleCriteriaScore]


@pytest.mark.parametrize("metric_cls", METRICS)
@pytest.mark.parametrize("strictness", [2, 3, 5])
def test_strictness_above_one_warns(metric_cls, strictness):
    with pytest.warns(UserWarning, match="#817|issues/817"):
        metric_cls(name="m", definition="d", strictness=strictness)


@pytest.mark.parametrize("metric_cls", METRICS)
@pytest.mark.parametrize("kwargs", [{}, {"strictness": 1}])
def test_default_strictness_does_not_warn(metric_cls, kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        metric_cls(name="m", definition="d", **kwargs)


def test_builtin_harmfulness_instance_does_not_warn():
    # module-level instances are created at import time with the default strictness
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        from ragas.metrics._aspect_critic import harmfulness  # noqa: F401
