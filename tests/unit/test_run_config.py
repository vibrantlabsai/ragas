import asyncio
import importlib
import logging
import sys
from typing import Callable

import pytest
from numpy.random import Generator, default_rng

from ragas.run_config import RunConfig, add_async_retry, add_retry

# Use a simple type alias that works across Python versions
RandomComparison = Callable[[Generator, Generator], bool]


@pytest.fixture(scope="function")
def compare_rng() -> Callable[[Generator, Generator], bool]:
    """Pytest fixture wrapper to check :py:cls:`numpy.random.Generator` object equivalence."""

    def _compare_rng(rng_0: Generator, rng_1: Generator) -> bool:
        """Compare two :py:cls:`numpy.random.Generator`object.

        Args:
            rng_0 (numpy.random.Generator) : The first generator to compare with.
            rng_1 (numpy.random.Generator) : The second generator to compare with.

        Returns:
            bool: Whether the two generators are at the same state.

        """
        return rng_0.random() == rng_1.random()

    return _compare_rng


@pytest.mark.parametrize(
    "seed, expected_equivalence",
    (
        [42, True],
        [None, False],
    ),
)
def test_random_num_generator(
    seed, compare_rng: RandomComparison, expected_equivalence
):
    """Check :py:mod:`numpy.random` functionality and seed behaviour control."""
    rc = RunConfig(seed=seed)

    # Check type
    assert isinstance(rc.rng, Generator)

    # Check generated value
    rng = default_rng(seed=seed)
    assert compare_rng(rc.rng, rng) == expected_equivalence

    # Check generation consistency
    importlib.reload(sys.modules["numpy.random"])
    new_rc = RunConfig(seed=seed)
    new_rng = default_rng(seed=seed)

    # Put generator into the same state
    new_rc.rng.random()
    new_rng.random()

    # Check equivalence
    if expected_equivalence:
        assert all(list(map(compare_rng, [rc.rng, new_rc.rng], [new_rng, rng])))
    else:
        assert all(
            list(
                map(
                    lambda x, y: not compare_rng(x, y),
                    [rc.rng, new_rc.rng],
                    [new_rng, rng],
                )
            )
        )


def _retry_records(caplog):
    return [
        record
        for record in caplog.records
        if record.name.startswith(("ragas.retry", "TENACITYRetry"))
    ]


def test_add_retry_log_tenacity_disabled(caplog):
    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ValueError("boom")
        return "ok"

    config = RunConfig(max_retries=3, max_wait=0, log_tenacity=False)
    with caplog.at_level(logging.DEBUG):
        assert add_retry(flaky, config)() == "ok"
    assert _retry_records(caplog) == []


def test_add_async_retry_log_tenacity_disabled(caplog):
    attempts = {"count": 0}

    async def flaky():
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ValueError("boom")
        return "ok"

    config = RunConfig(max_retries=3, max_wait=0, log_tenacity=False)
    with caplog.at_level(logging.DEBUG):
        assert asyncio.run(add_async_retry(flaky, config)()) == "ok"
    assert _retry_records(caplog) == []


def test_retry_log_tenacity_enabled_uses_ragas_namespace(caplog):
    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ValueError("boom")
        return "ok"

    async def aflaky():
        attempts["count"] += 1
        if attempts["count"] < 4:
            raise ValueError("boom")
        return "ok"

    config = RunConfig(max_retries=3, max_wait=0, log_tenacity=True)
    with caplog.at_level(logging.DEBUG):
        assert add_retry(flaky, config)() == "ok"
        assert asyncio.run(add_async_retry(aflaky, config)()) == "ok"
    records = _retry_records(caplog)
    assert records
    assert all(record.name.startswith("ragas.retry.") for record in records)
