import importlib
import sys
from typing import Callable

import pytest
from numpy.random import Generator, default_rng

from ragas.run_config import RunConfig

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


def test_add_retry_respects_log_tenacity_flag():
    from ragas.run_config import add_async_retry, add_retry

    def fn():
        return 1

    async def afn():
        return 1

    disabled = RunConfig(log_tenacity=False)
    sync_disabled = add_retry(fn, disabled)
    async_disabled = add_async_retry(afn, disabled)
    assert sync_disabled.retry.after.__name__ == "after_nothing"
    assert async_disabled.retry.after.__name__ == "after_nothing"

    enabled = RunConfig(log_tenacity=True)
    sync_enabled = add_retry(fn, enabled)
    async_enabled = add_async_retry(afn, enabled)
    assert sync_enabled.retry.after.__name__ != "after_nothing"
    assert async_enabled.retry.after.__name__ != "after_nothing"
