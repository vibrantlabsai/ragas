"""Debug logging configuration of :class:`TestsetGenerator`.

``with_debugging_logs=True`` is meant to switch on the logger namespaces that
the testset modules actually emit from, and to do it once per logger rather
than stacking another handler every time generation runs.
"""

from __future__ import annotations

import io
import logging
import typing as t

import pytest

from ragas.testset.synthesizers import generate as generate_module
from ragas.testset.synthesizers.generate import (
    TestsetGenerator as _TestsetGenerator,
)

CURRENT_NAMESPACES = (
    "ragas.testset.synthesizers",
    "ragas.testset.graph",
    "ragas.testset.transforms",
)

OBSOLETE_NAMESPACES = (
    "ragas.experimental.testset.synthesizers",
    "ragas.experimental.testset.graph",
    "ragas.experimental.testset.transforms",
)


class _NoopExecutor:
    """Stand-in for ``ragas.executor.Executor``: no tasks, no model calls."""

    def __init__(self, *args: t.Any, **kwargs: t.Any) -> None:
        pass

    def submit(self, *args: t.Any, **kwargs: t.Any) -> None:
        pass

    def results(self) -> t.List[t.Any]:
        return []


@pytest.fixture
def restore_logger_state():
    """Put every logger a test touches back the way it was found."""
    saved: t.Dict[str, t.Tuple[int, t.List[logging.Handler], bool]] = {}

    def remember(name: str) -> logging.Logger:
        logger = logging.getLogger(name)
        if name not in saved:
            saved[name] = (logger.level, list(logger.handlers), logger.propagate)
        return logger

    yield remember

    for name, (level, handlers, propagate) in saved.items():
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.handlers[:] = handlers
        logger.propagate = propagate


@pytest.fixture
def stub_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace every collaborator ``generate`` would call out to."""
    monkeypatch.setattr(
        generate_module, "default_query_distribution", lambda *args, **kwargs: []
    )
    monkeypatch.setattr(
        generate_module, "generate_personas_from_kg", lambda **kwargs: []
    )
    monkeypatch.setattr(
        generate_module, "calculate_split_values", lambda probabilities, size: ([], [])
    )
    monkeypatch.setattr(generate_module, "Executor", _NoopExecutor)
    monkeypatch.setattr(generate_module, "track", lambda *args, **kwargs: None)


def _run_generate(
    with_debugging_logs: bool,
    llm: t.Any,
    embedding_model: t.Any,
) -> None:
    generator = _TestsetGenerator(llm=llm, embedding_model=embedding_model)
    generator.generate(testset_size=1, with_debugging_logs=with_debugging_logs)


def test_generate_with_debugging_logs_configures_current_namespaces(
    restore_logger_state, stub_generation, fake_llm, fake_embedding
):
    for name in CURRENT_NAMESPACES + OBSOLETE_NAMESPACES:
        restore_logger_state(name)

    _run_generate(True, fake_llm, fake_embedding)

    for name in CURRENT_NAMESPACES:
        logger = logging.getLogger(name)
        assert logger.level == logging.DEBUG, f"{name} was not switched to DEBUG"
        assert logger.handlers, f"{name} has no handler for its DEBUG records"

    for name in OBSOLETE_NAMESPACES:
        logger = logging.getLogger(name)
        assert logger.level == logging.NOTSET, f"{name} was configured"
        assert not logger.handlers, f"{name} received a handler"
        assert logger.propagate is True, f"{name} was reconfigured"


def test_debug_flag_reaches_the_child_loggers_that_emit(
    restore_logger_state, stub_generation, fake_llm, fake_embedding
):
    restore_logger_state("")
    logging.getLogger().setLevel(logging.WARNING)
    for name in CURRENT_NAMESPACES:
        restore_logger_state(name)
    child = restore_logger_state("ragas.testset.synthesizers.single_hop.base")
    child.setLevel(logging.NOTSET)

    _run_generate(True, fake_llm, fake_embedding)

    assert child.getEffectiveLevel() == logging.DEBUG

    stream = io.StringIO()
    for handler in logging.getLogger("ragas.testset.synthesizers").handlers:
        handler.setStream(stream)
    child.debug("scenario generation started")

    assert stream.getvalue().count("scenario generation started") == 1


def test_generate_without_debugging_logs_leaves_loggers_untouched(
    restore_logger_state, stub_generation, fake_llm, fake_embedding
):
    restore_logger_state("")
    logging.getLogger().setLevel(logging.WARNING)
    for name in CURRENT_NAMESPACES:
        restore_logger_state(name)

    _run_generate(False, fake_llm, fake_embedding)

    for name in CURRENT_NAMESPACES:
        logger = logging.getLogger(name)
        assert logger.level == logging.NOTSET, f"{name} was reconfigured"
        assert not logger.handlers, f"{name} received a handler"
        assert logger.propagate is True, f"{name} was reconfigured"


def test_generate_twice_does_not_stack_handlers(
    restore_logger_state, stub_generation, fake_llm, fake_embedding
):
    for name in CURRENT_NAMESPACES:
        restore_logger_state(name)

    _run_generate(True, fake_llm, fake_embedding)
    _run_generate(True, fake_llm, fake_embedding)

    for name in CURRENT_NAMESPACES:
        assert len(logging.getLogger(name).handlers) == 1, (
            f"{name} has stacked handlers"
        )
