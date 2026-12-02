"""DataCompyScore must find datacompy's compare class across datacompy versions.

These tests fake the ``datacompy`` module, so they run whichever datacompy
version (if any) is installed.
"""

import sys
import types

import pytest

pytest.importorskip("pandas")

from ragas.metrics._datacompy_score import DataCompyScore as LegacyDataCompyScore
from ragas.metrics.collections import DataCompyScore


class _FakeCompare:
    pass


def _install_fake_datacompy(monkeypatch, layout):
    top = types.ModuleType("datacompy")
    if layout == "1.x":
        # datacompy >= 1.0: PandasCompare at the top level, no Compare, no core
        top.PandasCompare = _FakeCompare
        monkeypatch.setitem(sys.modules, "datacompy.core", None)
    elif layout == "core-only":
        # datacompy 0.19: Compare only in datacompy.core
        core = types.ModuleType("datacompy.core")
        core.Compare = _FakeCompare
        top.core = core
        monkeypatch.setitem(sys.modules, "datacompy.core", core)
    else:
        # Compare only at the top level (releases before 0.14)
        top.Compare = _FakeCompare
        monkeypatch.setitem(sys.modules, "datacompy.core", None)
    monkeypatch.setitem(sys.modules, "datacompy", top)


LAYOUTS = ["1.x", "core-only", "top-level-only"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_collections_datacompy_score_finds_compare(monkeypatch, layout):
    _install_fake_datacompy(monkeypatch, layout)
    metric = DataCompyScore()
    assert metric._Compare is _FakeCompare


@pytest.mark.parametrize("layout", LAYOUTS)
def test_legacy_datacompy_score_finds_compare(monkeypatch, layout):
    _install_fake_datacompy(monkeypatch, layout)
    metric = LegacyDataCompyScore()
    assert metric.Compare is _FakeCompare


class _OtherCompare:
    pass


def test_pandas_compare_is_preferred(monkeypatch):
    # If a release exposes several names, PandasCompare must win.
    top = types.ModuleType("datacompy")
    top.PandasCompare = _FakeCompare
    top.Compare = _OtherCompare
    core = types.ModuleType("datacompy.core")
    core.Compare = _OtherCompare
    top.core = core
    monkeypatch.setitem(sys.modules, "datacompy", top)
    monkeypatch.setitem(sys.modules, "datacompy.core", core)
    assert DataCompyScore()._Compare is _FakeCompare
    assert LegacyDataCompyScore().Compare is _FakeCompare


@pytest.mark.parametrize("cls", [DataCompyScore, LegacyDataCompyScore])
def test_missing_datacompy_names_the_metric(monkeypatch, cls):
    # Both classes must say DataCompyScore (not another metric) when datacompy is absent.
    monkeypatch.setitem(sys.modules, "datacompy", None)
    monkeypatch.setitem(sys.modules, "datacompy.core", None)
    with pytest.raises(ImportError, match="datacompy is required for DataCompyScore"):
        cls()
