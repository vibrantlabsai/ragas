"""Regression tests for backend name and alias registration."""

import pytest

from ragas.backends import (
    BackendRegistry,
    InMemoryBackend,
    LocalCSVBackend,
    LocalJSONLBackend,
)


@pytest.fixture
def registry(monkeypatch):
    registry = BackendRegistry()
    monkeypatch.setattr(registry, "_backends", {})
    monkeypatch.setattr(registry, "_aliases", {})
    monkeypatch.setattr(registry, "_discovered", True)
    return registry


@pytest.mark.parametrize("overwrite", [False, True])
def test_alias_cannot_shadow_primary_name(registry, overwrite, tmp_path):
    registry["memory"] = InMemoryBackend
    registry["csv"] = LocalCSVBackend

    registry.register_aliases("memory", ["csv"], overwrite=overwrite)

    assert registry["csv"] is LocalCSVBackend
    assert isinstance(
        registry.create_backend("csv", root_dir=str(tmp_path)), LocalCSVBackend
    )
    assert registry.get_backend_info("csv")["name"] == "csv"
    assert registry.list_all_names()["memory"] == ["memory"]
    del registry["csv"]
    assert "csv" not in registry


def test_primary_registration_replaces_alias(registry, tmp_path):
    registry["memory"] = InMemoryBackend
    registry.register_aliases("memory", ["csv"])
    assert registry["csv"] is InMemoryBackend

    registry["csv"] = LocalCSVBackend

    assert registry["csv"] is LocalCSVBackend
    assert isinstance(
        registry.create_backend("csv", root_dir=str(tmp_path)), LocalCSVBackend
    )
    assert registry.get_backend_info("csv")["name"] == "csv"
    assert registry.list_all_names()["memory"] == ["memory"]
    del registry["csv"]
    assert "csv" not in registry


def test_overwrite_existing_alias_still_works(registry):
    registry["memory"] = InMemoryBackend
    registry["jsonl"] = LocalJSONLBackend
    registry.register_aliases("memory", ["temporary"])

    registry.register_aliases("jsonl", ["temporary"])
    assert registry["temporary"] is InMemoryBackend

    registry.register_aliases("jsonl", ["temporary"], overwrite=True)
    assert registry["temporary"] is LocalJSONLBackend
