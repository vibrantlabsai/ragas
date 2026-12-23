from __future__ import annotations


def test_basic_legacy_imports():
    """Test that basic legacy imports work."""
    from ragas.embeddings import BaseRagasEmbeddings, embedding_factory

    assert BaseRagasEmbeddings is not None
    assert embedding_factory is not None


def test_debug_base_module():
    """Debug what's available in base module."""
    import ragas.embeddings.base as base_module

    # Check if BaseRagasEmbedding is in the module
    has_class = hasattr(base_module, "BaseRagasEmbedding")
    print(f"base_module has BaseRagasEmbedding: {has_class}")

    if has_class:
        cls = getattr(base_module, "BaseRagasEmbedding")
        print(f"BaseRagasEmbedding type: {type(cls)}")
        assert cls is not None
    else:
        # List what is available
        attrs = [attr for attr in dir(base_module) if not attr.startswith("_")]
        print(f"Available attributes: {attrs}")
        raise AssertionError("BaseRagasEmbedding not found in base module")


def test_direct_import_from_base():
    """Test direct import from base module."""
    try:
        from ragas.embeddings.base import BaseRagasEmbedding

        print(f"Successfully imported BaseRagasEmbedding: {BaseRagasEmbedding}")
        assert BaseRagasEmbedding is not None
    except ImportError as e:
        print(f"Import error: {e}")
        # Try to import the whole module first
        import ragas.embeddings.base

        print(f"Module imported successfully: {ragas.embeddings.base}")
        # Now try to get the class
        if hasattr(ragas.embeddings.base, "BaseRagasEmbedding"):
            cls = getattr(ragas.embeddings.base, "BaseRagasEmbedding")
            print(f"Found class via getattr: {cls}")
        else:
            print("Class not found via getattr either")
        raise


def test_main_module_import():
    """Test import from main embeddings module."""
    try:
        from ragas.embeddings import RagasBaseEmbedding

        print(f"Successfully imported from main module: {RagasBaseEmbedding}")
        assert RagasBaseEmbedding is not None
    except ImportError as e:
        print(f"Main module import error: {e}")
        # Check what's in the main module
        import ragas.embeddings

        attrs = [
            attr for attr in dir(ragas.embeddings) if "Ragas" in attr or "Base" in attr
        ]
        print(f"Ragas/Base related attributes in main module: {attrs}")
        raise


def test_backward_compatibility_alias():
    """Test that RagasBaseEmbedding works as an alias to BaseRagasEmbedding."""
    from ragas.embeddings import BaseRagasEmbedding, RagasBaseEmbedding

    # They should be the same class
    assert RagasBaseEmbedding is BaseRagasEmbedding
    print("Backward compatibility confirmed: RagasBaseEmbedding is BaseRagasEmbedding")


def test_openai_embeddings_async_client_sync_calls_track_once(monkeypatch):
    from types import SimpleNamespace

    import ragas.embeddings.openai_provider as openai_prov
    from ragas.embeddings.openai_provider import OpenAIEmbeddings

    async def fake_create(input, model, **kwargs):
        data = (
            [SimpleNamespace(embedding=[0.1, 0.2]) for _ in input]
            if isinstance(input, list)
            else [SimpleNamespace(embedding=[0.1, 0.2])]
        )
        return SimpleNamespace(data=data)

    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=fake_create)
    )
    emb = OpenAIEmbeddings(client=client, model="text-embedding-3-small")
    assert emb.is_async is True

    events = []
    monkeypatch.setattr(openai_prov, "track", events.append)

    assert emb.embed_text("hi") == [0.1, 0.2]
    assert len(events) == 1
    assert events[0].is_async is True

    events.clear()
    assert emb.embed_texts(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert len(events) == 1
    assert events[0].is_async is True
    assert events[0].num_requests == 2
