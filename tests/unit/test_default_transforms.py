import pytest
from unittest.mock import MagicMock

from ragas.testset.transforms.default import default_transforms


def test_default_transforms_empty_documents_raises():
    with pytest.raises(ValueError, match="empty"):
        default_transforms(
            documents=[],
            llm=MagicMock(),
            embedding_model=MagicMock(),
        )
