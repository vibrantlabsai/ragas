"""Unit tests for Ensember, ContextPrecision ensembling, and ContextEntityRecall."""

from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._context_entities_recall import ContextEntityRecall
from ragas.metrics._context_precision import (
    LLMContextPrecisionWithoutReference,
    LLMContextPrecisionWithReference,
    Verification,
)
from ragas.metrics._context_recall import LLMContextRecall
from ragas.metrics.base import Ensember


class TestEnsemberFromDiscrete:
    """Tests for Ensember.from_discrete edge cases and immutability."""

    def test_empty_inputs_returns_empty_list(self):
        ensembler = Ensember()
        assert ensembler.from_discrete([], "verdict") == []
        assert ensembler.from_discrete([[], []], "verdict") == []

    def test_majority_voting_does_not_mutate_inputs(self):
        ensembler = Ensember()
        first_run = [{"statement": "s1", "verdict": 0}]
        second_run = [{"statement": "s1", "verdict": 1}]
        third_run = [{"statement": "s1", "verdict": 1}]

        result = ensembler.from_discrete([first_run, second_run, third_run], "verdict")

        assert result == [{"statement": "s1", "verdict": 1}]
        # Caller's original dict must not be mutated in place
        assert first_run[0]["verdict"] == 0


class TestLLMContextPrecisionEnsembling:
    """Tests for majority-vote ensembling in LLMContextPrecision metrics."""

    @pytest.mark.asyncio
    async def test_single_generation_behavior_preserved(self):
        """Single-generation n=1 path must continue to work identically."""
        metric = LLMContextPrecisionWithReference(llm=MagicMock())
        metric.context_precision_prompt = MagicMock()
        metric.context_precision_prompt.generate_multiple = AsyncMock(
            side_effect=[
                [Verification(reason="useful", verdict=1)],
                [Verification(reason="not useful", verdict=0)],
            ]
        )

        sample = SingleTurnSample(
            user_input="What is the capital of France?",
            reference="Paris.",
            retrieved_contexts=[
                "Paris is the capital of France.",
                "Berlin is in Germany.",
            ],
        )

        score = await metric._single_turn_ascore(sample, callbacks=[])
        assert np.isclose(score, 1.0, atol=1e-6)

    @pytest.mark.asyncio
    async def test_majority_vote_across_multiple_generations(self):
        """When generate_multiple returns n>1 verdicts, majority vote must be used."""
        metric = LLMContextPrecisionWithReference(llm=MagicMock())
        # For a single retrieved context, LLM returns 3 verdicts: [0, 1, 1] -> majority is 1
        metric.context_precision_prompt = MagicMock()
        metric.context_precision_prompt.generate_multiple = AsyncMock(
            return_value=[
                Verification(reason="not useful", verdict=0),
                Verification(reason="useful", verdict=1),
                Verification(reason="useful", verdict=1),
            ]
        )

        sample = SingleTurnSample(
            user_input="What is the first-line treatment for type 2 diabetes?",
            reference="Metformin is the first-line pharmacologic therapy.",
            retrieved_contexts=["Metformin is recommended as initial therapy."],
        )

        score = await metric._single_turn_ascore(sample, callbacks=[])
        assert np.isclose(score, 1.0, atol=1e-6)

    @pytest.mark.asyncio
    async def test_without_reference_uses_majority_vote(self):
        """LLMContextPrecisionWithoutReference inherits ensembling from base class."""
        metric = LLMContextPrecisionWithoutReference(llm=MagicMock())
        # Two contexts:
        # Context 1: verdicts [0, 1, 1] -> majority 1 (rank 1, precision@1 = 1.0)
        # Context 2: verdicts [1, 0, 0] -> majority 0
        # Average precision = 1.0 / 1 = 1.0
        metric.context_precision_prompt = MagicMock()
        metric.context_precision_prompt.generate_multiple = AsyncMock(
            side_effect=[
                [
                    Verification(reason="no", verdict=0),
                    Verification(reason="yes", verdict=1),
                    Verification(reason="yes", verdict=1),
                ],
                [
                    Verification(reason="yes", verdict=1),
                    Verification(reason="no", verdict=0),
                    Verification(reason="no", verdict=0),
                ],
            ]
        )

        sample = SingleTurnSample(
            user_input="What is the dosage?",
            response="500 mg twice daily.",
            retrieved_contexts=[
                "Standard starting dose is 500 mg twice daily.",
                "Unrelated text.",
            ],
        )

        score = await metric._single_turn_ascore(sample, callbacks=[])
        assert np.isclose(score, 1.0, atol=1e-6)

    @pytest.mark.asyncio
    async def test_empty_verdict_list_does_not_raise_index_error(self):
        """Empty verdicts from generate_multiple should not raise IndexError."""
        metric = LLMContextPrecisionWithReference(llm=MagicMock())
        metric.context_precision_prompt = MagicMock()
        metric.context_precision_prompt.generate_multiple = AsyncMock(return_value=[])

        sample = SingleTurnSample(
            user_input="Question",
            reference="Answer",
            retrieved_contexts=["Context"],
        )

        score = await metric._single_turn_ascore(sample, callbacks=[])
        assert score == 0.0


class TestLLMContextRecallEmptyEnsembling:
    """Tests that LLMContextRecall handles empty generation lists without crashing."""

    @pytest.mark.asyncio
    async def test_empty_classifications_list_returns_nan(self):
        metric = LLMContextRecall(llm=MagicMock())
        metric.context_recall_prompt = MagicMock()
        metric.context_recall_prompt.generate_multiple = AsyncMock(return_value=[])

        sample = SingleTurnSample(
            user_input="Question",
            reference="Reference answer",
            retrieved_contexts=["Retrieved context"],
        )

        score = await metric._single_turn_ascore(sample, callbacks=[])
        assert np.isnan(score)


class TestContextEntityRecallDeduplication:
    """Tests for duplicate ground-truth entity handling in ContextEntityRecall."""

    def test_duplicate_ground_truth_entities_are_deduplicated_in_denominator(self):
        metric = ContextEntityRecall()
        # Unique ground-truth set is {"Metformin", "HbA1c"} (size 2),
        # both are present in context -> recall must be 1.0, not 2/3.
        score = metric._compute_score(
            ground_truth_entities=["Metformin", "HbA1c", "Metformin"],
            context_entities=["Metformin", "HbA1c"],
        )
        assert np.isclose(score, 1.0, atol=1e-6)

    def test_partial_match_with_duplicate_ground_truth_entities(self):
        metric = ContextEntityRecall()
        # Unique ground-truth set is {"Aspirin", "Ibuprofen"} (size 2),
        # 1 of 2 matched -> recall must be 0.5, not 1/3.
        score = metric._compute_score(
            ground_truth_entities=["Aspirin", "Aspirin", "Ibuprofen"],
            context_entities=["Aspirin"],
        )
        assert np.isclose(score, 0.5, atol=1e-6)

    def test_no_duplicates_unchanged(self):
        metric = ContextEntityRecall()
        score = metric._compute_score(
            ground_truth_entities=["Aspirin", "Ibuprofen"],
            context_entities=["Aspirin", "Acetaminophen"],
        )
        assert np.isclose(score, 0.5, atol=1e-6)

    def test_empty_ground_truth_entities(self):
        metric = ContextEntityRecall()
        score = metric._compute_score(
            ground_truth_entities=[],
            context_entities=["Aspirin"],
        )
        assert score == 0.0
