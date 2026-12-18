"""
Unit tests for the quoted spans alignment metric.

These tests are written using pytest and cover several common cases:
    - A perfect match where the quoted span appears in the sources.
    - A mismatch where the quoted span does not appear in the sources.
    - Case and whitespace variations to verify normalization logic.
    - Answers with no quoted spans to ensure the score is zero and total is zero.

To run these tests, install pytest and run `pytest` in the repository root.
"""

from ragas.metrics.quoted_spans import quoted_spans_alignment


def test_perfect_match():
    """Quoted span matches exactly in the source."""
    answers = ['Paris is "the capital of France".']
    sources = [["The capital of France is Paris."]]
    result = quoted_spans_alignment(answers, sources)
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == 1.0
    assert result["total"] == 1.0


def test_mismatch_detected():
    """Quoted span does not appear in the sources."""
    answers = ['GDP was "$2.9T" in 2023.']
    sources = [["…GDP was $2.7T in 2023 per WB…"]]
    result = quoted_spans_alignment(answers, sources, min_len=1)
    assert result["citation_alignment_quoted_spans"] == 0.0
    assert result["matched"] == 0.0
    assert result["total"] == 1.0


def test_mixed_case_and_whitespace():
    """Matching should be case-insensitive and handle extra whitespace."""
    answers = ['Result: "Delta   E    = mc  ^ 2".']
    sources = [["…delta e = mc ^ 2 holds…"]]
    result = quoted_spans_alignment(answers, sources)
    assert result["citation_alignment_quoted_spans"] == 1.0


def test_no_quotes_returns_zero_with_zero_denominator():
    """An answer with no quoted spans should yield score 0.0 and total 0."""
    answers = ["No quotes here."]
    sources = [["Irrelevant."]]
    result = quoted_spans_alignment(answers, sources)
    assert result["citation_alignment_quoted_spans"] == 0.0
    assert result["total"] == 0.0


def test_contractions_in_unquoted_prose_not_treated_as_quotes():
    """Apostrophes in contractions should not be extracted as quoted spans."""
    answers = ["It's important that the model doesn't hallucinate facts."]
    sources = [["Accuracy matters."]]
    result = quoted_spans_alignment(answers, sources)
    assert result["citation_alignment_quoted_spans"] == 0.0
    assert result["total"] == 0.0


def test_double_quotes_containing_apostrophe():
    """Double-quoted spans containing contractions should be extracted intact."""
    answers = ['The guide says "don\'t skip the validation step" before release.']
    sources = [["Always remember: don't skip the validation step when releasing."]]
    result = quoted_spans_alignment(answers, sources)
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == 1.0
    assert result["total"] == 1.0


def test_curly_quotes_and_mismatched_delimiters():
    """Curly double quotes should match while mismatched delimiters should not."""
    answers = [
        "The paper states \u201cdeep learning outperforms baselines\u201d "
        "and not \"mismatched quote pair'."
    ]
    sources = [["Deep learning outperforms baselines on benchmarks."]]
    result = quoted_spans_alignment(answers, sources)
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == 1.0
    assert result["total"] == 1.0
