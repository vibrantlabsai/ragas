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


def test_multiline_quote_matches_a_single_line_source():
    result = quoted_spans_alignment(
        ['The notice says "the bridge\nopens tomorrow".'],
        [["The bridge opens tomorrow."]],
    )
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == result["total"] == 1.0


def test_apparent_inch_mark_does_not_open_a_quote():
    result = quoted_spans_alignment(
        [
            'Use a 6" pipe for the installation.\nThe report says "the bridge opens tomorrow".'
        ],
        [["The bridge opens tomorrow."]],
    )
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == result["total"] == 1.0


def test_contractions_across_lines_are_not_a_quote():
    result = quoted_spans_alignment(
        ["It's clear from the notice.\nThat's all we know."],
        [["Nothing was quoted."]],
    )
    assert result["total"] == 0.0


def test_abbreviated_year_does_not_hide_a_double_quoted_span():
    result = quoted_spans_alignment(
        ['Class of \'26\n"Graduation is on Friday."'],
        [["Graduation is on Monday."]],
    )
    assert result["citation_alignment_quoted_spans"] == result["matched"] == 0.0
    assert result["total"] == 1.0


def test_abbreviated_year_does_not_hide_a_single_quoted_span():
    result = quoted_spans_alignment(
        ["Class of '26\n'Graduation is on Friday.'"],
        [["Graduation is on Friday."]],
    )
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == result["total"] == 1.0


def test_contraction_inside_a_single_quoted_span():
    result = quoted_spans_alignment(
        ["The notice says 'We can't\nopen the bridge today.'"],
        [["We can't open the bridge today."]],
    )
    assert result["citation_alignment_quoted_spans"] == 1.0
    assert result["matched"] == result["total"] == 1.0
