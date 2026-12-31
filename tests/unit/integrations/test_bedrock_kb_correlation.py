"""Offline Bedrock Agent trace fixtures in the shape of event["trace"]."""

from copy import deepcopy
from itertools import permutations

import pytest

from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.integrations.amazon_bedrock import extract_kb_trace


def _event(key, value, trace_id, scope):
    if trace_id is not None:
        value["traceId"] = trace_id
    return {**scope, "trace": {"orchestrationTrace": {key: value}}}


def _query(text, trace_id=None, **scope):
    return _event(
        "invocationInput",
        {
            "invocationType": "KNOWLEDGE_BASE",
            "knowledgeBaseLookupInput": {"knowledgeBaseId": "kb", "text": text},
        },
        trace_id,
        scope,
    )


def _result(*texts, trace_id=None, **scope):
    references = [{"content": {"text": text}} for text in texts]
    return _event(
        "observation",
        {"knowledgeBaseLookupOutput": {"retrievedReferences": references}},
        trace_id,
        scope,
    )


def _final(answer, **scope):
    # A final response belongs to the whole turn, not a single lookup.
    return _event("observation", {"finalResponse": {"text": answer}}, "end", scope)


def _row(query, contexts, answer):
    return {"user_input": query, "retrieved_contexts": contexts, "response": answer}


def test_all_completion_orders_produce_the_same_evaluation_rows():
    queries = [_query(f"question {i}", str(i)) for i in range(3)]
    results = [_result(f"doc {i}", f"citation {i}", trace_id=str(i)) for i in range(3)]
    expected = [
        _row(f"question {i}", [f"doc {i}", f"citation {i}"], "answer") for i in range(3)
    ]
    for order in permutations(results):
        events = [*queries, *order, _final("answer")]
        original = deepcopy(events)
        rows = extract_kb_trace(events)
        assert rows == expected
        assert events == original
        dataset = EvaluationDataset(samples=[SingleTurnSample(**row) for row in rows])
        assert dataset.to_list() == expected


@pytest.mark.parametrize("field", ["sessionId", "agentId", "collaboratorName"])
def test_interleaved_streams_have_independent_lookups_and_answers(field):
    left, right = {field: "left"}, {field: "right"}
    events = [
        _query("first", "same-id", **left),
        _query("second", "same-id", **right),
        _result("right doc", trace_id="same-id", **right),
        _result("left doc", trace_id="same-id", **left),
        _final("right answer", **right),
        _final("left answer", **left),
    ]
    assert extract_kb_trace(events) == [
        _row("second", ["right doc"], "right answer"),
        _row("first", ["left doc"], "left answer"),
    ]


def test_unknown_or_repeated_results_do_not_fill_another_lookup():
    events = [
        _query("a", "a"),
        _query("b", "b"),
        _result("unrelated", trace_id="elsewhere"),
        _result("B", trace_id="b"),
        _result("duplicate", trace_id="b"),
        _result("A", trace_id="a"),
        _final("both"),
    ]
    assert extract_kb_trace(events) == [
        _row("a", ["A"], "both"),
        _row("b", ["B"], "both"),
    ]


def test_repeated_id_and_empty_retrieval_keep_their_positions():
    events = [
        _query("one", "shared"),
        _query("two", "other"),
        _query("three", "shared"),
        _result(trace_id="shared"),
        _result("C", trace_id="shared"),
        _result("B", trace_id="other"),
        _final("answer"),
    ]
    assert extract_kb_trace(events) == [
        _row("one", [], "answer"),
        _row("two", ["B"], "answer"),
        _row("three", ["C"], "answer"),
    ]


def test_explicit_matches_take_precedence_over_unlabelled_observations():
    events = [
        _query("one", "1"),
        _query("two", "2"),
        _result("B"),
        _result("A", trace_id="1"),
        _final("both"),
    ]
    assert extract_kb_trace(events) == [
        _row("one", ["A"], "both"),
        _row("two", ["B"], "both"),
    ]


@pytest.mark.parametrize(
    "request_id,result_id", [(None, None), ("id", None), (None, "id")]
)
def test_missing_ids_preserve_fifo_and_ignore_outputs_before_any_query(
    request_id, result_id
):
    events = [
        _result("orphan", trace_id=result_id),
        _query("first", request_id),
        _query("second", request_id),
        _result("A", trace_id=result_id),
        _result("B", trace_id=result_id),
        _final("first turn"),
        _query("no final"),
        _result("not ready"),
    ]
    assert extract_kb_trace(iter(events)) == [
        _row("first", ["A"], "first turn"),
        _row("second", ["B"], "first turn"),
    ]


def test_id_reuse_in_next_turn_cannot_complete_an_earlier_question():
    events = [
        _query("missing", "same"),
        _final("no retrieval"),
        _query("current", "same"),
        _result("doc", trace_id="same"),
        _final("current answer"),
    ]
    assert extract_kb_trace(events) == [_row("current", ["doc"], "current answer")]
