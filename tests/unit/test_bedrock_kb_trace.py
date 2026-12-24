from ragas.integrations.amazon_bedrock import extract_kb_trace


def _lookup(query):
    invocation = {
        "invocationType": "KNOWLEDGE_BASE",
        "knowledgeBaseLookupInput": {"text": query},
    }
    return {"trace": {"orchestrationTrace": {"invocationInput": invocation}}}


def _observation(**fields):
    return {"trace": {"orchestrationTrace": {"observation": fields}}}


def _documents(*texts):
    references = [{"content": {"text": text}} for text in texts]
    return _observation(knowledgeBaseLookupOutput={"retrievedReferences": references})


def test_missing_lookup_output_does_not_consume_next_turn_documents():
    trace = [
        _lookup("old query"),
        _observation(finalResponse={"text": "unavailable"}),
        _lookup("new query"),
        _documents("new evidence"),
        _observation(finalResponse={"text": "new answer"}),
    ]

    assert extract_kb_trace(trace) == [
        {
            "user_input": "new query",
            "retrieved_contexts": ["new evidence"],
            "response": "new answer",
        }
    ]


def test_completed_lookups_still_share_the_same_final_response():
    trace = [
        _lookup("revenue"),
        _documents("100"),
        _lookup("profit"),
        _documents(),
        _lookup("unfinished"),
        _observation(finalResponse={"text": "partial result"}),
    ]

    assert extract_kb_trace(trace) == [
        {
            "user_input": "revenue",
            "retrieved_contexts": ["100"],
            "response": "partial result",
        },
        {
            "user_input": "profit",
            "retrieved_contexts": [],
            "response": "partial result",
        },
    ]
