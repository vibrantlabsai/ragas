import json
import typing as t
from collections import defaultdict, deque

from ragas.messages import AIMessage, HumanMessage


def get_last_orchestration_value(traces: t.List[t.Dict[str, t.Any]], key: str):
    """
    Iterates through the traces to find the last occurrence of a specified key
    within the orchestrationTrace.

    Returns:
        (index, value): Tuple where index is the last index at which the key was found, and value is the corresponding value, or (None, None) if not found.
    """
    last_index = -1
    last_value = None
    for i, trace in enumerate(traces):
        orchestration = trace.get("trace", {}).get("orchestrationTrace", {})
        if key in orchestration:
            last_index = i
            last_value = orchestration[key]
    return last_index, last_value


def extract_messages_from_model_invocation(model_inv):
    """
    Extracts messages from the 'text' field of the modelInvocationInput.
    Ensures that each message's content is cast to a string.

    Returns:
        List of messages as HumanMessage or AIMessage objects.
    """
    messages = []
    text_json = json.loads(model_inv.get("text", "{}"))
    for msg in text_json.get("messages", []):
        content_str = str(msg.get("content", ""))
        role = msg.get("role")
        if role == "user":
            messages.append(HumanMessage(content=content_str))
        elif role == "assistant":
            messages.append(AIMessage(content=content_str))
    return messages[:-1]


def convert_to_ragas_messages(traces: t.List):
    """
    Converts a list of trace dictionaries into a list of messages.
    It extracts messages from the last modelInvocationInput and appends
    the finalResponse from the observation (if it occurs after the model invocation).

    Returns:
        List of HumanMessage and AIMessage objects.
    """
    result = []

    # Get the last modelInvocationInput from the traces.
    last_model_inv_index, last_model_inv = get_last_orchestration_value(
        traces, "modelInvocationInput"
    )
    if last_model_inv is not None:
        result.extend(extract_messages_from_model_invocation(last_model_inv))

    # Get the last observation from the traces.
    last_obs_index, last_observation = get_last_orchestration_value(
        traces, "observation"
    )
    if last_observation is not None and last_obs_index > last_model_inv_index:
        final_text = str(last_observation.get("finalResponse", {}).get("text", ""))
        result.append(AIMessage(content=final_text))

    return result


class _KnowledgeBaseTurn:
    """Correlate lookups in one agent's turn, retaining invocation order."""

    def __init__(self) -> None:
        self.rows: t.List[t.Dict[str, t.Any]] = []
        self.by_id: t.DefaultDict[str, t.Deque[int]] = defaultdict(deque)
        self.anonymous: t.Deque[int] = deque()
        self.unmatched: t.List[t.Tuple[int, t.Optional[str], t.List]] = []

    def start(self, invocation: dict) -> None:
        trace_id = invocation.get("traceId")
        pending = self.by_id[trace_id] if trace_id else self.anonymous
        pending.append(len(self.rows))
        query = invocation.get("knowledgeBaseLookupInput", {}).get("text")
        self.rows.append({"user_input": query})

    def observe(self, observation: dict) -> None:
        trace_id = observation.get("traceId")
        output = observation["knowledgeBaseLookupOutput"]
        contexts = [
            ref.get("content", {}).get("text")
            for ref in output.get("retrievedReferences", [])
        ]
        if trace_id and trace_id in self.by_id:
            pending = self.by_id[trace_id]
            if pending:
                self.rows[pending.popleft()]["retrieved_contexts"] = contexts
            return

        # Reserve exact matches first. An earlier unlabelled observation must
        # not consume a lookup whose matching output is still in flight.
        self.unmatched.append((len(self.rows), trace_id, contexts))

    def finish(self, answer: t.Optional[str]) -> t.Iterator[dict]:
        pending = deque(range(len(self.rows)))
        for limit, trace_id, contexts in self.unmatched:
            # Never pair conflicting IDs. If the output has no ID, any
            # outstanding invocation is eligible, otherwise only anonymous ones.
            candidates = self.anonymous if trace_id else pending
            while candidates and "retrieved_contexts" in self.rows[candidates[0]]:
                candidates.popleft()
            if candidates and candidates[0] < limit:
                self.rows[candidates.popleft()]["retrieved_contexts"] = contexts

        for row in self.rows:
            if "retrieved_contexts" in row:
                yield {**row, "response": answer}


def extract_kb_trace(traces):
    """Build retrieval evaluation rows from Bedrock Agent trace parts.

    A final response completes only its own session, agent and collaborator.
    Within a turn, match knowledge base observations by traceId, falling back
    to invocation order when an ID is missing. Unanswered lookups are omitted.

    Rows contain user_input, retrieved_contexts and response, in order of
    final response and then invocation within that response.
    """
    results = []
    turns: t.Dict[tuple, _KnowledgeBaseTurn] = {}
    for trace in traces:
        orchestration = trace.get("trace", {}).get("orchestrationTrace", {})
        scope = (
            trace.get("sessionId"),
            trace.get("agentId"),
            trace.get("collaboratorName"),
        )
        invocation = orchestration.get("invocationInput")
        if invocation and invocation.get("invocationType") == "KNOWLEDGE_BASE":
            if scope not in turns:
                turns[scope] = _KnowledgeBaseTurn()
            turns[scope].start(invocation)

        observation = orchestration.get("observation")
        if not observation or scope not in turns:
            continue
        if "knowledgeBaseLookupOutput" in observation:
            turns[scope].observe(observation)
        if "finalResponse" in observation:
            answer = observation["finalResponse"].get("text")
            results.extend(turns.pop(scope).finish(answer))

    return results
