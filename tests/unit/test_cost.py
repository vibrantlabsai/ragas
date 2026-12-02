import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from ragas.cost import (
    CostCallbackHandler,
    TokenUsage,
    get_token_usage_for_anthropic,
    get_token_usage_for_azure_ai,
    get_token_usage_for_bedrock,
    get_token_usage_for_openai,
)

"""
TODO: things to test
- get usage from LLM Result
- estimate cost works for different API providers 
- openai with multiple n
- anthropic
- anthropic with multiple n
"""


def test_token_usage():
    x = TokenUsage(input_tokens=10, output_tokens=20)
    y = TokenUsage(input_tokens=5, output_tokens=15)
    assert (x + y).input_tokens == 15
    assert (x + y).output_tokens == 35

    with pytest.raises(ValueError):
        x.model = "openai"
        y.model = "gpt3"
        _ = x + y

    # test equals
    assert x == x
    assert y != x
    z = TokenUsage(input_tokens=10, output_tokens=20)
    z_with_model = TokenUsage(input_tokens=10, output_tokens=20, model="openai")
    z_same_with_model = TokenUsage(input_tokens=10, output_tokens=20, model="openai")
    assert z_with_model != z
    assert z_same_with_model == z_with_model

    # test same model
    assert z_with_model.is_same_model(z_same_with_model)
    assert not z_with_model.is_same_model(z)


def test_token_usage_cost():
    x = TokenUsage(input_tokens=10, output_tokens=20)
    assert x.cost(cost_per_input_token=0.1, cost_per_output_token=0.2) == 5.0


openai_llm_result = LLMResult(
    generations=[[ChatGeneration(message=AIMessage(content="Hello, world!"))]],
    llm_output={
        "token_usage": {
            "completion_tokens": 10,
            "prompt_tokens": 10,
            "total_tokens": 20,
        },
        "model_name": "gpt-4o",
        "system_fingerprint": "fp_2eie",
    },
)

anthropic_llm_result = LLMResult(
    generations=[
        [
            ChatGeneration(
                message=AIMessage(
                    content="Hello, world!",
                    response_metadata={
                        "id": "msg_01UHjFfUr",
                        "model": "claude-3-opus-20240229",
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 9, "output_tokens": 12},
                    },
                )
            )
        ]
    ],
    llm_output={},
)

bedrock_llama_result = LLMResult(
    generations=[
        [
            ChatGeneration(
                text="Hello, world!",
                message=AIMessage(
                    content="Hello, world!",
                    response_metadata={
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 10,
                            "total_tokens": 20,
                        },
                        "stop_reason": "stop",
                        "model_id": "us.meta.llama3-1-70b-instruct-v1:0",
                    },
                ),
            )
        ]
    ],
    llm_output={},
)

bedrock_claude_result = LLMResult(
    generations=[
        [
            ChatGeneration(
                text="Hello, world!",
                message=AIMessage(
                    content="Hello, world!",
                    response_metadata={
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 10,
                            "total_tokens": 20,
                        },
                        "stop_reason": "end_turn",
                        "model_id": "us.anthropic.claude-3-5-sonnet-20240620-v1:0",
                    },
                ),
            )
        ]
    ],
    llm_output={},
)

azure_ai_result = LLMResult(
    generations=[[ChatGeneration(message=AIMessage(content="Hello, world!"))]],
    llm_output={
        "token_usage": {
            "input_tokens": 10,
            "output_tokens": 10,
            "total_tokens": 20,
        },
        "model_name": "mistral-small-2503",
    },
)


def test_parse_llm_results():
    # openai
    token_usage = get_token_usage_for_openai(openai_llm_result)
    assert token_usage == TokenUsage(input_tokens=10, output_tokens=10, model="gpt-4o")

    # anthropic
    token_usage = get_token_usage_for_anthropic(anthropic_llm_result)
    assert token_usage == TokenUsage(
        input_tokens=9, output_tokens=12, model="claude-3-opus-20240229"
    )

    # Bedrock LLaMa
    token_usage = get_token_usage_for_bedrock(bedrock_llama_result)
    assert token_usage == TokenUsage(
        input_tokens=10, output_tokens=10, model="us.meta.llama3-1-70b-instruct-v1:0"
    )

    # Bedrock Claude
    token_usage = get_token_usage_for_bedrock(bedrock_claude_result)
    assert token_usage == TokenUsage(
        input_tokens=10,
        output_tokens=10,
        model="us.anthropic.claude-3-5-sonnet-20240620-v1:0",
    )

    # Azure AI
    token_usage = get_token_usage_for_azure_ai(azure_ai_result)
    assert token_usage == TokenUsage(
        input_tokens=10, output_tokens=10, model="mistral-small-2503"
    )


def test_azure_ai_edge_cases():
    # Test with None llm_output
    empty_result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="Hello, world!"))]],
        llm_output=None,
    )
    token_usage = get_token_usage_for_azure_ai(empty_result)
    assert token_usage == TokenUsage(input_tokens=0, output_tokens=0)

    # Test with empty llm_output
    empty_llm_output_result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="Hello, world!"))]],
        llm_output={},
    )
    token_usage = get_token_usage_for_azure_ai(empty_llm_output_result)
    assert token_usage == TokenUsage(input_tokens=0, output_tokens=0)

    # Test with missing token_usage field
    no_token_usage_result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="Hello, world!"))]],
        llm_output={"model_name": "mistral-small-2503"},
    )
    token_usage = get_token_usage_for_azure_ai(no_token_usage_result)
    assert token_usage == TokenUsage(
        input_tokens=0, output_tokens=0, model="mistral-small-2503"
    )

    # Test with partial token_usage field
    partial_token_usage_result = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="Hello, world!"))]],
        llm_output={
            "token_usage": {"input_tokens": 15},  # missing output_tokens
            "model_name": "mistral-small-2503",
        },
    )
    token_usage = get_token_usage_for_azure_ai(partial_token_usage_result)
    assert token_usage == TokenUsage(
        input_tokens=15, output_tokens=0, model="mistral-small-2503"
    )


def test_cost_callback_handler():
    cost_cb = CostCallbackHandler(token_usage_parser=get_token_usage_for_openai)
    cost_cb.on_llm_end(openai_llm_result)

    # cost
    assert cost_cb.total_tokens() == TokenUsage(
        input_tokens=10, output_tokens=10, model="gpt-4o"
    )

    assert cost_cb.total_cost(0.1) == 2.0
    assert (
        cost_cb.total_cost(cost_per_input_token=0.1, cost_per_output_token=0.1) == 2.0
    )


def _chat_generation(metadata):
    return ChatGeneration(message=AIMessage(content="ok", response_metadata=metadata))


def test_anthropic_usage_sums_every_generation_group():
    llm_result = LLMResult(
        generations=[
            [
                _chat_generation(
                    {
                        "model": "claude-3-opus-20240229",
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    }
                )
            ],
            [
                _chat_generation(
                    {
                        "model": "claude-3-opus-20240229",
                        "usage": {"input_tokens": 20, "output_tokens": 7},
                    }
                )
            ],
        ]
    )

    assert get_token_usage_for_anthropic(llm_result) == TokenUsage(
        input_tokens=30, output_tokens=12, model="claude-3-opus-20240229"
    )


def test_bedrock_usage_sums_every_generation_group():
    llm_result = LLMResult(
        generations=[
            [
                _chat_generation(
                    {
                        "model_id": "us.meta.llama3-1-70b-instruct-v1:0",
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                )
            ],
            [
                _chat_generation(
                    {
                        "model_id": "us.meta.llama3-1-70b-instruct-v1:0",
                        "usage": {"prompt_tokens": 20, "completion_tokens": 7},
                    }
                )
            ],
        ]
    )

    assert get_token_usage_for_bedrock(llm_result) == TokenUsage(
        input_tokens=30, output_tokens=12, model="us.meta.llama3-1-70b-instruct-v1:0"
    )


@pytest.mark.parametrize(
    "models",
    [("claude-3-opus-20240229", None), (None, "claude-3-opus-20240229")],
)
def test_anthropic_usage_keeps_groups_without_model(models):
    def group(input_tokens, output_tokens, model):
        metadata = {
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}
        }
        if model:
            metadata["model"] = model
        return [_chat_generation(metadata)]

    llm_result = LLMResult(
        generations=[group(10, 5, models[0]), group(20, 7, models[1])]
    )

    assert get_token_usage_for_anthropic(llm_result) == TokenUsage(
        input_tokens=30, output_tokens=12, model="claude-3-opus-20240229"
    )


@pytest.mark.parametrize(
    "models",
    [
        ("us.meta.llama3-1-70b-instruct-v1:0", None),
        (None, "us.meta.llama3-1-70b-instruct-v1:0"),
    ],
)
def test_bedrock_usage_keeps_groups_without_model(models):
    def group(input_tokens, output_tokens, model):
        metadata = {
            "usage": {"prompt_tokens": input_tokens, "completion_tokens": output_tokens}
        }
        if model:
            metadata["model_id"] = model
        return [_chat_generation(metadata)]

    llm_result = LLMResult(
        generations=[group(10, 5, models[0]), group(20, 7, models[1])]
    )

    assert get_token_usage_for_bedrock(llm_result) == TokenUsage(
        input_tokens=30, output_tokens=12, model="us.meta.llama3-1-70b-instruct-v1:0"
    )


def test_usage_with_different_models_still_raises():
    llm_result = LLMResult(
        generations=[
            [
                _chat_generation(
                    {
                        "model": "model-a",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                )
            ],
            [
                _chat_generation(
                    {
                        "model": "model-b",
                        "usage": {"input_tokens": 1, "output_tokens": 1},
                    }
                )
            ],
        ]
    )

    with pytest.raises(ValueError, match="different models"):
        get_token_usage_for_anthropic(llm_result)
