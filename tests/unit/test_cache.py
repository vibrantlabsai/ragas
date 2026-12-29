import asyncio
import hashlib
import json
import pickle
import typing as t

import instructor
import pytest
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from ragas import cacher
from ragas.cache import (
    CacheInterface,
    DiskCacheBackend,
    _find_generated_model,
    _generate_cache_key,
    _make_hashable,
)
from ragas.llms import LiteLLMStructuredLLM, llm_factory
from ragas.metrics import DiscreteMetric, NumericMetric, RankingMetric
from ragas.metrics.base import create_auto_response_model


@pytest.fixture(scope="function")
def temp_cache_dir(tmp_path):
    """Use a temporary directory for caching."""
    return str(tmp_path)


@pytest.fixture(scope="function")
def cache_backend(temp_cache_dir):
    """Provide a DiskCacheBackend instance with a temporary directory."""
    return DiskCacheBackend(cache_dir=temp_cache_dir)


def test_make_hashable():
    """Test that _make_hashable converts various objects into a hashable structure."""
    data = {"tuple": (1, 2), "list": [3, 4], "set": {5, 6}, "dict": {"a": 1, "b": 2}}
    result = _make_hashable(data)
    assert isinstance(result, tuple)
    assert len(result) == len(data)


def test_generate_cache_key():
    """Test that cache keys change when arguments or kwargs differ."""

    def sample_func(a, b):
        return a + b

    key1 = _generate_cache_key(sample_func, (1, 2), {})
    key2 = _generate_cache_key(sample_func, (2, 2), {})
    assert key1 != key2, "Cache keys should differ for different args"

    key3 = _generate_cache_key(sample_func, (1, 2), {"c": 3})
    assert key1 != key3, "Cache keys should differ if kwargs differ"


def test_generate_cache_key_bound_method():
    """Test that cache keys stay the same, when caching bound methods of different objects."""

    class Clazz:
        def __init__(self, irrelevant):
            self.irrelevant = irrelevant

        def sample_func(self, a, b):
            return a + b

    object = Clazz(irrelevant=1)
    object2 = Clazz(irrelevant=2)

    key1 = _generate_cache_key(object.sample_func, (1, 2), {})
    key2 = _generate_cache_key(object2.sample_func, (1, 2), {})
    assert key1 == key2, (
        "Cache keys should match even if the originating objects the methods are bound to are not the same, as long as the arguments match"
    )


def test_no_cache_backend():
    """Test that if no cache backend is provided, results are not cached."""
    call_count = {"count": 0}

    @cacher(cache_backend=None)
    def no_cache_func():
        call_count["count"] += 1
        return call_count["count"]

    # Each call should increment count since caching is disabled
    val1 = no_cache_func()
    val2 = no_cache_func()
    assert val2 == val1 + 1, "Without a cache backend, calls should not be cached."


def test_caching_with_cache_backend(cache_backend):
    """Test that providing a cache backend enables caching."""
    call_count = {"count": 0}

    @cacher(cache_backend=cache_backend)
    def expensive_function():
        call_count["count"] += 1
        return "expensive_result"

    # First call: should run the function
    result1 = expensive_function()
    assert result1 == "expensive_result"
    assert call_count["count"] == 1

    # Second call with same args: should return cached result, not increment call_count
    result2 = expensive_function()
    assert result2 == "expensive_result"
    assert call_count["count"] == 1, "Call count should not increase on cached result"


@pytest.mark.asyncio
async def test_async_caching_with_cache_backend(cache_backend):
    """Test that caching works for async functions when a backend is provided."""
    call_count = {"count": 0}

    @cacher(cache_backend=cache_backend)
    async def async_expensive_function(x):
        call_count["count"] += 1
        await asyncio.sleep(0.1)
        return x * 2

    # First call: should run the function
    result1 = await async_expensive_function(10)
    assert result1 == 20
    assert call_count["count"] == 1

    # Second call with same args: should return cached result
    result2 = await async_expensive_function(10)
    assert result2 == 20
    assert call_count["count"] == 1, "Should have come from cache"


@pytest.mark.filterwarnings("ignore:.*coroutine.*was never awaited:RuntimeWarning")
def test_caching_with_different_args(cache_backend):
    """Test that different arguments produce different cache entries."""
    call_count = {"count": 0}

    @cacher(cache_backend=cache_backend)
    def multiply(x, y):
        call_count["count"] += 1
        return x * y

    assert multiply(2, 3) == 6
    assert multiply(2, 3) == 6
    # Same arguments, should have cached
    assert call_count["count"] == 1

    # Different arguments, cache miss
    assert multiply(3, 3) == 9
    assert call_count["count"] == 2


class ModuleLevelResponse(BaseModel):
    value: str


class FakeJudge:
    """Answers OpenAI chat completion calls and counts them."""

    def __init__(self, *values):
        self.values = values
        self.calls = 0

    def create(self, **kwargs):
        content = json.dumps({"value": self.values[self.calls], "reason": "because"})
        self.calls += 1
        return ChatCompletion.model_validate(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
            }
        )

    async def acreate(self, **kwargs):
        return self.create(**kwargs)

    def llm(self, cache_dir, is_async=False, adapter="instructor"):
        client: t.Any = (AsyncOpenAI if is_async else OpenAI)(api_key="test")
        client.chat.completions.create = self.acreate if is_async else self.create
        cache = DiskCacheBackend(cache_dir=cache_dir)
        if adapter == "litellm":
            return LiteLLMStructuredLLM(
                client=instructor.from_openai(client, mode=instructor.Mode.JSON),
                model="gpt-4o-mini",
                provider="openai",
                cache=cache,
            )
        return llm_factory("gpt-4o-mini", client=client, cache=cache)


@pytest.mark.parametrize("adapter", ["instructor", "litellm"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "metric_class, allowed_values, value",
    [
        (DiscreteMetric, ["pass", "fail"], "pass"),
        (NumericMetric, (0.0, 1.0), 0.5),
        (RankingMetric, 2, ["b", "a"]),
    ],
)
def test_simple_llm_metrics_are_cached(
    temp_cache_dir, metric_class, allowed_values, value, is_async, adapter
):
    judge = FakeJudge(value)

    def score():
        # A later run has its own backend and its own generated response model.
        llm = judge.llm(temp_cache_dir, is_async=is_async, adapter=adapter)
        metric = metric_class(
            name="quality", allowed_values=allowed_values, prompt="Judge: {response}"
        )
        if is_async:
            return asyncio.run(metric.ascore(llm=llm, response="x"))
        return metric.score(llm=llm, response="x")

    first, second = score(), score()

    assert first.value == second.value == value
    assert first.reason == second.reason == "because"
    assert judge.calls == 1


@pytest.mark.parametrize("is_async", [False, True])
def test_metrics_with_different_allowed_values_do_not_share_answers(
    temp_cache_dir, is_async
):
    judge = FakeJudge("pass", "good")
    llm = judge.llm(temp_cache_dir, is_async=is_async)

    def score(allowed_values):
        metric = DiscreteMetric(
            name="quality", allowed_values=allowed_values, prompt="Judge: {response}"
        )
        if is_async:
            return asyncio.run(metric.ascore(llm=llm, response="x")).value
        return metric.score(llm=llm, response="x").value

    assert score(["pass", "fail"]) == "pass"
    assert score(["good", "bad"]) == "good"


class InMemoryBackend(CacheInterface):
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values[key]

    def set(self, key, value):
        self.values[key] = value

    def has_key(self, key):
        return key in self.values


class JSONBackend(InMemoryBackend):
    def get(self, key):
        return json.loads(self.values[key])

    def set(self, key, value):
        self.values[key] = json.dumps(value)


def test_custom_backend_receives_the_generated_model():
    model = create_auto_response_model("Generated", value=(str, ...))
    generate = cacher(InMemoryBackend())(lambda response_model: model(value="a"))

    assert generate(model) is generate(model)


def test_custom_backend_that_cannot_store_models_receives_the_fields():
    model = create_auto_response_model("Generated", value=(str, ...))
    answers = iter([model(value="a")])
    generate = cacher(JSONBackend())(lambda response_model: next(answers))

    assert generate(model) == model(value="a")
    assert generate(model) == model(value="a")


def test_other_results_of_calls_with_a_generated_model(cache_backend):
    model = create_auto_response_model("Generated", value=(str, ...))

    @cacher(cache_backend)
    def as_dict(response_model):
        return {"value": "a"}

    @cacher(cache_backend)
    def as_nothing(response_model):
        return None

    @cacher(cache_backend)
    def as_list(response_model):
        return [response_model(value="a")]

    assert as_dict(model) == as_dict(model) == {"value": "a"}
    assert as_nothing(model) is as_nothing(model) is None
    with pytest.raises(pickle.PicklingError):
        as_list(model)


def test_only_models_generated_by_ragas_change_the_cache_key():
    """Entries written before generated models could be cached must stay reachable."""

    class LocalResponse(BaseModel):
        value: str

    def key(model):
        args = ("p", model)
        return _generate_cache_key(
            json.dumps, args, {}, _find_generated_model(args, {})
        )

    def key_in_ragas_0_4_4(model):
        key_data = {"args": ["p", str(model)], "function": "dumps", "kwargs": []}
        return hashlib.sha256(json.dumps(key_data).encode("utf-8")).hexdigest()

    for model in (ModuleLevelResponse, LocalResponse, t.List[ModuleLevelResponse]):
        assert key(model) == key_in_ragas_0_4_4(model)

    generated = create_auto_response_model("Generated", value=(str, ...))
    assert key(generated) != key_in_ragas_0_4_4(generated)


def test_generated_models_are_keyed_by_fields_and_their_order():
    def key(*fields):
        model = create_auto_response_model(
            "Generated", **dict.fromkeys(fields, (str, ""))
        )
        return _generate_cache_key(create_auto_response_model, (), {}, model)

    assert key("verdict", "reason") == key("verdict", "reason")
    assert key("verdict", "reason") != key("reason", "verdict")
    assert key("verdict", "reason") != key("verdict")
