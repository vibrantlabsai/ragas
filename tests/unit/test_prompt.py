import copy
import json
import typing as t

import numpy as np
import pytest
from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompt_values import StringPromptValue
from pydantic import BaseModel

from ragas.callbacks import RagasTracer
from ragas.exceptions import RagasOutputParserException
from ragas.llms.base import BaseRagasLLM
from ragas.prompt import PydanticPrompt, StringIO, StringPrompt
from ragas.run_config import RunConfig


class EchoLLM(BaseRagasLLM):
    def generate_text(  # type: ignore
        self,
        prompt: StringPromptValue,
        *args,
        **kwargs,
    ) -> LLMResult:
        return LLMResult(generations=[[Generation(text=prompt.to_string())]])

    async def agenerate_text(  # type: ignore
        self,
        prompt: StringPromptValue,
        *args,
        **kwargs,
    ) -> LLMResult:
        return LLMResult(generations=[[Generation(text=prompt.to_string())]])

    def is_finished(self, response: LLMResult) -> bool:
        return True


@pytest.mark.asyncio
async def test_string_prompt():
    echo_llm = EchoLLM(run_config=RunConfig())
    prompt = StringPrompt()
    assert await prompt.generate(data="hello", llm=echo_llm) == "hello"
    assert prompt.name == "string_prompt"


expected_generate_output_signature = """\
Please return the output in the following JSON format based on the StringIO model:
{
    "text": "str"
}\
"""


def test_process_fields():
    from enum import Enum

    from pydantic import BaseModel

    from ragas.prompt import PydanticPrompt, StringIO

    class Categories(str, Enum):
        science = "science"
        commerce = "commerce"
        agriculture = "agriculture"
        economics = "economics"

    class InputModel(BaseModel):
        category: Categories

    class JokeGenerator(PydanticPrompt[InputModel, StringIO]):
        instruction = "Generate a joke in the category of {category}."
        output_model = StringIO

    p = JokeGenerator()
    _ = p._generate_output_signature()

    # assert expected_generate_output_signature == generation


@pytest.mark.asyncio
async def test_pydantic_prompt_io():
    from ragas.prompt import PydanticPrompt, StringIO

    class Prompt(PydanticPrompt[StringIO, StringIO]):
        instruction = ""
        input_model = StringIO
        output_model = StringIO

    p = Prompt()
    assert p.input_model == StringIO
    assert p.output_model == StringIO

    assert p._generate_examples() == ""


def test_pydantic_prompt_examples():
    from ragas.prompt import PydanticPrompt

    class Prompt(PydanticPrompt[StringIO, StringIO]):
        instruction = ""
        input_model = StringIO
        output_model = StringIO
        examples = [
            (StringIO(text="hello"), StringIO(text="hello")),
            (StringIO(text="world"), StringIO(text="world")),
        ]

    _ = Prompt()
    # assert p.generate_examples() == "hello -> hello\nworld -> world"


def test_prompt_hash():
    from ragas.prompt import PydanticPrompt, StringIO

    class Prompt(PydanticPrompt[StringIO, StringIO]):
        instruction = "You are a helpful assistant."
        input_model = StringIO
        output_model = StringIO

    p = Prompt()
    p_copy = Prompt()
    assert hash(p) == hash(p_copy)
    assert p == p_copy
    p.instruction = "You are a helpful assistant. And some more"
    assert hash(p) != hash(p_copy)
    assert p != p_copy


def test_prompt_hash_in_ragas(fake_llm):
    # check with a prompt inside ragas
    from ragas.testset.synthesizers.multi_hop import MultiHopAbstractQuerySynthesizer

    synthesizer = MultiHopAbstractQuerySynthesizer(llm=fake_llm)
    prompts = synthesizer.get_prompts()
    for prompt in prompts.values():
        assert hash(prompt) == hash(prompt)
        assert prompt == prompt

    # change instruction and check if hash changes
    for prompt in prompts.values():
        old_prompt = copy.deepcopy(prompt)
        prompt.instruction = "You are a helpful assistant."
        assert hash(prompt) != hash(old_prompt)
        assert prompt != old_prompt


def test_prompt_save_load(tmp_path):
    from ragas.prompt import PydanticPrompt, StringIO

    class Prompt(PydanticPrompt[StringIO, StringIO]):
        instruction = "You are a helpful assistant."
        input_model = StringIO
        output_model = StringIO
        examples = [
            (StringIO(text="hello"), StringIO(text="hello")),
            (StringIO(text="world"), StringIO(text="world")),
        ]

    p = Prompt()
    file_path = tmp_path / "test_prompt.json"
    p.save(file_path)
    p1 = Prompt.load(file_path)
    assert hash(p) == hash(p1)
    assert p == p1


def test_prompt_save_load_language(tmp_path):
    from ragas.prompt import PydanticPrompt, StringIO

    class Prompt(PydanticPrompt[StringIO, StringIO]):
        instruction = "You are a helpful assistant."
        language = "spanish"
        input_model = StringIO
        output_model = StringIO
        examples = [
            (StringIO(text="hello"), StringIO(text="hello")),
            (StringIO(text="world"), StringIO(text="world")),
        ]

    p_spanish = Prompt()
    file_path = tmp_path / "test_prompt_spanish.json"
    p_spanish.save(file_path)
    p_spanish_loaded = Prompt.load(file_path)
    assert hash(p_spanish) == hash(p_spanish_loaded)
    assert p_spanish == p_spanish_loaded


def test_save_existing_prompt(tmp_path):
    from ragas.testset.synthesizers.prompts import ThemesPersonasMatchingPrompt

    p = ThemesPersonasMatchingPrompt()
    file_path = tmp_path / "test_prompt.json"
    p.save(file_path)
    p2 = ThemesPersonasMatchingPrompt.load(file_path)
    assert p == p2


def test_prompt_class_attributes():
    """
    We are using class attributes to store the prompt instruction and examples.
    We want to make sure there is no relationship between the class attributes
    and instance.
    """
    from ragas.testset.synthesizers.prompts import ThemesPersonasMatchingPrompt

    p = ThemesPersonasMatchingPrompt()
    p_another_instance = ThemesPersonasMatchingPrompt()
    assert p.instruction == p_another_instance.instruction
    assert p.examples == p_another_instance.examples
    p.instruction = "You are a helpful assistant."
    p.examples = []
    assert p.instruction != p_another_instance.instruction
    assert p.examples != p_another_instance.examples


@pytest.mark.asyncio
async def test_prompt_parse_retry():
    from ragas.exceptions import RagasOutputParserException
    from ragas.prompt import PydanticPrompt, StringIO

    class OutputModel(BaseModel):
        example: str

    class Prompt(PydanticPrompt[StringIO, OutputModel]):
        instruction = ""
        input_model = StringIO
        output_model = OutputModel

    echo_llm = EchoLLM(run_config=RunConfig())
    prompt = Prompt()
    with pytest.raises(RagasOutputParserException):
        await prompt.generate(
            data=StringIO(text="this prompt will be echoed back as invalid JSON"),
            llm=echo_llm,
        )


class ScriptedLLM(BaseRagasLLM):
    """Returns the given responses in order and records the prompts it was sent."""

    def __init__(self, *responses: str):
        super().__init__(run_config=RunConfig(max_retries=1))
        self.responses = list(responses)
        self.prompts: t.List[str] = []

    def generate_text(self, prompt, *args, **kwargs) -> LLMResult:  # type: ignore
        self.prompts.append(prompt.to_string())
        return LLMResult(generations=[[Generation(text=self.responses.pop(0))]])

    async def agenerate_text(self, prompt, *args, **kwargs) -> LLMResult:  # type: ignore
        return self.generate_text(prompt)

    def is_finished(self, response: LLMResult) -> bool:
        return True


class Claims(BaseModel):
    claims: t.List[str]


class ClaimsPrompt(PydanticPrompt[StringIO, Claims]):
    instruction = "Break the text into claims."
    input_model = StringIO
    output_model = Claims


GOOD_CLAIMS = '{"claims": ["the number is 6", "the number is 9"]}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "responses",
    [
        pytest.param([GOOD_CLAIMS], id="plain"),
        pytest.param([f"Here it is: {GOOD_CLAIMS} Done."], id="surrounding_text"),
        pytest.param(['{"claims": 6}', GOOD_CLAIMS], id="second_fix"),
    ],
)
async def test_fix_output_format_accepts_corrected_output(responses):
    llm = ScriptedLLM('{"claims": "not a list"}', *responses)
    tracer = RagasTracer()

    result = await ClaimsPrompt().generate(
        data=StringIO(text="6 or 9"), llm=llm, callbacks=[tracer]
    )

    assert result == Claims(claims=["the number is 6", "the number is 9"])
    assert llm.responses == []
    assert "not a list" in llm.prompts[1]
    assert ClaimsPrompt.instruction in llm.prompts[1]
    fix_runs = [r for r in tracer.traces.values() if r.name == "fix_output_format"]
    # each fix traces its own chain and the prompt nested in it
    assert len(fix_runs) == 2 * len(responses)
    assert all(run.outputs for run in fix_runs)
    # every fix request asks for the schema of the prompt being fixed
    schema = json.dumps(Claims.model_json_schema())
    for prompt in llm.prompts[1:]:
        assert schema in prompt.split("Now perform the same")[0]


@pytest.mark.asyncio
async def test_fix_output_format_with_text_field():
    llm = ScriptedLLM('{"txt": "hello"}', '{"text": "hello"}')

    class Prompt(PydanticPrompt[StringIO, StringIO]):
        instruction = "Return the text."
        input_model = StringIO
        output_model = StringIO

    result = await Prompt().generate(data=StringIO(text="hello"), llm=llm)

    assert result == StringIO(text="hello")
    assert llm.responses == []


@pytest.mark.asyncio
@pytest.mark.parametrize("retries_left", [0, 1, 3])
async def test_fix_output_format_stops_after_retries(retries_left):
    llm = ScriptedLLM(*['{"claims": 6}'] * 10)

    with pytest.raises(RagasOutputParserException):
        await ClaimsPrompt().generate(
            data=StringIO(text="6 or 9"), llm=llm, retries_left=retries_left
        )

    assert len(llm.prompts) == 1 + retries_left


def cosine_similarity(v1: t.List[float], v2: t.List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    v1_array = np.array(v1)
    v2_array = np.array(v2)
    return np.dot(v1_array, v2_array) / (
        np.linalg.norm(v1_array) * np.linalg.norm(v2_array)
    )


@pytest.mark.skip(reason="TODO: Implement embedding calculation")
def test_in_memory_example_store():
    from ragas.prompt import InMemoryExampleStore

    class FakeInputModel(BaseModel):
        text: str
        embedding: t.List[float]

    class FakeOutputModel(BaseModel):
        text: str

    from tests.conftest import EchoEmbedding

    store = InMemoryExampleStore(embeddings=EchoEmbedding())
    store.add_example(
        FakeInputModel(text="hello", embedding=[1, 2, 3]),
        FakeOutputModel(text="hello"),
    )
    store.add_example(
        FakeInputModel(text="world", embedding=[1, 2, 4]),
        FakeOutputModel(text="world"),
    )
    assert store.get_examples(FakeInputModel(text="hello", embedding=[1, 2, 3])) == [
        FakeOutputModel(text="hello")
    ]
