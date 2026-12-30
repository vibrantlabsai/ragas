from unittest.mock import patch

from tests.benchmarks import benchmark_testsetgen as benchmark


@patch.object(benchmark.TestsetGenerator, "from_langchain")
@patch.object(benchmark, "OpenAIEmbeddings")
@patch.object(benchmark, "ChatOpenAI")
def test_default_generator(chat, embed, factory):
    generator = benchmark.build_generator()

    chat.assert_called_once_with(model="gpt-4o")
    embed.assert_called_once_with()
    factory.assert_called_once_with(chat.return_value, embed.return_value)
    assert generator is factory.return_value


@patch.object(benchmark, "get_documents")
@patch.object(benchmark.TestsetGenerator, "from_langchain")
@patch.object(benchmark, "OpenAIEmbeddings")
@patch.object(benchmark, "ChatOpenAI")
def test_benchmark_model_overrides(chat, embed, factory, documents):
    benchmark.main(["--generator-model", "my-llm", "--embedding-model", "my-embedding"])

    chat.assert_called_once_with(model="my-llm")
    embed.assert_called_once_with(model="my-embedding")
    factory.assert_called_once_with(chat.return_value, embed.return_value)
    factory.return_value.generate_with_llamaindex_docs.assert_called_once_with(
        documents=documents.return_value, testset_size=50
    )
