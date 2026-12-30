"""Compare testset generation with different OpenAI models.

Run with --help for model options. The default document source requires
llama-index-readers-semanticscholar. In a notebook, use build_generator()
with your own documents to compare models on the same input.
"""

import argparse
from typing import Optional, Sequence

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from ragas.testset.synthesizers.generate import TestsetGenerator

DEFAULT_GENERATOR_MODEL = "gpt-4o"


def build_generator(
    generator_model: str = DEFAULT_GENERATOR_MODEL,
    embedding_model: Optional[str] = None,
) -> TestsetGenerator:
    """Create a fresh generator, keeping the provider's default embedding model if omitted."""
    llm = ChatOpenAI(model=generator_model)
    embeddings = (
        OpenAIEmbeddings()
        if embedding_model is None
        else OpenAIEmbeddings(model=embedding_model)
    )
    return TestsetGenerator.from_langchain(llm, embeddings)


def get_documents():
    from llama_index.readers.semanticscholar import SemanticScholarReader

    return SemanticScholarReader().load_data(query="large language models", limit=10)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generator-model",
        default=DEFAULT_GENERATOR_MODEL,
        help="Chat model (default: %(default)s)",
    )
    parser.add_argument(
        "--embedding-model", help="Embedding model (default: OpenAIEmbeddings default)"
    )
    args = parser.parse_args(argv)
    generator = build_generator(args.generator_model, args.embedding_model)
    generator.generate_with_llamaindex_docs(documents=get_documents(), testset_size=50)


if __name__ == "__main__":
    main()
