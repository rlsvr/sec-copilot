import pytest

from app.config import Settings
from app.errors import StorageError
from app.storage import collection_name, engine_args, write_index


def test_engine_args_bound_the_pool_and_the_statement_timeout():
    args = engine_args(15000)

    assert args["pool_size"] + args["max_overflow"] >= 40
    assert args["pool_timeout"] > 0
    assert args["pool_pre_ping"] is True
    assert args["connect_args"]["connect_timeout"] > 0
    assert args["connect_args"]["options"] == "-c statement_timeout=15000"


def test_collection_names_separate_models_that_sanitize_alike():
    base = Settings(_env_file=None, llm_provider="ollama")

    first = base.model_copy(update={"ollama_embedding_model": "model-a"})
    second = base.model_copy(update={"ollama_embedding_model": "model_a"})

    assert collection_name(first) != collection_name(second)


def test_write_index_rejects_mismatched_input_lengths():
    settings = Settings(_env_file=None, llm_provider="ollama")

    with pytest.raises(StorageError, match="length mismatch"):
        write_index(
            settings,
            texts=["text"],
            vectors=[[0.1], [0.2]],
            metadatas=[{}],
            ids=["id"],
            ids_by_document={"document": ["id"]},
        )
