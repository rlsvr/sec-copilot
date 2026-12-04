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


def _fake_engine(rows):
    class Result:
        def __init__(self, value):
            self.value = value

        def scalar_one(self):
            return self.value

    class Connection:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, statement, params=None):
            self.queries.append(str(statement))
            return Result(rows.pop(0))

    connection = Connection()

    class Engine:
        def connect(self):
            return connection

    return Engine(), connection


def test_collection_is_empty_treats_a_database_without_tables_as_empty(monkeypatch):
    from app import storage

    engine, connection = _fake_engine([False])
    monkeypatch.setattr(storage, "_engine", lambda *args: engine)

    assert storage.collection_is_empty(Settings(_env_file=None, llm_provider="ollama")) is True
    assert len(connection.queries) == 1


def test_collection_is_empty_checks_the_collection_once_tables_exist(monkeypatch):
    from app import storage

    engine, connection = _fake_engine([True, False])
    monkeypatch.setattr(storage, "_engine", lambda *args: engine)

    assert storage.collection_is_empty(Settings(_env_file=None, llm_provider="ollama")) is True
    assert len(connection.queries) == 2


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
