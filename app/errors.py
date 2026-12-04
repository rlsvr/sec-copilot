class RagError(Exception):
    """Base class for expected RAG failures."""


class ModelTimeoutError(RagError):
    pass


class ModelInvocationError(RagError):
    pass


class StorageError(RagError):
    pass
