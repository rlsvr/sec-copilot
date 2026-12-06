class RagError(Exception):
    """Base class for expected RAG failures."""


class ModelTimeoutError(RagError):
    pass


class ModelInvocationError(RagError):
    pass


class ModelRateLimitError(RagError):
    """The provider refused the call because a quota or rate limit was hit."""


class StorageError(RagError):
    pass
