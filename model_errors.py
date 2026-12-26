"""Diagnostics for policy-blocked embedding runtime loads."""

from contextlib import contextmanager


class EmbeddingPolicyError(RuntimeError):
    """The OS refused to load a required embedding library."""


@contextmanager
def explain_embedding_policy():
    try:
        yield
    except OSError as exc:
        if getattr(exc, "winerror", None) != 4551:
            raise
        raise EmbeddingPolicyError(
            "Windows Application Control blocked the embedding runtime (WinError 4551). "
            "Keep Smart App Control and other application control policies enabled. "
            "Use a policy-approved compatible runtime and consult your administrator if needed. "
            "Embedding-dependent indexing and search are unavailable until this is resolved."
        ) from exc
