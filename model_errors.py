"""Diagnostics for blocked embedding runtime loads."""

from contextlib import contextmanager


class EmbeddingPolicyError(RuntimeError):
    """An OS policy or remote rate limit blocked the embedding runtime."""


def _rate_limited(error):
    # Model loaders can wrap HTTP errors in OSError. Never parse or echo URLs.
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(getattr(error, "response", None), "status_code", None) == 429:
            return True
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return False


@contextmanager
def explain_embedding_policy():
    try:
        yield
    except Exception as exc:
        if _rate_limited(exc):
            raise EmbeddingPolicyError(
                "Model download rate limited (HTTP 429). Respect Retry-After and retry later. "
                "If a complete snapshot is already available, set RAG_MODEL to its local "
                "directory and HF_HUB_OFFLINE=1 before starting LoreKite."
            ) from exc
        if getattr(exc, "winerror", None) != 4551:
            raise
        raise EmbeddingPolicyError(
            "Windows Application Control blocked the embedding runtime (WinError 4551). "
            "Keep Smart App Control and other application control policies enabled. "
            "Use a policy-approved compatible runtime and consult your administrator if needed. "
            "Embedding-dependent indexing and search are unavailable until this is resolved."
        ) from exc
