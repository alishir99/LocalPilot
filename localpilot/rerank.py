"""Reranking with a cross-encoder.

Search (vector + keyword) is fast but rough: it compares the question and each chunk separately.
A cross-encoder reads the question and one chunk *together* and scores how well the chunk answers it.
That is too slow for the whole database, so we only use it to re-order the ~20 candidates search found."""
import os
from functools import cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from sentence_transformers import CrossEncoder  # noqa: E402


@cache
def load(model_name):
    """Load a model once and keep it in memory (the first call downloads it)."""
    return CrossEncoder(model_name, max_length=512)


def rerank(question, chunks, k, model_name):
    """Return the k chunks that best answer `question`, best first, each with a "score"."""
    if not chunks:
        return []
    scores = load(model_name).predict([(question, c["content"]) for c in chunks], show_progress_bar=False)
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [{**chunk, "score": float(score)} for score, chunk in ranked[:k]]
