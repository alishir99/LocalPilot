import re

import psycopg

from localpilot import config
from localpilot.models import embed

VECTOR_SQL = """
    SELECT id FROM chunks
    ORDER BY embedding <=> %s
    LIMIT %s
"""

KEYWORD_SQL = """
    SELECT id FROM chunks, to_tsquery('simple', %s) AS q
    WHERE tsv @@ q
    ORDER BY ts_rank(tsv, q) DESC
    LIMIT %s
"""

DETAILS_SQL = """
    SELECT c.id, f.path, c.page, c.content
    FROM chunks c JOIN files f ON f.id = c.file_id
    WHERE c.id = ANY(%s)
"""


def vector_ids(conn, question, n):
    """Chunk ids closest in meaning to the question."""
    return [row[0] for row in conn.execute(VECTOR_SQL, (str(embed(question)), n))]


def keyword_ids(conn, question, n):
    """Chunk ids that contain any word of the question, best match first."""
    words = " | ".join(re.findall(r"\w+", question)) or "nothing"
    return [row[0] for row in conn.execute(KEYWORD_SQL, (words, n))]


def rrf(*rankings):
    """Reciprocal Rank Fusion: merge ranked id lists. An id scores 1/(RRF_K + position) in each list."""
    scores = {}
    for ids in rankings:
        for position, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (config.RRF_K + position)
    return sorted(scores, key=scores.get, reverse=True)


def fetch(conn, ids):
    """Turn chunk ids into dicts with id, path, page and content, keeping the order of `ids`."""
    rows = {row[0]: row for row in conn.execute(DETAILS_SQL, (ids,))}
    return [{"id": i, "path": rows[i][1], "page": rows[i][2], "content": rows[i][3]} for i in ids]


def search(question, k=config.TOP_K, mode="hybrid", rerank=None):
    """The k best chunks for `question`.
    mode: "vector", "keyword" or "hybrid" (both, merged with RRF).
    rerank: a cross-encoder model name to re-order the candidates; None uses config.RERANKER ("" = off)."""
    rerank = config.RERANKER if rerank is None else rerank
    n = config.SEARCH_CANDIDATES
    with psycopg.connect(config.DATABASE_URL) as conn:
        if mode == "vector":
            ids = vector_ids(conn, question, n)
        elif mode == "keyword":
            ids = keyword_ids(conn, question, n)
        else:
            ids = rrf(vector_ids(conn, question, n), keyword_ids(conn, question, n))
        chunks = fetch(conn, ids[:n])

    if rerank:
        from localpilot.rerank import rerank as rerank_chunks  # imported here: loading the model takes a few seconds
        return rerank_chunks(question, chunks, k, rerank)
    return chunks[:k]
