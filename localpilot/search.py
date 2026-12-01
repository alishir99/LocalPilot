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


def search(question, k=config.TOP_K, candidates=config.SEARCH_CANDIDATES):
    """Hybrid search: the k best chunks for `question`, as dicts with path, page and content."""
    vector = str(embed(question))
    words = " | ".join(re.findall(r"\w+", question)) or "nothing"  # match ANY word of the question

    with psycopg.connect(config.DATABASE_URL) as conn:
        vector_ids = [row[0] for row in conn.execute(VECTOR_SQL, (vector, candidates))]
        keyword_ids = [row[0] for row in conn.execute(KEYWORD_SQL, (words, candidates))]

        scores = {}
        for ids in (vector_ids, keyword_ids):
            for position, chunk_id in enumerate(ids, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (config.RRF_K + position)
        best = sorted(scores, key=scores.get, reverse=True)[:k]

        rows = {row[0]: row for row in conn.execute(DETAILS_SQL, (best,))}

    return [{"path": rows[i][1], "page": rows[i][2], "content": rows[i][3]} for i in best]
