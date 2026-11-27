import os
import psycopg
from dotenv import load_dotenv
from similarity import embed

load_dotenv()

question = "Hur många semesterdagar har jag?"
question_vector = str(embed(question))
sql_vector = """
    SELECT id, content   
    FROM chunks
    ORDER BY embedding <=> %s
    LIMIT 5
"""
sql_key = """
    SELECT id, content
    FROM chunks, plainto_tsquery('simple', %s) AS q
    WHERE to_tsvector('simple', content) @@ q
    ORDER BY ts_rank(to_tsvector('simple', content), q) DESC
    LIMIT 5
"""
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:

    vector_rows = conn.execute(sql_vector , (question_vector,)).fetchall()
    key_rows    = conn.execute(sql_key, (question,)).fetchall()


scores = {}
texts = {}
for position, (id, content) in enumerate(vector_rows, start=1):
    scores[id] = scores.get(id, 0) + 1 / (60 + position)
    texts[id] = content

for p, (id, content) in enumerate(key_rows, start=1): 
    scores[id] = scores.get(id,0)+1/(60+p)
    texts[id] = content

best = sorted(scores, key=scores.get, reverse=True)[:3]

for i in best: 
    print(round(scores[i],4), texts[i])