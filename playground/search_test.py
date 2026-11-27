import os
import psycopg
from dotenv import load_dotenv
from similarity import embed

load_dotenv()

question = "Hur många semesterdagar har jag?"
question_vector = str(embed(question))
sql = """
    SELECT content, embedding <=> %s AS distance
    FROM chunks
    ORDER BY distance
    LIMIT 2
"""
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:

    rows = conn.execute(sql , (question_vector,)).fetchall()

for content, distance in rows:
    print(round(distance, 3), content)