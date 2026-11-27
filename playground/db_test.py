import os
import psycopg
from dotenv import load_dotenv
from similarity import embed

load_dotenv()

texts = [
    "Reseräkning lämnas in via formulär TR-4512 senast den 5:e varje månad.",
    "Friskvårdsbidraget är 3000 kr per år.",
    "Utlägg för taxi ersätts via formulär TR-4519.",
]

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    for text in texts: 
        conn.execute("INSERT INTO chunks (content, embedding) VALUES (%s, %s)", (text, str(embed(text))))