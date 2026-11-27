import os
import psycopg
from dotenv import load_dotenv
from similarity import embed

load_dotenv()

texts = [
    "Anställda har 25 dagars ledighet per år.",
    "Kontoret ligger på Lindholmen i Göteborg.",
    "Man får arbeta hemifrån två dagar i veckan.",
]

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    for text in texts: 
        conn.execute("INSERT INTO chunks (content, embedding) VALUES (%s, %s)", (text, str(embed(text))))