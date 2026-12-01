from datetime import datetime, timezone
from pathlib import Path

import psycopg
import pymupdf

from localpilot.models import embed_many, config

SUPPORTED = {".pdf", ".txt", ".md"}


def read_file(path):
    """Return a list of (page, text). Page is 1, 2, 3... for PDFs and None for text files."""
    if path.suffix.lower() == ".pdf":
        with pymupdf.open(path) as doc:
            pages = [(number, page.get_text()) for number, page in enumerate(doc, start=1)]
    else:
        pages = [(None, path.read_text(encoding="utf-8", errors="ignore"))]
    # drop empty pages (e.g. scanned images) and NUL characters, which Postgres refuses
    return [(page, text.replace("\x00", "")) for page, text in pages if text.strip()]


def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Split text into pieces of about `size` characters, each overlapping the previous by `overlap`."""
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def index_folder(folder):
    """Index every supported file in `folder`: new and changed files are (re)indexed, unchanged
    files are skipped, and files deleted from disk are removed from the database."""
    paths = [p for p in Path(folder).rglob("*") if p.suffix.lower() in SUPPORTED]

    with psycopg.connect(config.DATABASE_URL) as conn:
        for path in paths:
            modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            row = conn.execute("SELECT id, modified_at FROM files WHERE path = %s", (str(path),)).fetchone()

            if row and row[1] == modified:
                print(f"unchanged  {path.name}")
                continue
            if row:
                conn.execute("DELETE FROM files WHERE id = %s", (row[0],))  # CASCADE removes its chunks

            pieces = [(page, chunk) for page, text in read_file(path) for chunk in chunk_text(text)]
            vectors = embed_many([chunk for _, chunk in pieces])

            file_id = conn.execute(
                "INSERT INTO files (path, modified_at) VALUES (%s, %s) RETURNING id",
                (str(path), modified),
            ).fetchone()[0]
            for (page, chunk), vector in zip(pieces, vectors):
                conn.execute(
                    "INSERT INTO chunks (file_id, page, content, embedding) VALUES (%s, %s, %s, %s)",
                    (file_id, page, chunk, str(vector)),
                )
            conn.commit()
            print(f"indexed    {path.name}: {len(pieces)} chunks")

        deleted = conn.execute(
            "DELETE FROM files WHERE NOT (path = ANY(%s)) RETURNING path", ([str(p) for p in paths],)
        ).fetchall()
        for (path,) in deleted:
            print(f"removed    {Path(path).name}")


if __name__ == "__main__":
    assert chunk_text("abcdefghij", size=4, overlap=1) == ["abcd", "defg", "ghij"]
    index_folder(config.DOCS_FOLDER)