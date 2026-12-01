import os
from pathlib import Path

import psycopg
from mcp.server import MCPServer

from localpilot import config
from localpilot.search import search

ROOT = Path(__file__).resolve().parent.parent  # the project folder; file paths in the database are relative to it

mcp = MCPServer("LocalPilot")


@mcp.tool()
def search_documents(query: str) -> list[dict]:
    """Search the user's local documents (PDFs and notes) by meaning and keywords.
    Returns the most relevant text passages with their file path and page number.
    Use it for any question about the user's own files, and cite the file and page in your answer."""
    return search(query)


@mcp.tool()
def open_file(path: str) -> str:
    """Open one of the user's indexed documents in its default program (e.g. a PDF viewer).
    `path` must be a file path exactly as returned by search_documents."""
    with psycopg.connect(config.DATABASE_URL) as conn:
        known = conn.execute("SELECT 1 FROM files WHERE path = %s", (path,)).fetchone()
    if not known:
        return f"Refused: {path} is not an indexed document."
    os.startfile(ROOT / path)
    return f"Opened {Path(path).name}."


if __name__ == "__main__":
    mcp.run()