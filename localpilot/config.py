"""All settings in one place. Each value comes from .env if it is set there, otherwise the default below."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # the project's .env, whatever folder we are started from

# Machine-specific: set these in .env
DATABASE_URL = os.environ["DATABASE_URL"]
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "bge-m3")  # if you change it, also change vector(1024) in schema.sql
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:4b")
DOCS_FOLDER = os.environ.get("DOCS_FOLDER", "data/docs")

# Tuning: the defaults work; override them in .env to experiment
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 200))
EMBED_BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", 64))
TOP_K = int(os.environ.get("TOP_K", 5))
SEARCH_CANDIDATES = int(os.environ.get("SEARCH_CANDIDATES", 20))
RRF_K = int(os.environ.get("RRF_K", 60))
RERANKER = os.environ.get("RERANKER", "")  # cross-encoder name to rerank with, e.g. BAAI/bge-reranker-v2-m3; empty = off