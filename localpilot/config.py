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

# Research mode (planner -> parallel workers -> judge -> synthesizer)
PLANNER_MODEL = os.environ.get("PLANNER_MODEL", CHAT_MODEL)
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", CHAT_MODEL)
MAX_SUBQUESTIONS = int(os.environ.get("MAX_SUBQUESTIONS", 4))
WORKER_ATTEMPTS = int(os.environ.get("WORKER_ATTEMPTS", 2))  # first try + retries
WORKER_TIMEOUT = int(os.environ.get("WORKER_TIMEOUT", 240))  # seconds
CHAOS = float(os.environ.get("CHAOS", 0))  # 0-1: chance that a worker fails on purpose, to demo failure handling
# Browser agent (phase 3): a goal in, it navigates web pages until the goal is met
BROWSER_MODEL = os.environ.get("BROWSER_MODEL") or CHAT_MODEL
BROWSER = os.environ.get("BROWSER", "msedge")  # msedge, chrome, firefox or webkit
BROWSER_HEADLESS = os.environ.get("BROWSER_HEADLESS", "0") == "1"
BROWSER_MAX_STEPS = int(os.environ.get("BROWSER_MAX_STEPS", 15))
BROWSER_PAGE_CHARS = int(os.environ.get("BROWSER_PAGE_CHARS", 6000))  # how much of a page the model sees
# Comma-separated sites the agent may visit (subdomains included). Empty = any http(s) site.
BROWSER_ALLOWED_SITES = [s.strip() for s in os.environ.get("BROWSER_ALLOWED_SITES", "").split(",") if s.strip()]
PLAYWRIGHT_MCP = "@playwright/mcp@0.0.86"  # pinned, so a new release can't change behaviour silently
