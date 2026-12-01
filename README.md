# LocalPilot

A private AI agent on your PC. Press a hotkey, ask in plain language, and it finds
your files, answers with sources, and acts after your approval. 100% local: nothing
leaves your computer.

`Python · LangGraph · MCP · PostgreSQL + pgvector · Ollama`

> Work in progress.

## Requirements

- [Python 3.11+](https://www.python.org/downloads/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (runs the database)
- [Ollama](https://ollama.com/download) (runs the AI models)

## Install

```bash
git clone https://github.com/alishir99/localpilot.git
cd localpilot

python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env            # Windows   (macOS/Linux: cp .env.example .env)
# then open .env and set DOCS_FOLDER to the folder LocalPilot may read

ollama pull bge-m3
ollama pull qwen3.5:4b

docker compose up -d              # starts the database
```

## Run

```bash
python -m localpilot.indexer          # index the files in DOCS_FOLDER (run again after adding files)
python -m localpilot.ui               # the Spotlight window: Alt+Space anywhere to open it
python -m localpilot.agent            # the same agent in the terminal
python -m localpilot.eval run         # measure search quality (see below)
```

## Retrieval evaluation

Search quality is measured, not guessed. `python -m localpilot.eval` runs 43 questions with a
known correct file and page through five search setups and reports
Hit@k, Recall@k, MRR and nDCG@10 ([full results](docs/eval-results.md)).

- **32 synthetic questions**: the local LLM writes a question from a random chunk (`eval generate`).
- **11 hand-written questions**: paraphrased ("operating profit" for "operating income"),
  cross-language (a Swedish question about an English paper), and vague ("what is my thesis about?").

| Setup (43 questions) | Hit@1 | Hit@5 | MRR | nDCG@10 | Time per query |
|---|---|---|---|---|---|
| Vector (bge-m3) | 0.77 | 0.93 | 0.84 | 0.85 | 0.2 s |
| Keyword (Postgres full-text) | 0.51 | 0.72 | 0.59 | 0.63 | 0.04 s |
| Hybrid (RRF of both) | 0.72 | 0.93 | 0.80 | 0.82 | 0.14 s |
| Hybrid + small reranker (mMiniLM, 118M) | 0.72 | 0.95 | 0.83 | 0.85 | 2.1 s |
| Hybrid + large reranker (bge-reranker-v2-m3, 568M) | **0.88** | 0.93 | **0.90** | **0.90** | 22 s on CPU |

What the numbers say:

1. **Synthetic questions flatter vector search.** They reuse the chunk's own words, so vector search
   finds all of them in the top 5. On the hand-written questions, hybrid beats vector (Hit@1 0.64 vs 0.55):
   keywords rescue exact terms like numbers and names. A synthetic-only eval would have picked the wrong setup.
2. **The large reranker fixes ranking, not recall.** It lifts Hit@1 from 0.72 to 0.88, but Hit@5 stays at 0.93.
   The answer step reads the top 5 chunks, so today reranking barely changes the answers while adding 22 s.
   It pays off when sending fewer chunks to the LLM (faster answers, smaller context) or with a GPU to run it on.
   **Decision: reranking is off by default** (`RERANKER=` in `.env`).
3. **The small reranker is not worth its 2 s** here: small gains on synthetic questions, slightly worse on hand-written ones.
4. **Tried and not adopted:** removing English and Swedish stopwords from the keyword query improved keyword search
   (Hit@5 0.72 to 0.84) but lowered hybrid on the hand-written questions. With 11 such questions,
   one question is ±0.09, so the result is noise. More hand-written questions come before more tuning.
