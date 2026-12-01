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

## Research mode: planner, parallel workers, judge

For questions with several parts, one search is not enough: "How did Volvo's profit change, how many
people work there, and what does the Transformer use instead of recurrence?" touches three documents.
Research mode (the network button in the search bar, or `python -m localpilot.research "..."`) splits the work:

```
             ┌─▶ worker 1 ─┐
  planner ───┼─▶ worker 2 ─┼─▶ judge ──┬─▶ synthesizer ─▶ answer + "could not answer: ..."
   (Send)    └─▶ worker 3 ─┘    │      │
                   ▲            │      │
                   └── retry ───┘ (rejected parts only, once, with the judge's reason as feedback)
```

- **Planner** splits the question into at most 4 sub-questions (JSON schema). If planning fails, the question runs as one part.
- **Workers** run in parallel with LangGraph's `Send`; each is the RAG pipeline above with a timeout.
- **Judge** checks every part: plain-code citation checks first (cheap and certain), then an LLM scores 1–5 whether the
  cited sources support the answer. Below 3 is rejected and retried once with the reason as feedback.
- **Synthesizer** merges the accepted parts, renumbers their citations into one source list, and falls back to listing
  the parts as they are if the LLM breaks a citation.

**Why several agents here, and not one?** The parts are independent, so they can run in parallel, and each part gets
its own retrieval instead of one search that has to cover three topics. The judge gives every part a pass/fail,
which makes partial failure visible instead of hiding it inside one long answer.

### Failure is part of the design

| Failure | Where it happens | What the system does |
|---|---|---|
| Worker crashes | exception inside a worker | caught, marked failed with the reason, retried once |
| Worker hangs | no answer within `WORKER_TIMEOUT` | treated as a failure, retried once |
| Hallucination | confident answer without citations | the judge's code check rejects it, retried with feedback |
| Weak answer | cites sources that don't support it | the LLM judge scores it below 3, retried |
| Not in the documents | worker answers "I don't know" | not retried; listed under "could not answer" |
| Still failing after the retry | any of the above | the answer covers the parts that passed and names the parts that didn't |
| Planner or synthesizer fails | bad JSON, broken citations | fall back to one part / to the parts as written |

**Fault injection** makes this visible on demand: `CHAOS=0.3` in `.env`, `--chaos 0.6` on the command line, or the
"Fault injection" switch in the window makes each worker crash, time out or hallucinate at random. The window shows
one live card per worker (working, judging, accepted 5/5, retrying, failed) with the injected failure marked.
`python -m tests.test_research` checks the retry and reporting logic with fake workers, without Ollama.

### What testing it taught me

- **The judge was wrong because it saw too little.** It rejected "operating income SEK 48.5 billion" as unsupported:
  it was shown only the first 800 characters of each source, and the figure sits at the end of the chunk. It now gets whole chunks.
- **An LLM judge is not a fact checker.** It accepted "about 99,000 employees" and "89,839 employees" in one answer as
  "consistent". The code checks catch missing or invalid citations every time; meaning-level checks with a 4B judge are a
  score, not a guarantee. A larger `JUDGE_MODEL` is one setting away.
- **Parallel in the graph is not parallel on the GPU.** With one 4 GB GPU, Ollama runs most model calls one after another,
  so three workers finish in roughly the sum of their times. The graph is ready for more hardware without changes.
