"""Retrieval evaluation: how often does search put the right page at the top?

    python -m localpilot.eval generate          # let the LLM write questions from random chunks
    python -m localpilot.eval run               # compare search setups on all questions
    python -m localpilot.eval run --only hybrid,hybrid+rerank

Questions live in data/eval/*.jsonl, one per line:
    {"question": "...", "file": "report.pdf", "pages": [39], "source": "synthetic" | "manual"}
A search result counts as correct when it comes from that file and one of those pages."""
import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import psycopg

from localpilot import config
from localpilot.models import chat
from localpilot.search import search

EVAL_DIR = Path(config.DOCS_FOLDER).parent / "eval"
REPORT = Path(__file__).resolve().parent.parent / "docs" / "eval-results.md"
K = 10  # how deep we look in each result list

SMALL_RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
LARGE_RERANKER = "BAAI/bge-reranker-v2-m3"
SETUPS = {
    "vector": {"mode": "vector", "rerank": ""},
    "keyword": {"mode": "keyword", "rerank": ""},
    "hybrid": {"mode": "hybrid", "rerank": ""},
    "hybrid+rerank": {"mode": "hybrid", "rerank": SMALL_RERANKER},
    "hybrid+rerank-large": {"mode": "hybrid", "rerank": LARGE_RERANKER},
}


# ---------- metrics: `found` is a list of (file, page) in ranked order, `gold` a set of (file, page) ----------

def first_hit(found, gold):
    """1-based rank of the first correct page, or None."""
    return next((rank for rank, item in enumerate(found, start=1) if item in gold), None)


def hit_at(found, gold, k):
    rank = first_hit(found[:k], gold)
    return 1.0 if rank else 0.0


def reciprocal_rank(found, gold):
    rank = first_hit(found, gold)
    return 1 / rank if rank else 0.0


def recall_at(found, gold, k):
    return len(gold & set(found[:k])) / len(gold)


def ndcg_at(found, gold, k):
    """Rewards correct pages near the top more than lower down. 1.0 = perfect order."""
    dcg = sum(1 / math.log2(rank + 1) for rank, item in enumerate(found[:k], start=1) if item in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal


def pages(chunks):
    """(file, page) of each chunk, without repeats: two chunks from the same page count once."""
    return list(dict.fromkeys((Path(c["path"]).name, c["page"]) for c in chunks))


# ---------- generate questions ----------

QUESTION_PROMPT = """You write test questions for a search engine.
Read the passage and write ONE specific question that this passage answers.
- Ask like a real user who has NOT seen the passage. Do not copy long phrases from it.
- Write the question in the same language as the passage.
- If the passage has no clear fact to ask about (a table of contents, references, a broken table), set usable to false."""

QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"usable": {"type": "boolean"}, "question": {"type": "string"}},
    "required": ["usable", "question"],
}


def generate(per_file, seed):
    """Pick random readable chunks from each file and let the LLM write a question for each."""
    random.seed(seed)
    with psycopg.connect(config.DATABASE_URL) as conn:
        rows = conn.execute("""
            SELECT f.path, c.page, c.content FROM chunks c JOIN files f ON f.id = c.file_id
            WHERE length(c.content) > 400
        """).fetchall()

    by_file = {}
    for path, page, content in rows:
        letters = sum(ch.isalpha() for ch in content) / len(content)
        if letters > 0.6:  # skip tables of numbers and broken text
            by_file.setdefault(Path(path).name, []).append((page, content))

    questions = []
    for name, chunks in sorted(by_file.items()):
        for page, content in random.sample(chunks, min(per_file * 2, len(chunks))):
            if sum(q["file"] == name for q in questions) >= per_file:
                break
            reply = json.loads(chat([
                {"role": "system", "content": QUESTION_PROMPT},
                {"role": "user", "content": content},
            ], schema=QUESTION_SCHEMA))
            if reply["usable"] and len(reply["question"]) > 15:
                questions.append({"question": reply["question"], "file": name, "pages": [page], "source": "synthetic"})
                print(f"  {name} p.{page}: {reply['question']}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / "synthetic.jsonl"
    out.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n", encoding="utf-8")
    print(f"Wrote {len(questions)} questions to {out}")


# ---------- run the comparison ----------

def load_questions():
    questions = []
    for path in sorted(EVAL_DIR.glob("*.jsonl")):
        questions += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return questions


def evaluate(setup, questions):
    """Run every question through one search setup and average the metrics."""
    search("warm up", k=K, **setup)  # load models first, so the timing below is fair
    rows = []
    for q in questions:
        gold = {(q["file"], page) for page in q["pages"]}
        start = time.perf_counter()
        found = pages(search(q["question"], k=K, **setup))
        rows.append({
            "source": q["source"],
            "hit@1": hit_at(found, gold, 1),
            "hit@5": hit_at(found, gold, 5),
            "recall@5": recall_at(found, gold, 5),
            "mrr": reciprocal_rank(found, gold),
            "ndcg@10": ndcg_at(found, gold, K),
            "ms": (time.perf_counter() - start) * 1000,
        })
    return rows


def summarize(rows):
    metrics = ["hit@1", "hit@5", "recall@5", "mrr", "ndcg@10"]
    summary = {m: statistics.mean(r[m] for r in rows) for m in metrics}
    times = sorted(r["ms"] for r in rows)
    summary["ms_mean"] = statistics.mean(times)
    summary["ms_p95"] = times[min(len(times) - 1, math.ceil(0.95 * len(times)) - 1)]
    return summary


def table(results, count):
    lines = [
        f"| Setup ({count} questions) | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@10 | Mean ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, s in results.items():
        lines.append(f"| {name} | {s['hit@1']:.2f} | {s['hit@5']:.2f} | {s['recall@5']:.2f} | {s['mrr']:.2f} | "
                     f"{s['ndcg@10']:.2f} | {s['ms_mean']:.0f} | {s['ms_p95']:.0f} |")
    return "\n".join(lines)


def run(only):
    questions = load_questions()
    if not questions:
        raise SystemExit(f"No questions in {EVAL_DIR}. Run: python -m localpilot.eval generate")
    sources = sorted({q["source"] for q in questions})
    print(f"{len(questions)} questions ({', '.join(f'{s}: {sum(q['source'] == s for q in questions)}' for s in sources)})")

    results, by_source = {}, {s: {} for s in sources}
    for name in only or SETUPS:
        print(f"Running {name}...", flush=True)
        rows = evaluate(SETUPS[name], questions)
        results[name] = summarize(rows)
        for s in sources:
            by_source[s][name] = summarize([r for r in rows if r["source"] == s])

    report = [f"# Retrieval evaluation\n\nRun {datetime.now():%Y-%m-%d %H:%M}, "
              f"top-{K} results, {config.SEARCH_CANDIDATES} candidates before reranking.\n",
              "## All questions\n", table(results, len(questions))]
    for s in sources:
        n = sum(q["source"] == s for q in questions)
        report += [f"\n## {s.capitalize()} questions only\n", table(by_source[s], n)]
    text = "\n".join(report) + "\n"
    print("\n" + text)

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(text, encoding="utf-8")
    (EVAL_DIR / "results").mkdir(exist_ok=True)
    (EVAL_DIR / "results" / f"{datetime.now():%Y%m%d-%H%M}.json").write_text(
        json.dumps({"all": results, "by_source": by_source}, indent=2), encoding="utf-8")
    print(f"Saved {REPORT}")


def self_test():
    """Check the metrics on a hand-made example before trusting them."""
    gold = {("a.pdf", 3)}
    found = [("b.pdf", 1), ("a.pdf", 3), ("c.pdf", 9)]
    assert first_hit(found, gold) == 2
    assert hit_at(found, gold, 1) == 0.0 and hit_at(found, gold, 5) == 1.0
    assert reciprocal_rank(found, gold) == 0.5
    assert recall_at(found, {("a.pdf", 3), ("a.pdf", 4)}, 5) == 0.5
    assert abs(ndcg_at(found, gold, 10) - 1 / math.log2(3)) < 1e-9
    assert ndcg_at([("a.pdf", 3)], gold, 10) == 1.0
    assert pages([{"path": "x/a.pdf", "page": 3}, {"path": "x/a.pdf", "page": 3}]) == [("a.pdf", 3)]


if __name__ == "__main__":
    self_test()
    parser = argparse.ArgumentParser(description="Evaluate LocalPilot's search.")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="write synthetic questions from random chunks")
    gen.add_argument("--per-file", type=int, default=8)
    gen.add_argument("--seed", type=int, default=42)
    ran = sub.add_parser("run", help="compare search setups")
    ran.add_argument("--only", help=f"comma-separated, from: {', '.join(SETUPS)}")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.per_file, args.seed)
    else:
        run(args.only.split(",") if args.only else None)
