"""Research mode: a planner splits a hard question, workers answer the parts in parallel,
a judge checks every part, rejected parts are retried, and a synthesizer writes the final answer.

Failure is expected, not exceptional. A worker can crash, time out, or return a bad answer;
the run still finishes and says clearly what it could not answer.

    python -m localpilot.research "How did Volvo's profit develop in 2025, and what risks does the report name?"
    python -m localpilot.research "..." --chaos 0.5        # make half of the workers fail on purpose
"""
import argparse
import json
import operator
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from localpilot import config
from localpilot.models import chat
from localpilot.rag import DONT_KNOW, answer, cited_numbers, citation_problem


def merge(old, new):
    return {**old, **new}


class State(TypedDict):
    question: str
    chaos: float
    plan: list
    results: Annotated[list, operator.add]  # every worker attempt adds one record; parallel workers merge here
    verdicts: Annotated[dict, merge]  # sub-question index -> the judge's latest verdict
    answer: str
    sources: list
    missing: list


class WorkerInput(TypedDict):
    i: int
    sub_question: str
    attempt: int
    feedback: str
    chaos: float


# ---------- planner ----------

PLAN_PROMPT = f"""Split the user's question into the sub-questions needed to answer it from their documents.
- Each sub-question must be answerable on its own, by searching the documents once.
- A simple question needs only one sub-question (the question itself). Never more than {config.MAX_SUBQUESTIONS}.
- Keep the user's language. Reply as JSON."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {"sub_questions": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "required": ["sub_questions"],
}


def plan(state):
    """Planner agent. If planning fails, fall back to answering the question as one part."""
    try:
        reply = json.loads(chat([{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": state["question"]}],
                                schema=PLAN_SCHEMA, model=config.PLANNER_MODEL))
        parts = [q.strip() for q in reply["sub_questions"] if q.strip()][:config.MAX_SUBQUESTIONS]
    except Exception:
        parts = []
    return {"plan": parts or [state["question"]]}


def assign_workers(state):
    """One worker per sub-question, all started at once with Send."""
    return [Send("worker", {"i": i, "sub_question": q, "attempt": 1, "feedback": "", "chaos": state["chaos"]})
            for i, q in enumerate(state["plan"])]


# ---------- worker ----------

def inject_failure(chance):
    """Fault injection: with probability `chance`, pick a way to fail, otherwise None."""
    if random.random() >= chance:
        return None
    return random.choice(["crash", "timeout", "hallucination"])


def worker(task: WorkerInput):
    """Worker agent: answers one sub-question with RAG. Never raises: a failure becomes a 'failed' record."""
    record = {"i": task["i"], "sub_question": task["sub_question"], "attempt": task["attempt"],
              "status": "ok", "answer": "", "sources": [], "error": "", "injected": ""}
    start = time.perf_counter()
    failure = inject_failure(task["chaos"])
    try:
        if failure == "crash":
            raise RuntimeError("simulated crash (fault injection)")
        if failure == "timeout":
            raise TimeoutError(f"simulated timeout after {config.WORKER_TIMEOUT} s (fault injection)")

        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(answer, task["sub_question"], None, task["feedback"])
        try:
            reply, sources = future.result(timeout=config.WORKER_TIMEOUT)
        except FutureTimeout:
            raise TimeoutError(f"no answer within {config.WORKER_TIMEOUT} s") from None
        finally:
            pool.shutdown(wait=False)  # ponytail: a timed-out call keeps running in the background; Ollama has no cancel

        if failure == "hallucination":
            reply = "The answer is clearly 42, as is well known."  # confident, uncited: the judge must catch this
        record.update(answer=reply, sources=sources)
    except Exception as error:
        record.update(status="failed", error=str(error))
    record["injected"] = failure or ""
    record["seconds"] = round(time.perf_counter() - start, 1)
    return {"results": [record]}


# ---------- judge ----------

JUDGE_PROMPT = """You are a strict judge. You get a question, an answer, and the sources the answer cites.
Score how well the answer answers the question using ONLY those sources:
5 = fully answered and every claim is supported, 3 = partly answered or partly supported, 1 = wrong or unsupported.
Reply as JSON with a short reason."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5}, "reason": {"type": "string"}},
    "required": ["score", "reason"],
}
PASS_SCORE = 3


def latest(results):
    """The newest attempt for each sub-question."""
    newest = {}
    for r in results:
        if r["i"] not in newest or r["attempt"] > newest[r["i"]]["attempt"]:
            newest[r["i"]] = r
    return newest


def judge_one(r):
    """Judge one worker result: plain-code checks first (cheap, certain), then an LLM for meaning."""
    if r["status"] == "failed":
        return {"accepted": False, "reason": r["error"], "score": None}
    if r["answer"].strip() == DONT_KNOW:
        return {"accepted": False, "no_answer": True, "reason": "the documents do not answer this part", "score": None}
    problem = citation_problem(r["answer"], len(r["sources"]))
    if problem:
        return {"accepted": False, "reason": problem, "score": None}

    cited = "\n\n".join(f"[{n}] {r['sources'][n - 1]['content']}" for n in cited_numbers(r["answer"]))
    try:
        verdict = json.loads(chat([
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"Question: {r['sub_question']}\n\nAnswer: {r['answer']}\n\nSources:\n{cited}"},
        ], schema=JUDGE_SCHEMA, model=config.JUDGE_MODEL))
    except Exception as error:  # the judge itself failed: accept what passed the code checks, but say so
        return {"accepted": True, "score": None, "reason": f"judge unavailable ({error}); passed the citation checks"}
    return {"accepted": verdict["score"] >= PASS_SCORE, "score": verdict["score"], "reason": verdict["reason"]}


def judge(state):
    """Judge agent: score every new result. Rejected parts get a retry while attempts remain."""
    verdicts = {}
    for i, r in latest(state["results"]).items():
        if state["verdicts"].get(i, {}).get("attempt") == r["attempt"]:
            continue  # already judged
        v = judge_one(r)
        v["attempt"] = r["attempt"]
        v["retry"] = not v["accepted"] and not v.get("no_answer") and r["attempt"] < config.WORKER_ATTEMPTS
        verdicts[i] = v
    return {"verdicts": verdicts}


def after_judge(state):
    """Retry the rejected parts (with the judge's reason as feedback), or move on to the final answer."""
    retries = [Send("worker", {"i": i, "sub_question": state["plan"][i], "attempt": v["attempt"] + 1,
                               "feedback": v["reason"], "chaos": state["chaos"]})
               for i, v in state["verdicts"].items() if v["retry"]]
    return retries or "synthesize"


# ---------- synthesizer ----------

SYNTH_PROMPT = """Combine the partial answers into one clear answer to the main question.
- Use ONLY facts from the partial answers. Keep every citation like [3] exactly as written.
- Answer in the language of the main question. Be concise; use short paragraphs or bullets."""


def renumber(accepted):
    """Give the cited sources of all parts one shared numbering, and rewrite each part's [n] to match."""
    sources, index, parts = [], {}, []
    for r in accepted:
        mapping = {}
        for n in cited_numbers(r["answer"]):
            s = r["sources"][n - 1]
            key = (s["path"], s["page"], s["content"][:80])
            if key not in index:
                index[key] = len(sources) + 1
                sources.append(s)
            mapping[n] = index[key]
        text = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping[int(m.group(1))]}]", r["answer"])
        parts.append((r["sub_question"], text))
    return parts, sources


def synthesize(state):
    """Synthesizer agent. If the LLM breaks the citations, fall back to listing the parts as they are."""
    newest = latest(state["results"])
    accepted = [newest[i] for i in sorted(newest) if state["verdicts"].get(i, {}).get("accepted")]
    missing = [state["plan"][i] for i in sorted(newest) if not state["verdicts"].get(i, {}).get("accepted")]
    if not accepted:
        return {"answer": DONT_KNOW, "sources": [], "missing": missing}

    parts, sources = renumber(accepted)
    fallback = "\n\n".join(f"**{q}**\n{text}" for q, text in parts)
    if len(parts) == 1:
        return {"answer": parts[0][1], "sources": sources, "missing": missing}
    try:
        combined = chat([
            {"role": "system", "content": SYNTH_PROMPT},
            {"role": "user", "content": f"Main question: {state['question']}\n\nPartial answers:\n\n{fallback}"},
        ])
        if citation_problem(combined, len(sources)) or DONT_KNOW in combined:
            combined = fallback
    except Exception:
        combined = fallback
    return {"answer": combined, "sources": sources, "missing": missing}


# ---------- graph ----------

def build_graph():
    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("worker", worker)
    graph.add_node("judge", judge)
    graph.add_node("synthesize", synthesize)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", assign_workers, ["worker"])
    graph.add_edge("worker", "judge")
    graph.add_conditional_edges("judge", after_judge, ["worker", "synthesize"])
    graph.add_edge("synthesize", END)
    return graph.compile(checkpointer=InMemorySaver())


def run(graph, question, chaos=config.CHAOS, on_event=print):
    """Run one research question. `on_event(node, update)` sees every step as it finishes."""
    run_config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    start = {"question": question, "chaos": chaos, "results": [], "verdicts": {}}
    for update in graph.stream(start, run_config, stream_mode="updates"):
        for node, change in update.items():
            on_event(node, change)
    return graph.get_state(run_config).values


def print_event(node, change):
    if node == "plan":
        print("PLAN:", *[f"\n  {i + 1}. {q}" for i, q in enumerate(change["plan"])])
    elif node == "worker":
        r = change["results"][0]
        tag = f" [injected: {r['injected']}]" if r["injected"] else ""
        print(f"WORKER {r['i'] + 1} attempt {r['attempt']}: {r['status']}{tag} ({r['seconds']} s) {r['error']}")
    elif node == "judge":
        for i, v in sorted(change["verdicts"].items()):
            state = "accepted" if v["accepted"] else ("retry" if v["retry"] else "rejected")
            score = f" score {v['score']}/5" if v["score"] else ""
            print(f"JUDGE {i + 1}: {state}{score} - {v['reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Research mode: plan, parallel workers, judge, synthesize.")
    parser.add_argument("question")
    parser.add_argument("--chaos", type=float, default=config.CHAOS, help="0-1, chance a worker fails on purpose")
    args = parser.parse_args()
    final = run(build_graph(), args.question, args.chaos, print_event)
    print("\nANSWER:\n" + final["answer"])
    if final["sources"]:
        print("\nSources:")
        for n, s in enumerate(final["sources"], start=1):
            print(f"  [{n}] {Path(s['path']).name}, page {s['page']}")
    if final["missing"]:
        print("\nCould not answer:", *[f"\n  - {q}" for q in final["missing"]])
