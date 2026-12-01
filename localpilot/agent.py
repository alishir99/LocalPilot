import json
import os
import re
import uuid
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from localpilot.models import chat
from localpilot.rag import answer
from localpilot.search import search

MAX_ATTEMPTS = 2

ROUTER_PROMPT = """Classify the user's request into exactly one intent:
- "question": asks about the content of their documents (facts, numbers, explanations)
- "find": wants to know which file contains something, or to list files
- "open": wants a file opened
- "other": anything else
Reply as JSON."""

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"enum": ["question", "find", "open", "other"]}},
    "required": ["intent"],
}


class State(TypedDict):
    request: str
    intent: str
    sources: list
    reply: str
    feedback: str
    attempts: int
    file: str
    cited: list
    files: list


# ---------- nodes: each takes the state and returns only the keys it changes ----------

def route(state):
    """Router agent: decide what kind of request this is."""
    reply = chat(
        [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": state["request"]}],
        schema=ROUTER_SCHEMA,
    )
    return {"intent": json.loads(reply)["intent"]}


def answer_question(state):
    """Answer agent: RAG answer with citations. On a retry it gets the verifier's feedback."""
    reply, sources = answer(state["request"], state.get("sources"), state.get("feedback", ""))
    return {"reply": reply, "sources": sources, "attempts": state.get("attempts", 0) + 1}


def verify(state):
    """Verifier: plain code, no LLM. Rejects answers without valid citations."""
    reply, count = state["reply"].strip(), len(state["sources"])
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", reply)]

    if reply == "I don't know.":
        problem = ""
    elif "I don't know" in reply:
        problem = "Do not mix an answer with 'I don't know'. Either answer with citations, or reply exactly: I don't know."
    elif not cited:
        problem = "Your answer has no citations. Cite a source like [1] after every claim, or reply exactly: I don't know."
    elif any(n < 1 or n > count for n in cited):
        problem = f"You cited a source that does not exist. Only use [1] to [{count}]."
    else:
        problem = ""

    if problem and state["attempts"] >= MAX_ATTEMPTS:
        return {"feedback": "", "reply": "I don't know.", "cited": []}  # still wrong after retries: refuse rather than guess
    if problem:
        return {"feedback": problem}
    return {"feedback": "", "cited": sorted(set(cited))}


def find_files(state):
    """Find agent: list the files most relevant to the request."""
    paths = list(dict.fromkeys(s["path"] for s in search(state["request"], k=10)))[:5]
    return {"files": paths, "reply": "Most relevant files:\n" + "\n".join(f"  - {Path(p).name}" for p in paths)}


def pick_file(state):
    """Action agent, step 1: choose which file to open."""
    return {"file": search(state["request"], k=1)[0]["path"]}


def approve_and_open(state):
    """Action agent, step 2: ask the human first, and only then open the file."""
    approved = interrupt(f"Open {Path(state['file']).name}?")
    if not approved:
        return {"reply": "Cancelled. Nothing was opened."}
    os.startfile(Path(state["file"]).resolve())  # Windows: open with its default program
    return {"reply": f"Opened {Path(state['file']).name}."}


def other(state):
    return {"reply": "I can answer questions about your files, find files, or open them."}


# ---------- edges: which node runs next ----------

def after_route(state):
    return state["intent"]


def after_verify(state):
    return "retry" if state["feedback"] else "done"


def build_graph():
    graph = StateGraph(State)
    graph.add_node("route", route)
    graph.add_node("answer", answer_question)
    graph.add_node("verify", verify)
    graph.add_node("find", find_files)
    graph.add_node("pick_file", pick_file)
    graph.add_node("approve", approve_and_open)
    graph.add_node("other", other)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route", after_route, {"question": "answer", "find": "find", "open": "pick_file", "other": "other"}
    )
    graph.add_edge("answer", "verify")
    graph.add_conditional_edges("verify", after_verify, {"retry": "answer", "done": END})
    graph.add_edge("pick_file", "approve")
    for node in ("find", "approve", "other"):
        graph.add_edge(node, END)

    return graph.compile(checkpointer=InMemorySaver())


def run(graph, request, ask=input):
    """Run one request through the graph. `ask` is called when the graph needs a yes/no from the human."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"request": request}, config)
    while "__interrupt__" in result:
        question = result["__interrupt__"][0].value
        approved = ask(f"{question} (yes/no) ").strip().lower().startswith("y")
        result = graph.invoke(Command(resume=approved), config)
    lines = [f"  [{n}] {Path(result['sources'][n - 1]['path']).name}, page {result['sources'][n - 1]['page']}"
             for n in result.get("cited", [])]
    return result["reply"] + ("\n\nSources:\n" + "\n".join(lines) if lines else "")


if __name__ == "__main__":
    graph = build_graph()
    print("LocalPilot. Ask about your files, or type 'exit'.")
    while (request := input("\n> ").strip()) not in ("", "exit"):
        print(run(graph, request))