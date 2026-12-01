import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

MAX_ATTEMPTS = 3


class State(TypedDict):
    request: str
    reply: str
    attempts: int
    feedback: str


def answer(state):
    """Fake answer agent: forgets the citation the first time, adds it once it gets feedback."""
    attempts = state.get("attempts", 0) + 1
    if state.get("feedback"):
        reply = "Self-attention relates positions in one sequence [1]."
    else:
        reply = "Self-attention relates positions in one sequence."
    print(f"   attempt {attempts}: {reply}")
    return {"reply": reply, "attempts": attempts}


def verify(state):
    """Verifier: plain code, no LLM. The answer must cite a source like [1]."""
    if re.search(r"\[\d+\]", state["reply"]):
        return {"feedback": ""}
    if state["attempts"] >= MAX_ATTEMPTS:
        return {"feedback": "", "reply": "I don't know."}
    return {"feedback": "Your answer has no citation. Add one like [1]."}


def after_verify(state):
    """Edge function: go back to answer if there is feedback, otherwise stop."""
    return "retry" if state["feedback"] else "done"


graph = StateGraph(State)
graph.add_node("answer", answer)
graph.add_node("verify", verify)

graph.add_edge(START, "answer")
graph.add_edge("answer", "verify")
graph.add_conditional_edges("verify", after_verify, {"retry": "answer", "done": END})

app = graph.compile()

print(app.invoke({"request": "What is self-attention?"}))