import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from localpilot.models import chat

ROUTER_PROMPT = """Classify the user's request into exactly one intent:
- "question": asks about the content of their documents
- "open": wants a file opened
Reply as JSON."""

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"enum": ["question", "open"]}},
    "required": ["intent"],
}


class State(TypedDict):
    request: str
    intent: str
    reply: str


def route(state):
    """Router: the LLM decides what kind of request this is."""
    reply = chat(
        [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": state["request"]}],
        schema=ROUTER_SCHEMA,
    )
    print("   LLM said:", reply)
    return {"intent": json.loads(reply)["intent"]}


def answer(state):
    return {"reply": f"(would answer) {state['request']}"}


def open_file(state):
    return {"reply": f"(would open a file for) {state['request']}"}


def after_route(state):
    """Edge function: read the state and return which way to go."""
    return state["intent"]


graph = StateGraph(State)
graph.add_node("route", route)
graph.add_node("answer", answer)
graph.add_node("open", open_file)

graph.add_edge(START, "route")
graph.add_conditional_edges("route", after_route, {"question": "answer", "open": "open"})
graph.add_edge("answer", END)
graph.add_edge("open", END)

app = graph.compile()

for request in ["What is self-attention?", "Open my master thesis", "Can you open my thesis?", "Kan du visa Volvos årsredovisning?"]:
    print(app.invoke({"request": request}))