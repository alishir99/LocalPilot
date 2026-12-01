from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    request: str
    reply: str
    words: int


def shout(state):
    """Node 1: make the request upper case."""
    return {"reply": state["request"].upper()}


def count(state):
    """Node 2: count the words in the reply that node 1 made."""
    return {"words": len(state["reply"].split())}


graph = StateGraph(State)
graph.add_node("shout", shout)
graph.add_node("count", count)

graph.add_edge(START, "shout")
graph.add_edge("shout", "count")
graph.add_edge("count", END)

app = graph.compile()

result = app.invoke({"request": "hello local pilot"})
print(result)