from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    file: str
    reply: str


def approve(state):
    """Pause the graph and ask the human. The value from Command(resume=...) comes back here."""
    print("   approve node starts")
    approved = interrupt(f"Open {state['file']}?")
    print("   approve node got:", approved)
    if approved:
        return {"reply": f"(would open) {state['file']}"}
    return {"reply": "Cancelled. Nothing was opened."}


graph = StateGraph(State)
graph.add_node("approve", approve)
graph.add_edge(START, "approve")
graph.add_edge("approve", END)

app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "1"}}
result = app.invoke({"file": "Master_Thesis_final_draft.pdf"}, config)
print("1st invoke returned:", result)

question = result["__interrupt__"][0].value
answer = input(f"{question} (yes/no) ")
result = app.invoke(Command(resume=answer == "yes"), config)
print("2nd invoke returned:", result)