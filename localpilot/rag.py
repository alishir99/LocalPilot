import sys
from pathlib import Path

from localpilot.models import chat
from localpilot.search import search

SYSTEM_PROMPT = """You answer questions using ONLY the numbered sources you are given.
Rules:
- After every claim, cite the source number in brackets, like [1] or [2].
- If the sources do not contain the answer, reply exactly: I don't know.
- Answer in the same language as the question. Be brief."""


def answer(question, sources=None, feedback=""):
    """Answer `question` from the indexed files. Returns (reply, sources).
    `feedback` explains why a previous answer was rejected, so the model can fix it."""
    sources = sources or search(question)
    context = "\n\n".join(
        f"[{n}] ({Path(s['path']).name}, page {s['page']})\n{s['content']}"
        for n, s in enumerate(sources, start=1)
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
    ]
    if feedback:
        messages.append({"role": "user", "content": f"Your previous answer was rejected: {feedback} Answer again."})
    return chat(messages), sources


if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    reply, sources = answer(question)
    print(reply)
    print("\nSources:")
    for n, s in enumerate(sources, start=1):
        print(f"  [{n}] {Path(s['path']).name}, page {s['page']}")