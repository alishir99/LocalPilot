"""Failure handling in research mode, tested without Ollama or the database.
Fake workers fail in known ways; the graph must still finish and report what is missing.

    python -m tests.test_research
"""
import json

from localpilot import research
from localpilot.rag import DONT_KNOW

SOURCES = [{"path": "data/docs/a.pdf", "page": 1, "content": "Fact one."},
           {"path": "data/docs/b.pdf", "page": 2, "content": "Fact two."}]


def fake_answer(question, sources=None, feedback=""):
    if question == "flaky" and not feedback:
        raise RuntimeError("worker crashed")  # fails the first time, works on the retry
    if question == "bad":
        return "Confident but uncited.", SOURCES  # never cites: rejected twice, then reported missing
    if question == "unknown":
        return DONT_KNOW, SOURCES  # documents lack it: no retry, reported missing
    return f"{question} is answered [2].", SOURCES


def fake_chat(messages, schema=None, model=None):
    system = messages[0]["content"]
    if system == research.PLAN_PROMPT:
        return json.dumps({"sub_questions": ["good", "flaky", "bad", "unknown"]})
    if system == research.JUDGE_PROMPT:
        return json.dumps({"score": 4, "reason": "supported"})
    return "Combined: good [1] and flaky [1]."  # synthesizer


def test_failures_are_retried_and_reported():
    research.answer, research.chat = fake_answer, fake_chat
    final = research.run(research.build_graph(), "main question", chaos=0, on_event=lambda *_: None)

    attempts = {}
    for r in final["results"]:
        attempts.setdefault(r["sub_question"], []).append(r["status"])
    assert attempts["good"] == ["ok"]
    assert attempts["flaky"] == ["failed", "ok"]  # retried once, then accepted
    assert attempts["bad"] == ["ok", "ok"]  # retried once, still uncited
    assert attempts["unknown"] == ["ok"]  # "I don't know" is not retried

    assert final["missing"] == ["bad", "unknown"]
    assert final["answer"] == "Combined: good [1] and flaky [1]."
    assert [s["page"] for s in final["sources"]] == [2]  # both parts cited the same source: numbered once


def test_everything_fails():
    research.answer = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down"))
    research.chat = fake_chat
    final = research.run(research.build_graph(), "q", chaos=0, on_event=lambda *_: None)
    assert final["answer"] == DONT_KNOW and len(final["missing"]) == 4


if __name__ == "__main__":
    test_failures_are_retried_and_reported()
    test_everything_fails()
    print("research failure-handling tests passed")
