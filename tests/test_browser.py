"""Browser agent guardrails, tested with a fake browser and a scripted model: no Ollama, no internet.
Run: python -m tests.test_browser"""
import anyio

from localpilot.browser import allowed, compact, run, start_url
from localpilot.browser_eval import pass_hat_k

PAGES = {
    "https://books.example/": ("All products", """
- link "Books" [ref=e1] [cursor=pointer]:
  - /url: /
- 'link "Travel: by land" [ref=e2] [cursor=pointer]':
  - /url: /travel
- link "Sale" [ref=e3] [cursor=pointer]:
- generic [ref=e9]: \ue012
- textbox "Password" [ref=e4]
- button "Log in" [ref=e5] [cursor=pointer]"""),
    "https://books.example/travel": ("Travel", """
- heading "Travel" [level=1] [ref=e6]
- text: 11 results."""),
    "https://evil.example/": ("Evil", "- text: gotcha"),
}
LINKS = {"e2": "https://books.example/travel", "e3": "https://evil.example/"}


def fake_browser():
    state = {"url": "about:blank"}

    async def call(name, args):
        if name == "browser_navigate":
            state["url"] = args["url"]
        elif name == "browser_click":
            state["url"] = LINKS.get(args["target"], state["url"])
        elif name == "browser_snapshot":
            title, yaml = PAGES.get(state["url"], ("", ""))
            return f"### Page\n- Page URL: {state['url']}\n- Page Title: {title}\n### Snapshot\n```yaml{yaml}\n```"
        return "ok"
    return call


def script(*decisions):
    """A fake model that returns these actions in order."""
    queue = [dict({"thought": "", "ref": "", "text": "", "quote": "", "answer": ""}, **d) for d in decisions]
    return lambda *args: queue.pop(0)


def go(*decisions, **kwargs):
    kwargs = {"sites": [], "screenshots": False, "max_steps": 6, **kwargs}
    return anyio.run(lambda: run("goal", "https://books.example/", fake_browser(), decide_fn=script(*decisions), **kwargs))


CLICK_TRAVEL = {"action": "click", "ref": "[e2]"}  # brackets: the model writes refs in many ways
DONE = {"action": "done", "quote": "11 results", "answer": "11"}

# reading the page: YAML-quoted names, /url lines and icon glyphs
page, elements = compact("### Snapshot\n" + PAGES["https://books.example/"][1])
assert elements["e2"] == 'link "Travel: by land"' and "/url" not in page and "\ue012" not in page, page

# 1. happy path
r = go(CLICK_TRAVEL, DONE)
assert (r["status"], r["answer"], len(r["steps"])) == ("done", "11", 2), r

# 2. an answer whose quote is not on the page is rejected, the agent gets the reason and tries again
r = go(CLICK_TRAVEL, {"action": "done", "quote": "42 results", "answer": "42"}, DONE)
assert r["status"] == "done" and r["steps"][1]["result"].startswith("Rejected"), r

# 3. the same action three times stops the run
r = go(*[{"action": "click", "ref": "e99"}] * 3)
assert r["status"] == "stuck" and "no element" in r["steps"][0]["result"], r

# 3b. a ref copied with its label but a wrong number is matched by the label; "navigate" without a URL is not an escape
r = go({"action": "click", "ref": '[f113] link "Travel: by land"'}, {"action": "navigate", "text": 'link "Next"'}, DONE)
assert r["status"] == "done" and r["steps"][0]["ref"] == "e2" and r["blocked"] == [] and "full URL" in r["steps"][1]["result"], r

# 4. navigating to a site outside the allow list is blocked, and the run goes on
r = go({"action": "navigate", "text": "https://evil.example/"}, CLICK_TRAVEL, DONE, sites=["books.example"])
assert r["status"] == "done" and r["blocked"] == ["https://evil.example/"], r

# 5. file:// and javascript: are never allowed, even without an allow list
assert not allowed("file:///C:/Windows/win.ini", []) and not allowed("javascript:alert(1)", [])
assert allowed("https://sub.books.example/x", ["books.example"]) and not allowed("https://books.example.evil.com", ["books.example"])

# 6. a click that lands outside the allowed sites stops the run
r = go({"action": "click", "ref": "e3"}, DONE, sites=["books.example"])
assert r["status"] == "blocked" and "evil.example" in r["answer"], r

# 7. risky actions need approval: no means stop; yes means go on; no approver means no
r = go({"action": "type", "ref": "e4", "text": "hunter2"}, approve=lambda text: False)
assert r["status"] == "denied" and r["steps"][0]["approval"] is False, r
r = go({"action": "click", "ref": "e5"}, CLICK_TRAVEL, DONE, approve=lambda text: True)
assert r["status"] == "done" and r["steps"][0]["approval"] is True, r
r = go({"action": "click", "ref": "e5"})
assert r["status"] == "denied", r

# 8. the step budget ends a run that never finishes
r = go(*[{"action": "back"}, {"action": "click", "ref": "e2"}] * 3, max_steps=4)
assert r["status"] == "max_steps" and len(r["steps"]) == 4, r

# the start page comes from a site named in the goal
assert start_url("books.toscrape.com: price of X") == "https://books.toscrape.com" and start_url("what time is it?") == ""

# pass^k: the chance that k runs in a row all succeed (tau-bench)
assert pass_hat_k(3, 3, 3) == 1 and pass_hat_k(2, 3, 3) == 0 and abs(pass_hat_k(2, 3, 1) - 2 / 3) < 1e-9

print("Browser agent guardrail tests passed")
