"""LocalPilot Spotlight: press Alt+Space anywhere, ask, get an answer with clickable sources.
Run from the project root: python -m localpilot.ui"""
import ctypes
import ctypes.wintypes as w
import functools
import json
import os
import re
import subprocess
import threading
import uuid
import webbrowser
from pathlib import Path

import anyio
import requests
import webview
from langgraph.types import Command

from localpilot import browser, config
from localpilot import research
from localpilot.agent import build_graph

ROOT = Path(__file__).resolve().parent.parent
WIDTH, MIN_HEIGHT, MAX_HEIGHT = 760, 80, 640
MOD_ALT, MOD_NOREPEAT, VK_SPACE, WM_HOTKEY = 0x1, 0x4000, 0x20, 0x312
EDGE = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe"

# What the UI shows while each graph node finishes
STATUS = {
    "route": "Searching your documents…",
    "answer": "Checking the sources…",
    "pick_file": "Found it…",
}


class Api:
    """Every method here can be called from JavaScript as window.pywebview.api.<name>(...)."""

    def __init__(self):
        self.graph = build_graph()
        self.research_graph = research.build_graph()
        self.config = None
        self.state = {}
        self.decided = threading.Event()
        self.allowed = False

    # ---------- asking ----------

    def ask(self, request):
        self.config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        return self._run({"request": request})

    def approve(self, yes):
        return self._run(Command(resume=bool(yes)))

    def _run(self, graph_input):
        """Run the graph, push live status to the UI, and return what to show."""
        try:
            for update in self.graph.stream(graph_input, self.config, stream_mode="updates"):
                if "__interrupt__" in update:
                    return {"type": "approve", "file": Path(self.graph.get_state(self.config).values["file"]).name}
                node = next(iter(update))
                if node == "verify" and update[node].get("feedback"):
                    self._status("Improving the answer…")
                elif node in STATUS:
                    self._status(STATUS[node])
        except Exception as error:  # Ollama or Postgres not running, etc.
            return {"type": "error", "text": str(error)}

        self.state = self.graph.get_state(self.config).values
        if self.state.get("files"):
            return {"type": "files", "files": [{"name": Path(p).name, "folder": str(Path(p).parent)} for p in self.state["files"]]}
        if "cited" in self.state:
            sources = self.state["sources"]
            return {
                "type": "answer",
                "text": self.state["reply"],
                "sources": [
                    {"n": n, "name": Path(sources[n - 1]["path"]).name, "page": sources[n - 1]["page"],
                     "snippet": " ".join(sources[n - 1]["content"].split())[:220]}
                    for n in self.state["cited"]
                ],
            }
        return {"type": "message", "text": self.state.get("reply", "")}

    def research(self, request, chaos):
        """Research mode: planner, parallel workers, judge, synthesizer. Every step is pushed to the live board."""
        def on_event(node, change):
            if node == "plan":
                event = {"type": "plan", "plan": change["plan"]}
            elif node == "worker":
                r = change["results"][0]
                event = {"type": "worker", **{k: r[k] for k in ("i", "attempt", "status", "error", "injected", "seconds")}}
            elif node == "judge":
                event = {"type": "judge", "verdicts": {
                    i: {"accepted": v["accepted"], "retry": v["retry"], "no_answer": v.get("no_answer", False),
                        "score": v["score"], "reason": v["reason"]} for i, v in change["verdicts"].items()}}
            else:
                event = {"type": "synthesize"}
            window.evaluate_js(f"ui.event({json.dumps(event)})")

        try:
            final = research.run(self.research_graph, request, float(chaos), on_event)
        except Exception as error:
            return {"type": "error", "text": str(error)}
        self.state = {"sources": final["sources"]}
        return {
            "type": "research",
            "text": final["answer"],
            "missing": final["missing"],
            "sources": [{"n": n, "name": Path(s["path"]).name, "page": s["page"],
                         "snippet": " ".join(s["content"].split())[:220]} for n, s in enumerate(final["sources"], start=1)],
        }

    def browse(self, goal):
        """Browser agent: every step is pushed to the window; risky actions wait for the user's yes."""
        def on_step(step):
            event = {"type": "step", "step": step["step"], "what": human(step), "thought": step["thought"],
                     "result": step["result"][:200], "approval": step["approval"]}
            window.evaluate_js(f"ui.event({json.dumps(event)})")

        try:
            r = anyio.run(functools.partial(browser.browse, goal, browser.start_url(goal),
                                            approve=self._ask_user, on_step=on_step))
        except Exception as error:  # Node.js missing, Ollama not running, etc.
            return {"type": "error", "text": str(error)}
        last = r["steps"][-1] if r["steps"] else {}
        self.state = {"page": last.get("url", ""), "trace": r["trace"]}
        return {"type": "browsed", "status": r["status"], "answer": r["answer"], "title": last.get("title", ""),
                "steps": len(r["steps"]), "seconds": r["seconds"]}

    def _ask_user(self, text):
        """Called from the agent's thread: show the approval card and wait for the answer (no answer in 2 min = no)."""
        self.decided.clear()
        window.evaluate_js(f"ui.event({json.dumps({'type': 'approval', 'text': text})})")
        return self.decided.wait(120) and self.allowed

    def browser_decide(self, yes):
        self.allowed = bool(yes)
        self.decided.set()

    def open_page(self):
        if self.state.get("page", "").startswith(("http://", "https://")):
            webbrowser.open(self.state["page"])  # the user's own browser, with their own profile
        self.hide()

    def open_trace(self):
        os.startfile(self.state["trace"])  # the folder with trace.json and a screenshot per step

    def _status(self, text):
        window.evaluate_js(f"ui.status({json.dumps(text)})")

    # ---------- opening (JavaScript only sends numbers; paths come from our own state) ----------

    def open_source(self, n):
        source = self.state["sources"][int(n) - 1]
        path = ROOT / source["path"]
        if EDGE.exists() and path.suffix.lower() == ".pdf":
            subprocess.Popen([str(EDGE), f"{path.as_uri()}#page={source['page']}"])  # jump to the cited page
        else:
            os.startfile(path)
        self.hide()

    def open_found(self, i):
        os.startfile(ROOT / self.state["files"][int(i)])
        self.hide()

    # ---------- window ----------

    def info(self):
        return {"model": config.CHAT_MODEL, "chaos": config.CHAOS}

    def resize(self, height):
        window.resize(WIDTH, max(MIN_HEIGHT, min(MAX_HEIGHT, int(height))))

    def hide(self):
        window.hide()


def human(step):
    """A browser step in plain words for the window."""
    name = re.match(r'\w+ "(.*)"', step["element"] or "")
    name = name.group(1) if name else step["ref"]
    return {"click": f"Click “{name}”", "type": f"Type “{step['text']}”", "navigate": f"Open {step['text']}",
            "back": "Go back", "done": "Answer", "give_up": "Give up"}.get(step["action"], "Invalid reply")


def show():
    window.show()
    hwnd = window.native.Handle.ToInt32()
    ctypes.windll.user32.SetForegroundWindow(hwnd)
    window.evaluate_js("ui.focus()")
    # load the chat model while the user is still typing, so the first answer is faster
    threading.Thread(target=requests.post, args=(f"{config.OLLAMA_URL}/api/chat",),
                     kwargs={"json": {"model": config.CHAT_MODEL, "messages": []}, "timeout": 300}, daemon=True).start()


def listen_for_hotkey():
    """Windows' own global hotkey: Alt+Space toggles the window."""
    user32 = ctypes.windll.user32
    if not user32.RegisterHotKey(None, 1, MOD_ALT | MOD_NOREPEAT, VK_SPACE):
        print("Alt+Space is already used by another program (e.g. PowerToys Run). Close it and restart LocalPilot.")
        return
    print("LocalPilot is running. Press Alt+Space to open it, Ctrl+C here to quit.")
    msg = w.MSG()
    while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
        if msg.message == WM_HOTKEY:
            show()


class MARGINS(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int), ("right", ctypes.c_int), ("top", ctypes.c_int), ("bottom", ctypes.c_int)]


def style_window():
    """Windows 11 frosted glass (Acrylic) behind the transparent page, dark mode, and rounded corners."""
    from System.Drawing import Color  # .NET, comes with pywebview

    window.native.BackColor = Color.Black  # black pixels become glass once the frame covers the whole window
    hwnd = window.native.Handle.ToInt32()
    dwm = ctypes.windll.dwmapi
    dwm.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(MARGINS(-1, -1, -1, -1)))
    DARK_MODE, BACKDROP, CORNERS = 20, 38, 33
    for attribute, value in ((DARK_MODE, 1), (BACKDROP, 3), (CORNERS, 2)):  # 3 = Acrylic, 2 = round
        dwm.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(ctypes.c_int(value)), 4)


if __name__ == "__main__":
    screen = webview.screens[0]
    window = webview.create_window(
        "LocalPilot",
        html=(Path(__file__).parent / "ui.html").read_text(encoding="utf-8"),
        js_api=Api(),
        width=WIDTH, height=MIN_HEIGHT, min_size=(WIDTH, MIN_HEIGHT),
        x=(screen.width - WIDTH) // 2, y=int(screen.height * 0.2),
        frameless=True, easy_drag=False, on_top=True, resizable=False,
        transparent=True, text_select=True,
    )
    window.events.before_show += style_window
    window.events.loaded += show  # appear once at startup, ready to type
    threading.Thread(target=listen_for_hotkey, daemon=True).start()
    webview.start()
