#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["starlette==1.10.0", "uvicorn==0.55.0"]
# ///
"""Local chat web app with infinitely nested, foldable threads on a Claude agent.

Any message, or any line of a message, can start a thread. A thread is a real
fork of the Claude Code session at the anchored message
(`--resume S --resume-session-at U --fork-session`), so it sees exactly the
conversation up to that point. Starting a thread costs the same as a plain
reply: both are one `claude -p` run whose prompt prefix is byte-identical to
the parent's, so the prompt cache hits either way. The quoted line therefore
goes in the user message, never in the system prompt.

"Wrap up" asks the thread's agent for a 1-3 sentence conclusion, folds the
thread, and carries the conclusion into the parent's next message.

Usage:
    uv run thread_gpt.py                        # http://127.0.0.1:8765
    uv run thread_gpt.py --cwd ~/code/x --model opus --permission-mode auto
    uv run thread_gpt.py --here                 # from a Claude Code session: open it in the app
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import webbrowser

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

LOG = logging.getLogger("thread_gpt")
DEFAULT_DB = Path.home() / ".local" / "share" / "thread-gpt" / "chat.db"
# Identical for every thread: a per-thread system prompt would break the prompt cache.
SYSTEM_PROMPT = (
    "You are chatting in a threaded UI. The conversation may branch into side "
    "threads; each one is a fork of the conversation at the anchored message, "
    "sometimes quoting the exact line it is about. Answer the thread's question."
)
WRAPUP_PROMPT = (
    "Wrap up this side thread: in 1-3 sentences, state the conclusion or answer "
    "we reached, so it can be carried back to the main discussion. No preamble."
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
  id TEXT PRIMARY KEY, root_id TEXT NOT NULL, parent_id TEXT, anchor_msg_id TEXT,
  quote TEXT, title TEXT, cwd TEXT, session_id TEXT, collapsed INTEGER DEFAULT 0,
  summary TEXT, summary_delivered INTEGER DEFAULT 0, created REAL, updated REAL);
CREATE TABLE IF NOT EXISTS messages (
  id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, role TEXT, kind TEXT DEFAULT 'chat',
  text TEXT, tools TEXT DEFAULT '[]', session_id TEXT, claude_uuid TEXT,
  error TEXT, created REAL);
CREATE INDEX IF NOT EXISTS messages_thread ON messages(thread_id, created);
CREATE INDEX IF NOT EXISTS threads_root ON threads(root_id);
"""


def new_id() -> str:
    """Short random id; collisions are irrelevant at single-user scale."""
    return uuid.uuid4().hex[:12]


class Store:
    """SQLite persistence for threads and messages."""

    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # One connection used from the event loop thread only.
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        # Columns added after the first release; older databases gain them in place.
        cols = {r["name"] for r in self.db.execute("PRAGMA table_info(threads)")}
        for col in ("model", "run_info"):
            if col not in cols:
                self.db.execute(f"ALTER TABLE threads ADD COLUMN {col} TEXT")
        self.db.commit()

    def _one(self, sql: str, *args) -> dict | None:
        row = self.db.execute(sql, args).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def thread(self, thread_id: str) -> dict | None:
        return self._one("SELECT * FROM threads WHERE id=?", thread_id)

    def message(self, msg_id: str) -> dict | None:
        return self._message(self._one("SELECT * FROM messages WHERE id=?", msg_id))

    @staticmethod
    def _message(row: dict | None) -> dict | None:
        """Message row with its JSON tool list decoded, as the UI expects."""
        if row is not None:
            row["tools"] = json.loads(row["tools"] or "[]")
        return row

    def create_root(self, cwd: str, title: str = "New chat", model: str | None = None) -> dict:
        tid, now = new_id(), time.time()
        self.db.execute(
            "INSERT INTO threads(id, root_id, title, cwd, model, created, updated) VALUES (?,?,?,?,?,?,?)",
            (tid, tid, title, cwd, model or None, now, now))
        self.db.commit()
        return self.thread(tid)

    def create_thread(self, anchor_msg_id: str, quote: str | None) -> dict:
        anchor = self.message(anchor_msg_id)
        if anchor is None:
            raise KeyError(anchor_msg_id)
        parent = self.thread(anchor["thread_id"])
        tid, now = new_id(), time.time()
        self.db.execute(
            "INSERT INTO threads(id, root_id, parent_id, anchor_msg_id, quote, cwd, created, updated)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (tid, parent["root_id"], parent["id"], anchor_msg_id, quote or None, parent["cwd"], now, now))
        self.db.commit()
        return self.thread(tid)

    def update_thread(self, thread_id: str, **fields) -> None:
        fields["updated"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE threads SET {cols} WHERE id=?", (*fields.values(), thread_id))
        self.db.commit()

    def touch_root(self, root_id: str) -> None:
        self.db.execute("UPDATE threads SET updated=? WHERE id=?", (time.time(), root_id))
        self.db.commit()

    def add_message(self, thread_id: str, role: str, text: str, kind: str = "chat", **extra) -> dict:
        mid = new_id()
        self.db.execute(
            "INSERT INTO messages(id, thread_id, role, kind, text, tools, session_id, claude_uuid, error, created)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (mid, thread_id, role, kind, text, json.dumps(extra.get("tools", [])),
             extra.get("session_id"), extra.get("claude_uuid"), extra.get("error"), extra.get("created") or time.time()))
        self.db.commit()
        return self.message(mid)

    def known_uuids(self, root_id: str) -> set[str]:
        rows = self.db.execute("SELECT m.claude_uuid FROM messages m JOIN threads t ON t.id = m.thread_id"
                               " WHERE t.root_id=? AND m.claude_uuid IS NOT NULL", (root_id,))
        return {r[0] for r in rows}

    def thread_messages(self, thread_id: str) -> list[dict]:
        return [self._message(m) for m in self._all(
            "SELECT * FROM messages WHERE thread_id=? ORDER BY created", thread_id)]

    def conversations(self) -> list[dict]:
        return self._all("SELECT id, title, cwd, created, updated FROM threads"
                         " WHERE parent_id IS NULL ORDER BY updated DESC")

    def conversation(self, root_id: str) -> dict:
        threads = self._all("SELECT * FROM threads WHERE root_id=? ORDER BY created", root_id)
        ids = [t["id"] for t in threads]
        marks = ",".join("?" * len(ids))
        messages = [self._message(m) for m in self._all(
            f"SELECT * FROM messages WHERE thread_id IN ({marks}) ORDER BY created", *ids)]
        return {"threads": threads, "messages": messages}

    def descendants(self, thread_id: str) -> list[str]:
        """Thread id plus every thread nested under it, depth first."""
        out, stack = [], [thread_id]
        while stack:
            tid = stack.pop()
            out.append(tid)
            stack += [r["id"] for r in self._all("SELECT id FROM threads WHERE parent_id=?", tid)]
        return out

    def delete_thread(self, thread_id: str) -> None:
        for tid in self.descendants(thread_id):
            self.db.execute("DELETE FROM messages WHERE thread_id=?", (tid,))
            self.db.execute("DELETE FROM threads WHERE id=?", (tid,))
        self.db.commit()

    def pending_wrapups(self, thread_id: str) -> list[dict]:
        return self._all("SELECT id, quote, summary FROM threads WHERE parent_id=? AND summary IS NOT NULL"
                         " AND summary_delivered=0 ORDER BY updated", thread_id)


def fork_point(store: Store, thread_id: str, before_msg: dict | None = None) -> tuple[str, str] | None:
    """(session_id, message uuid) a new run in `thread_id` must resume at.

    Without `before_msg` this is the thread's end; with it, the last agent
    message strictly before it. A thread with no agent message yet inherits its
    own fork point from its anchor; the root's start is a fresh session (None).
    """
    for m in reversed(store.thread_messages(thread_id)):
        if before_msg is not None and m["created"] >= before_msg["created"]:
            continue
        if m["role"] == "assistant" and m["session_id"] and m["claude_uuid"]:
            return m["session_id"], m["claude_uuid"]
    thread = store.thread(thread_id)
    if thread["parent_id"] is None:
        return None
    return anchor_fork_point(store, store.message(thread["anchor_msg_id"]))


def anchor_fork_point(store: Store, anchor: dict) -> tuple[str, str] | None:
    """Fork point for a thread anchored on `anchor`.

    An agent message is forked at itself. A user message is forked just before
    it, and its text is quoted into the thread's first prompt instead.
    """
    if anchor["role"] == "assistant" and anchor["session_id"] and anchor["claude_uuid"]:
        return anchor["session_id"], anchor["claude_uuid"]
    return fork_point(store, anchor["thread_id"], before_msg=anchor)


def compose_prompt(store: Store, thread: dict, text: str) -> str:
    """User text plus thread context the agent cannot see in the session itself."""
    parts = []
    is_first = not any(m["role"] == "assistant" for m in store.thread_messages(thread["id"]))
    if thread["parent_id"] and is_first:
        anchor = store.message(thread["anchor_msg_id"])
        if anchor["role"] == "user":
            parts.append("[Side thread about my earlier message:\n" + quote_block(thread["quote"] or anchor["text"]) + "]")
        elif thread["quote"]:
            parts.append("[Side thread about this part of your answer:\n" + quote_block(thread["quote"]) + "]")
    wrapups = store.pending_wrapups(thread["id"])
    if wrapups:
        lines = [f"- On “{shorten(w['quote'] or 'your answer', 80)}”: {w['summary']}" for w in wrapups]
        parts.append("[Side threads concluded meanwhile:\n" + "\n".join(lines) + "]")
    parts.append(text)
    return "\n\n".join(parts)


def quote_block(text: str) -> str:
    return "\n".join("> " + line for line in text.strip().splitlines())


def shorten(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


@dataclasses.dataclass
class Settings:
    """Agent invocation settings shared by every run."""

    claude_bin: str = "claude"
    model: str | None = None
    permission_mode: str | None = None
    cwd: str = dataclasses.field(default_factory=os.getcwd)
    claude_home: Path = dataclasses.field(
        default_factory=lambda: Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"))


def build_command(settings: Settings, prompt: str, resume: tuple[str, str] | None,
                  continue_session: str | None, model: str | None = None) -> list[str]:
    """`claude -p` argv. `continue_session` resumes in place; `resume` forks at a message.

    `model` is the chat's own choice and wins over the server-wide default.
    """
    cmd = [settings.claude_bin, "-p", prompt, "--output-format", "stream-json", "--verbose",
           "--include-partial-messages", "--append-system-prompt", SYSTEM_PROMPT]
    if continue_session:
        cmd += ["--resume", continue_session]
    elif resume:
        cmd += ["--resume", resume[0], "--resume-session-at", resume[1], "--fork-session"]
    if model or settings.model:
        cmd += ["--model", model or settings.model]
    if settings.permission_mode:
        cmd += ["--permission-mode", settings.permission_mode]
    return cmd


def tool_summary(name: str, args: dict) -> str:
    """One-line description of a tool call for the UI chip."""
    for key in ("command", "file_path", "pattern", "query", "url", "description", "prompt"):
        if isinstance(args.get(key), str):
            return f"{name}: {shorten(args[key], 90)}"
    return name


class StreamParser:
    """Turns `claude -p --output-format stream-json` lines into UI events.

    Only top-level events count: subagent traffic carries a parent_tool_use_id.
    """

    def __init__(self):
        self.text = ""
        self.tools: list[str] = []
        self.session_id: str | None = None
        self.last_uuid: str | None = None
        self.error: str | None = None
        self.done = False
        self.result: dict = {}
        self.init: dict = {}

    def feed(self, line: str) -> list[dict]:
        if not line.startswith("{"):
            return []
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return []
        if ev.get("parent_tool_use_id"):
            return []
        kind, out = ev.get("type"), []
        if ev.get("session_id"):
            self.session_id = ev["session_id"]
        if kind == "system" and ev.get("subtype") == "init":
            # What the CLI actually runs with, which the UI reports back.
            self.init = {"model": ev.get("model"), "permission_mode": ev.get("permissionMode"),
                         "cwd": ev.get("cwd"), "version": ev.get("claude_code_version")}
        if kind == "stream_event":
            inner = ev.get("event", {})
            if inner.get("type") == "content_block_start" and inner.get("content_block", {}).get("type") == "text":
                if self.text and not self.text.endswith("\n\n"):
                    out.append(self._delta("\n\n"))
            elif inner.get("type") == "content_block_delta" and inner.get("delta", {}).get("type") == "text_delta":
                out.append(self._delta(inner["delta"]["text"]))
        elif kind == "assistant":
            self.last_uuid = ev.get("uuid") or self.last_uuid
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    summary = tool_summary(block.get("name", "tool"), block.get("input") or {})
                    self.tools.append(summary)
                    out.append({"t": "tool", "summary": summary})
        elif kind == "result":
            self.done = True
            self.result = ev
            if ev.get("is_error"):
                self.error = str(ev.get("result") or ev.get("subtype") or "agent error")
            elif not self.text and ev.get("result"):
                out.append(self._delta(ev["result"]))
        return out

    def _delta(self, text: str) -> dict:
        self.text += text
        return {"t": "delta", "text": text}


class Run:
    """One agent turn; buffers events so a reloaded page can re-attach."""

    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.events: list[dict] = []
        self.finished = False
        self.proc: asyncio.subprocess.Process | None = None
        self._changed = asyncio.Condition()

    async def emit(self, event: dict) -> None:
        async with self._changed:
            self.events.append(event)
            if event["t"] in ("done", "error"):
                self.finished = True
            self._changed.notify_all()

    async def follow(self):
        i = 0
        while True:
            async with self._changed:
                await self._changed.wait_for(lambda: len(self.events) > i or self.finished)
                batch, finished = self.events[i:], self.finished
            for ev in batch:
                yield ev
            i += len(batch)
            if finished and i >= len(self.events):
                return


def find_session_file(claude_home: Path, session_id: str) -> Path | None:
    """Claude Code keeps each session at projects/<folder slug>/<id>.jsonl."""
    hits = sorted((claude_home / "projects").glob(f"*/{session_id}.jsonl"))
    return hits[0] if hits else None


_RECORDS: dict[Path, tuple[tuple[float, int], list[dict]]] = {}


def load_records(path: Path) -> list[dict]:
    """Parsed session file, cached until it changes, since the UI polls it."""
    st = path.stat()
    key = (st.st_mtime, st.st_size)
    if path in _RECORDS and _RECORDS[path][0] == key:
        return _RECORDS[path][1]
    out = []
    for line in path.read_text(errors="replace").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    _RECORDS[path] = (key, out)
    return out


def resume_leaf(records: list[dict]) -> str | None:
    """Record `claude --resume` continues from: the newest `last-prompt` leaf, else the newest record."""
    uuids = {r["uuid"] for r in records if r.get("uuid")}
    for r in reversed(records):
        if r.get("type") == "last-prompt" and r.get("leafUuid") in uuids:
            return r["leafUuid"]
    return next((r["uuid"] for r in reversed(records) if r.get("uuid")), None)


def ancestry(by_uuid: dict[str, dict], leaf: str) -> list[dict]:
    """Records from the session start down to `leaf`, following parentUuid links."""
    chain, seen, cur = [], set(), leaf
    while cur in by_uuid and cur not in seen:
        seen.add(cur)
        chain.append(by_uuid[cur])
        cur = by_uuid[cur].get("parentUuid")
    return chain[::-1]


def _iso(ts: str | None) -> float:
    try:
        return datetime.fromisoformat((ts or "").replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def prompt_text(record: dict) -> str | None:
    """A typed prompt's text; None for tool results, meta records and slash-command plumbing."""
    content = record.get("message", {}).get("content")
    if isinstance(content, list):
        if any(b.get("type") == "tool_result" for b in content):
            return None
        content = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
    if not isinstance(content, str) or not content.strip() or content.lstrip().startswith(("<command-", "<local-command")):
        return None
    return content.strip()


def conversation_turns(chain: list[dict]) -> list[dict]:
    """Groups a record chain into prompt + answer turns, keyed by the answer's last record uuid."""
    turns: list[dict] = []
    for r in chain:
        # Compaction summaries are injected context, not something the user typed.
        if r.get("isSidechain") or r.get("isMeta") or r.get("isCompactSummary") or r.get("isVisibleInTranscriptOnly"):
            continue
        if r.get("type") == "user":
            text = prompt_text(r)
            if text is not None:
                turns.append({"prompt": text, "prompt_ts": _iso(r.get("timestamp")), "answer": [], "tools": [],
                              "answer_uuid": None, "answer_ts": None})
        elif r.get("type") == "assistant" and turns:
            turn = turns[-1]
            for block in r.get("message", {}).get("content", []) or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    turn["answer"].append(block["text"].strip())
                elif block.get("type") == "tool_use":
                    turn["tools"].append(tool_summary(block.get("name", "tool"), block.get("input") or {}))
            turn["answer_uuid"], turn["answer_ts"] = r["uuid"], _iso(r.get("timestamp"))
    return turns


def sync_thread(store: Store, thread: dict, claude_home: Path) -> dict:
    """Imports turns made outside the app on this thread's line and reports a branch.

    The line is what `--resume` follows; when the app's last answer is no longer on it,
    another writer branched the session, and the app's own line is used instead.
    """
    state = {"branched": False, "imported": 0, "app_uuid": None}
    path = thread["session_id"] and find_session_file(claude_home, thread["session_id"])
    if not path:
        return state
    records = load_records(path)
    by_uuid = {r["uuid"]: r for r in records if r.get("uuid")}
    app_last = next((m for m in reversed(store.thread_messages(thread["id"]))
                     if m["claude_uuid"] in by_uuid and m["session_id"] == thread["session_id"]), None)
    if app_last is None:
        return state
    state["app_uuid"] = app_last["claude_uuid"]
    leaf = resume_leaf(records)
    line = ancestry(by_uuid, leaf) if leaf else []
    if app_last["claude_uuid"] not in {r["uuid"] for r in line}:
        state["branched"] = True
        line = ancestry(by_uuid, app_last["claude_uuid"])
    # Forks copy the parent's records verbatim, so known or older turns are not this thread's.
    known = store.known_uuids(thread["root_id"])
    for turn in conversation_turns(line):
        if not turn["answer_uuid"] or turn["answer_uuid"] in known or turn["prompt_ts"] <= thread["created"]:
            continue
        store.add_message(thread["id"], "user", turn["prompt"], kind="outside", created=turn["prompt_ts"])
        store.add_message(thread["id"], "assistant", "\n\n".join(turn["answer"]), kind="outside",
                          tools=turn["tools"], session_id=thread["session_id"], claude_uuid=turn["answer_uuid"],
                          created=turn["answer_ts"])
        state["imported"] += 1
    return state


def import_session(store: Store, claude_home: Path, session_id: str) -> dict:
    """Chat for an existing Claude Code session, with the turns on the line `--resume` follows.

    A session already imported gets its new turns instead of a second chat.
    """
    existing = store.db.execute("SELECT id FROM threads WHERE parent_id IS NULL AND session_id=?",
                                (session_id,)).fetchone()
    if existing:
        root = store.thread(existing[0])
        sync_thread(store, root, claude_home)
        return root
    path = find_session_file(claude_home, session_id)
    if path is None:
        raise LookupError(f"no Claude Code session {session_id} under {claude_home / 'projects'}")
    records = load_records(path)
    by_uuid = {r["uuid"]: r for r in records if r.get("uuid")}
    leaf = resume_leaf(records)
    turns = [t for t in conversation_turns(ancestry(by_uuid, leaf) if leaf else []) if t["answer_uuid"]]
    cwd = next((r["cwd"] for r in records if r.get("cwd")), os.getcwd())
    root = store.create_root(cwd, shorten(turns[0]["prompt"], 60) if turns else "Imported session")
    store.update_thread(root["id"], session_id=session_id)
    for turn in turns:
        store.add_message(root["id"], "user", turn["prompt"], kind="outside", created=turn["prompt_ts"])
        store.add_message(root["id"], "assistant", "\n\n".join(turn["answer"]), kind="outside", tools=turn["tools"],
                          session_id=session_id, claude_uuid=turn["answer_uuid"], created=turn["answer_ts"])
    return store.thread(root["id"])


def current_session(claude_home: Path) -> str | None:
    """Session of the Claude Code that runs this command: its env var, else its sessions/<pid>.json."""
    if os.environ.get("CLAUDE_CODE_SESSION_ID"):
        return os.environ["CLAUDE_CODE_SESSION_ID"]
    pid = os.getppid()
    for _ in range(12):
        entry = claude_home / "sessions" / f"{pid}.json"
        if entry.exists():
            with contextlib.suppress(ValueError, OSError):
                return json.loads(entry.read_text()).get("sessionId")
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if not out or int(out) <= 1:
            return None
        pid = int(out)
    return None


def copy_line(claude_home: Path, session_id: str, leaf: str) -> str:
    """New session holding only the records from the start of `session_id` down to `leaf`.

    `--resume-session-at` only finds records on the line `--resume` loads, so a line
    another writer branched away from is carried over by copying it instead.
    """
    src = find_session_file(claude_home, session_id)
    by_uuid = {r["uuid"]: r for r in load_records(src) if r.get("uuid")}
    new_id = str(uuid.uuid4())
    lines = [json.dumps({**r, "sessionId": new_id}) + "\n" for r in ancestry(by_uuid, leaf)]
    (src.parent / f"{new_id}.jsonl").write_text("".join(lines))
    return new_id


def _process_started(pid: int) -> float | None:
    out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    try:
        return time.mktime(time.strptime(out, "%a %b %d %H:%M:%S %Y"))
    except ValueError:
        return None


def open_sessions(claude_home: Path, exclude_pids: set[int] = frozenset()) -> dict[str, dict]:
    """Sessions held by a running Claude Code, from its sessions/<pid>.json registry.

    A registry file whose pid is gone, or was reused by a process started at another time, is stale.
    """
    out: dict[str, dict] = {}
    for f in (claude_home / "sessions").glob("*.json"):
        try:
            entry = json.loads(f.read_text())
            pid, sid = int(entry["pid"]), entry.get("sessionId")
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not sid or pid in exclude_pids:
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        except PermissionError:
            pass
        started = _process_started(pid)
        if started and entry.get("startedAt") and abs(started - entry["startedAt"] / 1000) > 120:
            continue
        out[sid] = {"pid": pid, "kind": entry.get("kind"), "name": entry.get("name"), "status": entry.get("status")}
    return out


class Agent:
    """Runs agent turns, at most one per thread, each in the background."""

    def __init__(self, store: Store, settings: Settings):
        self.store = store
        self.settings = settings
        self.runs: dict[str, Run] = {}

    def busy(self, thread_id: str) -> bool:
        return thread_id in self.runs and not self.runs[thread_id].finished

    def own_pids(self) -> set[int]:
        return {r.proc.pid for r in self.runs.values() if r.proc and r.proc.returncode is None}

    def start(self, thread_id: str, text: str, kind: str = "chat") -> Run:
        if self.busy(thread_id):
            raise RuntimeError("thread is busy")
        run = Run(thread_id)
        self.runs[thread_id] = run
        asyncio.get_running_loop().create_task(self._execute(run, text, kind))
        return run

    async def _execute(self, run: Run, text: str, kind: str) -> None:
        store, thread = self.store, self.store.thread(run.thread_id)
        try:
            if kind == "chat":
                prompt = compose_prompt(store, thread, text)
                delivered = [w["id"] for w in store.pending_wrapups(thread["id"])]
                user_msg = store.add_message(thread["id"], "user", text)
                await run.emit({"t": "user", "msg": user_msg})
                if thread["parent_id"] is None and thread["title"] in (None, "New chat"):
                    store.update_thread(thread["id"], title=shorten(text, 60))
            else:
                prompt, delivered = WRAPUP_PROMPT, []
            store.touch_root(thread["root_id"])
            resume = None if thread["session_id"] else fork_point(store, thread["id"])
            continue_session = thread["session_id"]
            root = store.thread(thread["root_id"])
            cmd = build_command(self.settings, prompt, resume, continue_session, root["model"])
            parser = StreamParser()
            stderr = await self._spawn(run, cmd, thread["cwd"] or self.settings.cwd, parser)
            log_usage(thread["id"], "continue" if continue_session else "fork" if resume else "new", parser.result)
            if parser.init:
                store.update_thread(root["id"], run_info=json.dumps(parser.init))
            error = parser.error or (None if parser.done else (stderr.strip()[-800:] or "agent exited early"))
            if parser.error and stderr.strip():
                error = f"{parser.error}: {stderr.strip()[-800:]}"
            # A failed run's session is unusable, so the thread keeps the one it had.
            if not error and parser.session_id and parser.session_id != thread["session_id"]:
                store.update_thread(thread["id"], session_id=parser.session_id)
            msg = store.add_message(thread["id"], "assistant", parser.text, kind=kind, tools=parser.tools,
                                    session_id=parser.session_id, claude_uuid=parser.last_uuid, error=error)
            if kind == "wrapup" and not error:
                store.update_thread(thread["id"], summary=parser.text.strip(), summary_delivered=0, collapsed=1)
            if delivered and not error:
                for tid in delivered:
                    store.update_thread(tid, summary_delivered=1)
            await run.emit({"t": "done", "msg": msg, "thread": store.thread(thread["id"]), "root": store.thread(root["id"])})
        except Exception as exc:  # surfaced to the UI instead of a silent dead spinner
            LOG.exception("run failed")
            await run.emit({"t": "error", "error": str(exc)})

    async def _spawn(self, run: Run, cmd: list[str], cwd: str, parser: StreamParser) -> str:
        LOG.info("run %s: %s", run.thread_id, " ".join(a if len(a) < 60 else a[:57] + "..." for a in cmd))
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=cwd, stdin=asyncio.subprocess.DEVNULL,  # claude -p waits on an open stdin
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=16 * 1024 * 1024)
        run.proc = proc
        err_task = asyncio.create_task(proc.stderr.read())
        async for raw in proc.stdout:
            for ev in parser.feed(raw.decode(errors="replace")):
                await run.emit(ev)
        await proc.wait()
        return (await err_task).decode(errors="replace")

    def stop(self, thread_id: str) -> bool:
        run = self.runs.get(thread_id)
        if run and run.proc and run.proc.returncode is None:
            run.proc.terminate()
            return True
        return False


def log_usage(thread_id: str, mode: str, result: dict) -> None:
    """Per-run cache line, to check a thread costs what a reply costs.

    `total_cost_usd` is cumulative over the session (forks included), hence session_cost.
    """
    usage = result.get("usage") or {}
    LOG.info("run %s done (%s): cache_read=%s cache_write=%s input=%s session_cost=$%.4f %sms", thread_id, mode,
             usage.get("cache_read_input_tokens"), usage.get("cache_creation_input_tokens"),
             usage.get("input_tokens"), result.get("total_cost_usd") or 0, result.get("duration_ms"))


def ndjson(run: Run) -> StreamingResponse:
    async def body():
        async for ev in run.follow():
            yield json.dumps(ev) + "\n"
    return StreamingResponse(body(), media_type="application/x-ndjson")


def create_app(store: Store, settings: Settings) -> Starlette:
    """HTTP API plus the single-page UI."""
    agent = Agent(store, settings)

    async def index(_: Request) -> Response:
        return HTMLResponse(PAGE)

    async def get_settings(_: Request) -> Response:
        return JSONResponse({"model": settings.model, "permission_mode": settings.permission_mode,
                             "cwd": settings.cwd, "home": str(Path.home())})

    async def list_conversations(_: Request) -> Response:
        return JSONResponse(store.conversations())

    async def create_conversation(request: Request) -> Response:
        body = await request.json() if await request.body() else {}
        cwd = os.path.expanduser(body.get("cwd") or settings.cwd)
        return JSONResponse(store.create_root(cwd, model=body.get("model")))

    async def get_conversation(request: Request) -> Response:
        root_id = request.path_params["id"]
        if store.thread(root_id) is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data = sync_conversation(root_id)
        data["running"] = {tid: _partial(run) for tid, run in agent.runs.items()
                           if not run.finished and store.thread(tid) and store.thread(tid)["root_id"] == root_id}
        return JSONResponse(data)

    async def create_thread(request: Request) -> Response:
        body = await request.json()
        try:
            return JSONResponse(store.create_thread(body["anchor_msg_id"], body.get("quote")))
        except KeyError:
            return JSONResponse({"error": "unknown message"}, status_code=404)

    async def patch_thread(request: Request) -> Response:
        body = await request.json()
        fields = {k: body[k] for k in ("collapsed", "title", "model") if k in body}
        if "model" in fields:
            fields["model"] = fields["model"] or None
        if fields:
            store.update_thread(request.path_params["id"], **fields)
        return JSONResponse(store.thread(request.path_params["id"]))

    async def delete_thread(request: Request) -> Response:
        store.delete_thread(request.path_params["id"])
        return JSONResponse({"ok": True})

    def sync_conversation(root_id: str) -> dict:
        """Conversation payload after importing outside turns, with open and branched threads."""
        held = open_sessions(settings.claude_home, agent.own_pids())
        opened, branched = {}, []
        for t in store.conversation(root_id)["threads"]:
            if not t["session_id"] or agent.busy(t["id"]):
                continue
            if t["session_id"] in held:
                opened[t["id"]] = held[t["session_id"]]
            if sync_thread(store, t, settings.claude_home)["branched"]:
                branched.append(t["id"])
        data = store.conversation(root_id)
        data["open"], data["branched"] = opened, branched
        return data

    async def import_route(request: Request) -> Response:
        body = await request.json()
        try:
            root = import_session(store, settings.claude_home, body.get("session_id") or "")
        except LookupError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        return JSONResponse(root)

    async def live(request: Request) -> Response:
        root_id = request.path_params["id"]
        if store.thread(root_id) is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        data = sync_conversation(root_id)
        return JSONResponse({"open": data["open"], "branched": data["branched"], "count": len(data["messages"])})

    async def send(request: Request) -> Response:
        body = await request.json()
        text = (body.get("text") or "").strip()
        if not text:
            return JSONResponse({"error": "empty message"}, status_code=400)
        return _start(request.path_params["id"], text, "chat", body.get("on_branch"))

    async def wrapup(request: Request) -> Response:
        tid = request.path_params["id"]
        if not any(m["role"] == "assistant" and not m["error"] for m in store.thread_messages(tid)):
            return JSONResponse({"error": "nothing to wrap up yet: the thread has no agent reply"}, status_code=400)
        body = await request.json() if await request.body() else {}
        return _start(tid, "", "wrapup", body.get("on_branch"))

    def _start(thread_id: str, text: str, kind: str, on_branch: str | None = None) -> Response:
        thread = store.thread(thread_id)
        if thread is None:
            return JSONResponse({"error": "not found"}, status_code=404)
        if agent.busy(thread_id):
            return JSONResponse({"error": "thread is busy"}, status_code=409)
        if thread["session_id"]:
            held = open_sessions(settings.claude_home, agent.own_pids()).get(thread["session_id"])
            if held:
                return JSONResponse({"error": f"This thread's session is open in another Claude Code (pid {held['pid']}). "
                                              "Quit it there to continue here.", "reason": "open", "open": held},
                                    status_code=409)
            state = sync_thread(store, thread, settings.claude_home)
            if state["branched"]:
                if on_branch != "fork":
                    return JSONResponse({"error": "This session was continued elsewhere on another branch, so the agent "
                                                  "would not see this thread's last answers. Fork from this thread's "
                                                  "last answer to keep its line.", "reason": "branched"},
                                        status_code=409)
                store.update_thread(thread_id, session_id=copy_line(settings.claude_home, thread["session_id"],
                                                                    state["app_uuid"]))
        try:
            return ndjson(agent.start(thread_id, text, kind))
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    async def attach(request: Request) -> Response:
        run = agent.runs.get(request.path_params["id"])
        if run is None:
            return JSONResponse({"error": "no run"}, status_code=404)
        return ndjson(run)

    async def stop(request: Request) -> Response:
        return JSONResponse({"stopped": agent.stop(request.path_params["id"])})

    app = Starlette(routes=[
        Route("/", index),
        Route("/api/settings", get_settings, methods=["GET"]),
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", create_conversation, methods=["POST"]),
        Route("/api/conversations/{id}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{id}/live", live, methods=["GET"]),
        Route("/api/import", import_route, methods=["POST"]),
        Route("/api/threads", create_thread, methods=["POST"]),
        Route("/api/threads/{id}", patch_thread, methods=["PATCH"]),
        Route("/api/threads/{id}", delete_thread, methods=["DELETE"]),
        Route("/api/threads/{id}/send", send, methods=["POST"]),
        Route("/api/threads/{id}/wrapup", wrapup, methods=["POST"]),
        Route("/api/threads/{id}/stream", attach, methods=["GET"]),
        Route("/api/threads/{id}/stop", stop, methods=["POST"]),
    ])
    app.state.agent = agent
    return app


def _partial(run: Run) -> dict:
    text = "".join(e["text"] for e in run.events if e["t"] == "delta")
    return {"text": text, "tools": [e["summary"] for e in run.events if e["t"] == "tool"]}


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Thread GPT</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.1.6/purify.min.js"></script>
<style>
:root{
  --bg:#ffffff;--side:#f9f9f9;--text:#0d0d0d;--muted:#5d5d5d;--faint:#8f8f8f;--hover:rgba(0,0,0,.05);--press:rgba(0,0,0,.08);
  --line:rgba(0,0,0,.09);--guide:rgba(0,0,0,.12);--field:#f4f4f4;--field-edge:rgba(0,0,0,.08);--bubble:#e4ecfb;--bubble-text:#16243f;
  --code-bg:#f6f6f6;--code-head:#ececec;--inline:rgba(0,0,0,.06);--accent:#3b6ce0;--accent-text:#fff;--accent-tint:rgba(59,108,224,.16);
  --mark:rgba(255,196,0,.18);--mark-edge:rgba(200,150,0,.75);--ok:#2f7a51;--ok-tint:rgba(47,122,81,.09);--err:#c4432b;--err-tint:rgba(224,62,62,.08);
  --shadow:0 2px 6px rgba(0,0,0,.05),0 10px 30px rgba(0,0,0,.08);
  --font:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;--mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){
  --bg:#151515;--side:#0e0e0e;--text:#ececec;--muted:#a8a8a8;--faint:#7c7c7c;--hover:rgba(255,255,255,.06);--press:rgba(255,255,255,.1);
  --line:rgba(255,255,255,.08);--guide:rgba(255,255,255,.12);--field:#262626;--field-edge:rgba(255,255,255,.07);--bubble:#233d73;--bubble-text:#eef2fa;
  --code-bg:#0d0d0d;--code-head:#1f1f1f;--inline:rgba(255,255,255,.09);--accent:#4b7bea;--accent-text:#fff;--accent-tint:rgba(75,123,234,.28);
  --mark:rgba(255,196,0,.1);--mark-edge:rgba(255,196,0,.5);--ok:#78bd93;--ok-tint:rgba(120,189,147,.09);--err:#f2836c;--err-tint:rgba(242,131,108,.1);
  --shadow:0 2px 6px rgba(0,0,0,.3),0 12px 32px rgba(0,0,0,.4)}}
:root[data-theme=dark]{
  --bg:#151515;--side:#0e0e0e;--text:#ececec;--muted:#a8a8a8;--faint:#7c7c7c;--hover:rgba(255,255,255,.06);--press:rgba(255,255,255,.1);
  --line:rgba(255,255,255,.08);--guide:rgba(255,255,255,.12);--field:#262626;--field-edge:rgba(255,255,255,.07);--bubble:#233d73;--bubble-text:#eef2fa;
  --code-bg:#0d0d0d;--code-head:#1f1f1f;--inline:rgba(255,255,255,.09);--accent:#4b7bea;--accent-text:#fff;--accent-tint:rgba(75,123,234,.28);
  --mark:rgba(255,196,0,.1);--mark-edge:rgba(255,196,0,.5);--ok:#78bd93;--ok-tint:rgba(120,189,147,.09);--err:#f2836c;--err-tint:rgba(242,131,108,.1);
  --shadow:0 2px 6px rgba(0,0,0,.3),0 12px 32px rgba(0,0,0,.4)}
*{box-sizing:border-box}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--text);font:16px/1.75 var(--font);display:flex;-webkit-font-smoothing:antialiased;caret-color:var(--accent)}
::selection{background:var(--accent-tint)}
*{scrollbar-width:thin;scrollbar-color:var(--guide) transparent}
button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer}
button:focus-visible,textarea:focus-visible{outline:2px solid var(--accent);outline-offset:1px;border-radius:6px}
.i{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round;flex:none}
.ib{display:inline-grid;place-items:center;width:30px;height:30px;border-radius:8px;color:var(--muted);transition:background .12s,color .12s}
.ib:hover{background:var(--hover);color:var(--text)}.ib:active{background:var(--press)}
.ib .i{width:17px;height:17px}
/* sidebar */
#side{width:260px;flex:none;background:var(--side);display:flex;flex-direction:column;transition:margin .2s cubic-bezier(.2,.8,.2,1)}
body.side-off #side{margin-left:-260px}
.side-head{display:flex;align-items:center;justify-content:space-between;height:56px;padding:0 10px 0 16px}
.brand{font-weight:600;font-size:15px;letter-spacing:-.01em}
.side-item{display:flex;align-items:center;gap:10px;margin:0 8px;padding:7px 10px;border-radius:9px;font-size:14px;color:var(--text);text-align:left}
.side-item:hover{background:var(--hover)}
.side-label{font-size:12.5px;color:var(--faint);padding:18px 18px 6px}
#convs{overflow:auto;flex:1;padding:0 8px 16px}
.conv{display:flex;align-items:center;gap:4px;border-radius:9px;padding:0 4px 0 10px;font-size:14px;cursor:pointer;height:36px}
.conv span{flex:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.conv:hover{background:var(--hover)}.conv.on{background:var(--press)}
.conv .ib{visibility:hidden;width:28px;height:28px}.conv:hover .ib,.conv .ib.armed{visibility:visible}
.armed{color:var(--err)!important;background:var(--err-tint)!important;width:auto!important;padding:0 10px;font-size:12.5px;font-weight:500}
/* main */
#main{flex:1;display:flex;flex-direction:column;min-width:0;position:relative}
#top{height:56px;flex:none;display:flex;align-items:center;gap:2px;padding:0 12px}
#top .when-off{display:none}body.side-off #top .when-off{display:inline-grid}
#crumb{flex:1;min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;font-size:15px;font-weight:500;padding:0 8px}
#scroll{flex:1;overflow:auto}
#page{max-width:816px;margin:0 auto;padding:12px 24px 200px}
.empty{min-height:55vh;display:grid;place-content:center;text-align:center;color:var(--muted);font-size:15px}
.empty h2{color:var(--text);font-size:1.75rem;font-weight:600;letter-spacing:-.02em;margin:0 0 12px}
.empty p{margin:0 auto 6px;max-width:46ch}.empty .i{vertical-align:-3px;width:16px;height:16px;color:var(--text)}
/* messages */
.block{position:relative}
.msg{margin:0 0 28px}
.msg.user{display:flex;flex-direction:column;align-items:flex-end;margin-bottom:6px}
.msg.user>.body{max-width:72%;background:var(--bubble);color:var(--bubble-text);border-radius:22px;padding:10px 18px;white-space:pre-wrap;overflow-wrap:anywhere}
.msg.user>.body p{margin:0}
.uacts{display:flex;gap:0;margin-top:2px;opacity:0;transition:opacity .12s}
.msg.user:hover>.uacts,.uacts:focus-within{opacity:1}
.actrow{display:flex;gap:0;margin:6px 0 0 -6px;opacity:0;transition:opacity .12s}
.msg.assistant:hover>.actrow,.msg.last>.actrow,.actrow:focus-within{opacity:1}
.gut{position:absolute;left:-40px;top:2px}
.gut .i{transition:transform .16s cubic-bezier(.2,.8,.2,1)}
.open-tri .i{transform:rotate(90deg)}
.msg>.gut,.line>.htri{opacity:0;transition:opacity .12s}
.msg:hover>.gut,.line:hover>.htri,.gut:focus-visible,.msg.folded>.gut,.htri:not(.open-tri){opacity:1}
.msg.folded>.preview{color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:pointer}
.wrap-label{display:flex;align-items:center;gap:6px;font-size:13px;font-weight:600;color:var(--ok);margin-bottom:4px}
.wrap-label .i{width:15px;height:15px}
.from-term{display:flex;align-items:center;justify-content:flex-end;gap:5px;font-size:12px;color:var(--faint);margin-bottom:4px}
.from-term .i{width:13px;height:13px}
.c-note{display:flex;align-items:flex-start;gap:8px;font-size:13px;line-height:1.45;color:var(--muted);padding:8px 14px;margin:0 0 8px;border-radius:14px;background:var(--field);border:1px solid var(--field-edge)}
.c-note .i{width:15px;height:15px;flex:none;margin-top:2px}
.c-note.warn{color:var(--text)}
.composer.locked{opacity:.6}
.composer textarea:disabled{cursor:not-allowed}
#dock .composer-wrap{pointer-events:auto;max-width:768px;margin:0 auto}
.msg.wrapup>.body{background:var(--ok-tint);border-radius:14px;padding:12px 16px}
/* answer typography */
.body>*:first-child{margin-top:0}.body>*:last-child{margin-bottom:0}
.body p{margin:0 0 1em}
.body h1,.body h2,.body h3,.body h4{line-height:1.35;letter-spacing:-.01em;margin:1.5em 0 .5em;font-weight:600}
.body h1{font-size:1.5rem}.body h2{font-size:1.3rem}.body h3{font-size:1.12rem}.body h4{font-size:1rem}
.body ul,.body ol{padding-left:1.6em;margin:0 0 1em}.body li{margin:.3em 0}.body li::marker{color:var(--muted)}
.body strong{font-weight:600}
.body a{color:inherit;text-decoration:underline;text-decoration-color:var(--faint);text-underline-offset:3px}
.body code{font:.875em var(--mono);background:var(--inline);border-radius:6px;padding:.15em .4em}
.body pre{position:relative;background:var(--code-bg);border:1px solid var(--line);border-radius:14px;padding:0;margin:0 0 1em;overflow:hidden}
.cb-head{display:flex;align-items:center;justify-content:space-between;height:36px;padding:0 8px 0 16px;background:var(--code-head);font:12.5px var(--font);color:var(--muted)}
.cb-head button{display:flex;align-items:center;gap:6px;padding:3px 8px;border-radius:6px;color:var(--muted);font-size:12.5px}
.cb-head button:hover{background:var(--hover);color:var(--text)}.cb-head .i{width:14px;height:14px}
.body pre code{display:block;background:none;padding:14px 16px;overflow:auto;font-size:13.5px;line-height:1.6;border-radius:0}
.body blockquote{margin:0 0 1em;padding:4px 16px;background:var(--hover);border-radius:10px;color:var(--muted)}
.body table{border-collapse:collapse;font-size:14.5px;margin:0 0 1em;font-variant-numeric:tabular-nums;display:block;overflow-x:auto}
.body td,.body th{border-bottom:1px solid var(--line);padding:8px 14px 8px 0;text-align:left;vertical-align:top}.body th{font-weight:600;border-bottom-color:var(--guide)}
.body hr{border:0;border-top:1px solid var(--line);margin:1.6em 0}
.katex{font-size:1.06em}.katex-display{margin:.8em 0 1.1em;overflow-x:auto;overflow-y:hidden}
/* lines: any block of an answer can host a thread */
.line{position:relative}
.line>.pin{position:absolute;right:-42px;top:-1px;opacity:0;transition:opacity .12s}
.line:hover>.pin,.line>.pin:focus-visible{opacity:1}
.line>.htri{position:absolute;left:-40px;top:0}
.body pre.line>.pin{top:42px}
.hl{background:var(--mark);border-bottom:2px solid var(--mark-edge);border-radius:2px;-webkit-box-decoration-break:clone;box-decoration-break:clone}
.hl code{background:transparent;padding:0}
.hl[data-lt]{cursor:pointer}.hl[data-lt]:hover{border-bottom-color:var(--accent)}
:is(pre,table,blockquote).anchored{outline:2px solid var(--mark-edge);outline-offset:2px}
.line.anchored>.pin{opacity:1;color:var(--accent)}
.hidden-by-fold{display:none!important}
.tools{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0 0 8px;font:12px var(--mono);color:var(--faint)}
.tool{display:flex;align-items:center;gap:5px;max-width:100%;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.tool .i{width:13px;height:13px}
.err{display:flex;gap:8px;align-items:flex-start;background:var(--err-tint);color:var(--err);border-radius:12px;padding:10px 14px;font-size:14px;margin:6px 0;white-space:pre-wrap}
.err .i{width:16px;height:16px;margin-top:3px}
/* threads */
.thread{position:relative;margin:2px 0 16px}
li .thread{margin-top:8px}
.t-head{display:flex;align-items:center;gap:6px;border-radius:10px;padding:2px 8px 2px 2px;margin-left:-4px;cursor:pointer;min-height:34px;color:var(--muted)}
.t-head:hover{background:var(--hover);color:var(--text)}
.t-head>.gut{position:static;opacity:1}
.t-title{flex:1;min-width:0;font-size:14.5px;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.t-title .q{color:var(--text)}.t-plain{color:var(--muted)}
.t-meta{margin-left:8px;color:var(--faint);font-weight:400;font-size:13.5px}
.t-acts{display:flex;gap:2px;opacity:0;transition:opacity .12s}
.t-head:hover .t-acts,.t-acts:focus-within,.t-acts .armed{opacity:1}
.tbtn{display:flex;align-items:center;gap:6px;padding:4px 10px;border-radius:8px;color:var(--muted);font-size:13px;white-space:nowrap}
.tbtn:hover{background:var(--hover);color:var(--text)}.tbtn .i{width:15px;height:15px}
.t-sum{display:flex;gap:8px;align-items:flex-start;margin:4px 0 0 34px;padding:8px 12px;border-radius:12px;background:var(--ok-tint);color:var(--ok);font-size:14px;line-height:1.6;cursor:pointer}
.t-sum .i{width:15px;height:15px;margin-top:3px}
.t-sum code{font:.86em var(--mono);background:var(--ok-tint);border-radius:5px;padding:.1em .3em}
.t-body{margin-left:11px;padding:10px 0 2px 26px;border-left:1.5px solid var(--guide);animation:reveal .24s cubic-bezier(.16,1,.3,1)}
@keyframes reveal{from{opacity:0;transform:translateY(-4px)}to{opacity:1;transform:none}}
.t-body .msg{margin-bottom:18px;font-size:15.5px}
.t-body .msg.user>.body{max-width:85%;padding:8px 16px;border-radius:20px}
.t-body>.msg>.gut,.t-body .line>.htri{left:-38px}
/* composers */
.composer{display:flex;flex-direction:column;background:var(--field);border:1px solid var(--field-edge);border-radius:26px}
.composer textarea{resize:none;border:0;outline:none;background:transparent;color:var(--text);font:inherit;line-height:1.5;max-height:280px;padding:0}
.composer textarea::placeholder{color:var(--faint)}
.c-row{display:flex;align-items:center;justify-content:flex-end;gap:10px}
.c-meta{flex:1;min-width:0;font-size:13px;color:var(--faint);overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.c-model{position:relative;display:inline-flex;align-items:center;border-radius:9px;color:var(--text);flex:none}
.c-model:hover{background:var(--hover)}
.c-model select{appearance:none;-webkit-appearance:none;background:transparent;border:0;color:inherit;font:500 13.5px var(--font);padding:5px 26px 5px 10px;cursor:pointer;outline:none}
.c-model select:focus-visible{outline:2px solid var(--accent);border-radius:9px}
.c-model option{background:var(--field);color:var(--text)}
.c-model .i{position:absolute;right:7px;width:14px;height:14px;pointer-events:none;color:var(--muted)}
#dock .composer{padding-left:12px}#dock .composer textarea{padding-left:8px}
.send{display:grid;place-items:center;width:36px;height:36px;border-radius:50%;background:var(--accent);color:var(--accent-text);transition:opacity .12s,transform .12s;flex:none}
.send:hover{transform:scale(1.04)}.send:disabled{opacity:.3;cursor:default;transform:none}
.send .i{width:18px;height:18px;stroke-width:2}
.send.stop{background:var(--text);color:var(--bg)}
#dock{position:absolute;left:0;right:0;bottom:0;padding:0 24px 22px;pointer-events:none;background:linear-gradient(transparent,var(--bg) 34%)}
#dock .composer{pointer-events:auto;max-width:768px;margin:0 auto;padding:14px 12px 10px 20px;gap:10px;box-shadow:var(--shadow)}
#dock .composer textarea{padding-right:8px}
.composer.inline{flex-direction:row;align-items:flex-end;margin-top:4px;padding:5px 5px 5px 16px;border-radius:22px;background:transparent;border-color:var(--line)}
.composer.inline:focus-within{background:var(--field);border-color:var(--field-edge)}
.composer.inline textarea{flex:1;font-size:15px;padding:5px 0}
.composer.inline .send{width:30px;height:30px}.composer.inline .send .i{width:16px;height:16px}
.composer.inline:not(:focus-within) .send:disabled{opacity:0}
.dots{display:inline-flex;gap:4px;vertical-align:middle}
.dots i{width:6px;height:6px;border-radius:50%;background:currentColor;opacity:.25;animation:dot 1.1s infinite}
.dots i:nth-child(2){animation-delay:.15s}.dots i:nth-child(3){animation-delay:.3s}
.t-meta .dots i{width:4px;height:4px}
@keyframes dot{40%{opacity:.9}}
.typing{color:var(--muted);margin-bottom:6px}
#toast{position:fixed;left:50%;bottom:110px;transform:translate(-50%,8px);max-width:min(680px,calc(100vw - 32px));background:var(--text);color:var(--bg);border-radius:10px;padding:8px 14px;font:13px var(--mono);box-shadow:var(--shadow);opacity:0;pointer-events:none;transition:opacity .16s,transform .2s cubic-bezier(.16,1,.3,1);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;z-index:20}
#toast.on{opacity:1;transform:translate(-50%,0)}
#selbtn{position:fixed;display:none;z-index:9;align-items:center;gap:6px;background:var(--text);color:var(--bg);border-radius:10px;padding:6px 12px;font-size:13px;font-weight:500;box-shadow:var(--shadow)}
#selbtn .i{width:15px;height:15px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media (max-width:860px){body:not(.side-off) #side{margin-left:-260px}#top .when-off{display:inline-grid}.line>.pin{right:-34px}#page{padding:8px 44px 200px 48px}}
</style></head>
<body>
<nav id="side" aria-label="Chats">
  <div class="side-head"><span class="brand">Thread GPT</span><button class="ib" data-sidebar title="Close sidebar"><svg class="i" viewBox="0 0 18 18"><rect x="2.5" y="3" width="13" height="12" rx="2.5"/><path d="M7 3v12"/></svg></button></div>
  <button class="side-item" id="newc"><svg class="i" viewBox="0 0 18 18"><path d="M8.5 3.5H5A1.5 1.5 0 0 0 3.5 5v8A1.5 1.5 0 0 0 5 14.5h8a1.5 1.5 0 0 0 1.5-1.5V9.5"/><path d="M13.2 2.8a1.4 1.4 0 0 1 2 2L9.5 10.5 7 11l.5-2.5z"/></svg>New chat</button>
  <div class="side-label">Chats</div>
  <div id="convs"></div>
</nav>
<main id="main">
  <div id="top">
    <button class="ib when-off" data-sidebar title="Open sidebar"><svg class="i" viewBox="0 0 18 18"><rect x="2.5" y="3" width="13" height="12" rx="2.5"/><path d="M7 3v12"/></svg></button>
    <button class="ib when-off" data-newchat title="New chat"><svg class="i" viewBox="0 0 18 18"><path d="M8.5 3.5H5A1.5 1.5 0 0 0 3.5 5v8A1.5 1.5 0 0 0 5 14.5h8a1.5 1.5 0 0 0 1.5-1.5V9.5"/><path d="M13.2 2.8a1.4 1.4 0 0 1 2 2L9.5 10.5 7 11l.5-2.5z"/></svg></button>
    <div id="crumb"></div>
    <button class="ib" id="resume-root" data-resume="" title="Copy a command that resumes this session in your terminal. Same session: the agent will remember terminal turns, but this app won't show them." hidden><svg class="i" viewBox="0 0 16 16"><rect x="2" y="3" width="12" height="10" rx="2"/><path d="M5 6.5L7 8.5 5 10.5M8.5 10.5H11"/></svg></button>
    <button class="ib" id="unfold" title="Unfold every thread, section and answer"><svg class="i" viewBox="0 0 18 18"><path d="M5 7l4 4 4-4"/></svg></button>
    <button class="ib" id="fold" title="Fold every thread"><svg class="i" viewBox="0 0 18 18"><path d="M5 11l4-4 4 4"/></svg></button>
  </div>
  <div id="scroll"><article id="page"><div id="feed"></div></article></div>
  <div id="dock"></div>
</main>
<button id="selbtn"><svg class="i" viewBox="0 0 16 16"><path d="M3 4.5A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5v5A1.5 1.5 0 0 1 11.5 11H7l-3 2.5V11A1.5 1.5 0 0 1 3 9.5z"/></svg>Thread on selection</button>
<script>
"use strict";
const ICON={
  chev:'<path d="M6 4l4 4-4 4"/>',
  chevdown:'<path d="M4.5 6.5L8 10l3.5-3.5"/>',
  bubble:'<path d="M3 4.5A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5v5A1.5 1.5 0 0 1 11.5 11H7l-3 2.5V11A1.5 1.5 0 0 1 3 9.5z"/>',
  trash:'<path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.6 4.5l.6 8.5h5.6l.6-8.5"/>',
  check:'<path d="M3.5 8.5l3 3 6-7"/>',
  up:'<path d="M8 13V3M4 7l4-4 4 4"/>',
  stop:'<rect x="4.5" y="4.5" width="7" height="7" rx="1.2"/>',
  copy:'<rect x="5.5" y="5.5" width="7.5" height="7.5" rx="1.5"/><path d="M10.5 5.5V4.5A1.5 1.5 0 0 0 9 3H4.5A1.5 1.5 0 0 0 3 4.5V9a1.5 1.5 0 0 0 1.5 1.5h1"/>',
  term:'<path d="M3 4.5l3.5 3.5L3 11.5M8.5 11.5H13"/>',
  fork:'<circle cx="4.5" cy="3.5" r="1.5"/><circle cx="11.5" cy="3.5" r="1.5"/><circle cx="8" cy="12.5" r="1.5"/><path d="M4.5 5v1.5a2 2 0 002 2h3a2 2 0 002-2V5M8 8.5V11"/>',
  wrap:'<path d="M3 8.5l3 3 7-7M3 4h4"/>',
  term2:'<rect x="2" y="3" width="12" height="10" rx="2"/><path d="M5 6.5L7 8.5 5 10.5M8.5 10.5H11"/>',
  alert:'<circle cx="8" cy="8" r="5.5"/><path d="M8 5.2v3.2M8 10.6v.1"/>',
};
const icon=n=>`<svg class="i" viewBox="0 0 16 16" aria-hidden="true">${ICON[n]}</svg>`;
const S={convs:[],conv:null,threads:{},msgs:{},running:{},drafts:{},folds:loadFolds(),armed:null,settings:{},newModel:"",open:{},branched:new Set()};
const $=s=>document.querySelector(s);
function loadFolds(){try{return new Set(JSON.parse(localStorage.getItem("tc-folds")||"[]"))}catch{return new Set()}}
function saveFolds(){try{localStorage.setItem("tc-folds",JSON.stringify([...S.folds]))}catch{}}
const api=async(path,opt={})=>{const r=await fetch(path,{headers:{"content-type":"application/json"},...opt});
  if(!r.ok){let d={};try{d=await r.json()}catch{}const e=new Error(d.error||r.status);e.data=d;throw e}return r};
const esc=s=>(s||"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
// Math is cut out before Markdown (which would eat its backslashes) and typeset after.
const MATH=/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|(?<![\\$\w])\$(?![\s$])([^$\n]+?)(?<![\s\\])\$(?![\w$])/g;
function md(t){
  const math=[];
  const src=(t||"").split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`)/).map((part,i)=>i%2?part:part.replace(MATH,(m,a,b,c,d)=>{
    math.push({raw:m,tex:a??b??c??d,display:a!=null||b!=null});return `⁣M${math.length-1}⁣`})).join("");
  let html=DOMPurify.sanitize(marked.parse(src));
  html=html.replace(/⁣M(\d+)⁣/g,(m,i)=>{const x=math[+i];
    if(!window.katex)return esc(x.raw);
    try{return katex.renderToString(x.tex,{displayMode:x.display,throwOnError:false})}catch{return esc(x.raw)}});
  return html;
}
// Sessions are stored per folder, so the command resumes from the chat's own folder.
const shq=p=>`'${String(p).replace(/'/g,`'\\''`)}'`;
function resumeCommand(t){const cwd=t.cwd||S.threads[t.root_id].cwd||S.settings.cwd;return `cd ${shq(cwd)} && claude --resume ${t.session_id}`}
let toastTimer;
function toast(text){let n=$("#toast");if(!n){n=el("div","");n.id="toast";n.setAttribute("role","status");document.body.append(n)}
  n.textContent=text;n.classList.add("on");clearTimeout(toastTimer);toastTimer=setTimeout(()=>n.classList.remove("on"),3200)}
function codeHeads(root){
  for(const pre of root.querySelectorAll("pre")){
    if(pre.querySelector(".cb-head"))continue;
    const code=pre.querySelector("code"),lang=((code&&code.className.match(/language-([\w+-]+)/))||[])[1]||"";
    const h=el("div","cb-head",`<span>${esc(lang)}</span><button data-copycode title="Copy code">${icon("copy")}Copy</button>`);pre.prepend(h);
  }
  return root;
}
const norm=s=>(s||"").replace(/\s+/g," ").trim();
const short=(s,n)=>{s=norm(s);return s.length>n?s.slice(0,n-1)+"…":s};
const el=(tag,cls,html)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(html!=null)e.innerHTML=html;return e};
const triBtn=(open,data,label)=>{const b=el("button","ib gut"+(open?" open-tri":""),icon("chev"));Object.assign(b.dataset,data);b.title=label;b.setAttribute("aria-expanded",open);return b};
const childThreads=mid=>Object.values(S.threads).filter(t=>t.anchor_msg_id===mid).sort((a,b)=>a.created-b.created);
const threadMsgs=tid=>Object.values(S.msgs).filter(m=>m.thread_id===tid).sort((a,b)=>a.created-b.created);
const firstUser=tid=>(threadMsgs(tid).find(m=>m.role==="user")||{}).text;
function countDeep(tid){let n=0;for(const m of threadMsgs(tid)){n++;for(const c of childThreads(m.id))n+=countDeep(c.id)}return n}
function busyDeep(tid){if(S.running[tid])return true;for(const m of threadMsgs(tid))for(const c of childThreads(m.id))if(busyDeep(c.id))return true;return false}
const dots='<span class="dots"><i></i><i></i><i></i></span>';

async function loadConvs(){S.convs=await (await api("/api/conversations")).json();renderSide()}
function renderSide(){
  $("#convs").innerHTML=S.convs.map(c=>`<div class="conv ${S.conv===c.id?"on":""}" data-c="${c.id}" title="${esc(c.cwd)}"><span>${esc(c.title)}</span>`+
    `<button class="ib ${S.armed===c.id?"armed":""}" data-delc="${c.id}" title="Delete chat">${S.armed===c.id?"Delete?":icon("trash")}</button></div>`).join("")||
    `<div class="side-label" style="font-weight:400">No chats yet</div>`;
}
async function openConv(id){
  const d=await (await api("/api/conversations/"+id)).json();
  S.conv=id;S.threads={};S.msgs={};S.armed=null;
  d.threads.forEach(t=>S.threads[t.id]=t);d.messages.forEach(m=>S.msgs[m.id]=m);
  S.open=d.open||{};S.branched=new Set(d.branched||[]);
  S.running={};for(const [tid,p] of Object.entries(d.running)){S.running[tid]=p;attach(tid)}
  history.replaceState(null,"","#"+id);renderSide();render();
}

function render(){
  const ae=document.activeElement,fk=ae&&ae.dataset&&ae.dataset.composer,pos=fk?[ae.selectionStart,ae.selectionEnd]:null;
  const feed=$("#feed");
  if(!S.conv){
    feed.innerHTML=`<div class="empty"><h2>What are we digging into?</h2><p>Ask anything. Every line of an answer can open a thread: hover it and click ${icon("bubble")} on its right, or select a few words.</p>`+
      `<p>Threads open right under their line and nest as deep as you like. Click ${icon("chev")} in the margin to fold a thread, a section or a whole message.</p></div>`;
    $("#dock").replaceChildren(rootComposer(null));$("#crumb").textContent="";$("#resume-root").hidden=true;return;
  }
  const root=S.threads[S.conv];
  $("#crumb").textContent=root.title||"New chat";
  const rb=$("#resume-root");rb.hidden=!root.session_id;rb.dataset.resume=root.id;
  feed.replaceChildren(...threadNodes(S.conv));
  $("#dock").replaceChildren(rootComposer(S.conv));
  if(fk){const t=document.querySelector(`[data-composer="${fk}"]`);if(t){t.focus();t.setSelectionRange(...pos)}}
  document.querySelectorAll("textarea").forEach(grow);
}
function threadNodes(tid){
  const out=threadMsgs(tid).map(msgNode);
  const last=out[out.length-1];if(last&&last.classList.contains("assistant"))last.classList.add("last");
  if(S.running[tid])out.push(pendingNode(tid));
  return out;
}
function msgNode(m){
  const node=el("div",`block msg ${m.role} ${m.kind}`);node.dataset.m=m.id;
  const acts=`<button class="ib" data-copy="${m.id}" title="Copy">${icon("copy")}</button><button class="ib" data-thread="${m.id}" title="Start a thread on this whole message">${icon("bubble")}</button>`;
  if(m.role==="user"){
    if(m.kind==="outside")node.append(el("div","from-term",icon("term")+"From terminal"));
    node.append(el("div","body",esc(m.text)),el("div","uacts",acts));
    for(const t of childThreads(m.id))node.append(threadNode(t));
    return node;
  }
  const key="m:"+m.id,folded=S.folds.has(key);
  node.append(triBtn(!folded,{fold:key},folded?"Unfold answer":"Fold answer"));
  if(folded){node.classList.add("folded");const p=el("div","preview",esc(short(m.text||m.error,140))||"(empty)");p.dataset.fold=key;node.append(p);return node}
  if(m.kind==="wrapup")node.append(el("div","wrap-label",icon("check")+"Wrap-up"));
  if(m.tools&&m.tools.length)node.append(el("div","tools",m.tools.map(x=>`<span class="tool" title="${esc(x)}">${icon("term")}${esc(x)}</span>`).join("")));
  const body=codeHeads(el("div","body",md(m.text)));if(m.text)node.append(body);
  const threads=childThreads(m.id),placed=new Set();
  if(m.role==="assistant"&&(m.kind==="chat"||m.kind==="outside")){
    const lines=[...body.querySelectorAll(":scope>p,:scope>h1,:scope>h2,:scope>h3,:scope>h4,:scope>h5,:scope>h6,:scope>pre,:scope>blockquote,:scope>table,li")];
    lines.forEach((ln,i)=>{
      ln.classList.add("line");
      const pin=el("button","ib pin",icon("bubble"));pin.dataset.pin=m.id;pin.title="Start a thread on this line";ln.append(pin);
      if(/^H[1-6]$/.test(ln.tagName)){const k=`h:${m.id}:${i}`,f=S.folds.has(k);const tb=triBtn(!f,{fold:k},f?"Unfold section":"Fold section");tb.classList.add("htri");ln.prepend(tb);ln.classList.add("heading")}
    });
    const byLine=new Map();
    for(const t of threads){
      if(!t.quote)continue;const q=norm(t.quote);
      const ln=lines.find(l=>{const x=lineText(l);return x&&(x.includes(q.slice(0,60))||q.includes(x.slice(0,60)))});
      if(!ln)continue;placed.add(t.id);markLine(ln);
      if(!byLine.has(ln))byLine.set(ln,[]);byLine.get(ln).push(t);
    }
    // A folded thread under its line leaves only the underline and the margin icon,
    // which toggle the line's threads; the icon's tooltip names them.
    for(const [ln,ts] of byLine){
      const ids=ts.map(t=>t.id).join(","),open=ts.some(t=>!t.collapsed);
      const tip=open?"Fold this line's thread":"Show thread: "+ts.map(t=>t.summary?"\u2713 "+t.summary:firstUser(t.id)||"empty thread").join(" \u00b7 ");
      for(const x of ln.querySelectorAll(":scope>.pin,:scope>.hl")){x.dataset.lt=ids;x.title=tip}
      let after=ln;
      for(const t of ts){if(t.collapsed)continue;const tn=threadNode(t,true);if(ln.tagName==="LI")ln.append(tn);else{after.after(tn);after=tn}}
    }
    lines.forEach((ln,i)=>{if(S.folds.has(`h:${m.id}:${i}`))foldSection(ln)});
  }
  if(m.error)node.append(el("div","err",icon("alert")+`<span>The agent stopped: ${esc(m.error)}. Send a message to try again.</span>`));
  if(m.text)node.append(el("div","actrow",acts));
  for(const t of threads)if(!placed.has(t.id))node.append(threadNode(t));
  return node;
}
function markLine(ln){
  // Highlights the line's own text, never the threads or sub-lists it hosts.
  if(ln.classList.contains("anchored"))return;ln.classList.add("anchored");
  if(!/^(P|LI|H[1-6])$/.test(ln.tagName))return;
  const hl=el("span","hl");
  for(const c of [...ln.childNodes]){if(c.nodeType===1&&c.matches(".ib,ul,ol,.thread,p"))continue;hl.append(c)}
  ln.insertBefore(hl,ln.querySelector(":scope>.ib.pin"));
}
function foldSection(h){
  const lvl=+h.tagName[1];
  for(let n=h.nextElementSibling;n;n=n.nextElementSibling){if(/^H[1-6]$/.test(n.tagName)&&+n.tagName[1]<=lvl)break;n.classList.add("hidden-by-fold")}
}
const lineText=ln=>{const c=ln.cloneNode(true);c.querySelectorAll(".ib,ul,ol,.thread,.cb-head").forEach(x=>x.remove());return norm(c.textContent)};
function pendingNode(tid){
  const p=S.running[tid],node=el("div","block msg assistant pending");node.id="pending-"+tid;
  node.append(el("div","typing",dots));
  node.append(el("div","tools",p.tools.map(x=>`<span class="tool">${icon("term")}${esc(x)}</span>`).join("")));
  node.append(el("div","body",md(p.text)));
  return node;
}
function threadNode(t,underLine=false){
  const open=!t.collapsed,n=countDeep(t.id),node=el("div","thread"+(open?" open":""));node.dataset.t=t.id;
  // Under its own line the quote is redundant, so the first question names the thread,
  // but only while folded: open, that question is already the first message below.
  const q=firstUser(t.id),byQuote=t.quote&&!(underLine&&q);
  const label=byQuote?`<span class="q">“${esc(short(t.quote,110))}”</span>`:open&&q?`<span class="t-plain">Thread</span>`:esc(short(q||"New thread",110));
  const meta=busyDeep(t.id)?dots:n?`${n} ${n===1?"reply":"replies"}`:"";
  const answered=threadMsgs(t.id).some(m=>m.role==="assistant"&&!m.error);
  const head=el("div","t-head");head.dataset.toggle=t.id;
  head.append(triBtn(open,{toggle:t.id},open?"Fold thread":"Unfold thread"));
  head.append(el("div","t-title",`${label}<span class="t-meta">${meta}</span>`));
  head.append(el("div","t-acts",(answered&&!S.running[t.id]?`<button class="tbtn" data-wrap="${t.id}" title="Ask the agent to conclude, fold the thread and carry the conclusion to the parent">${icon("wrap")}Wrap up</button>`:"")+
    (t.session_id?`<button class="ib" data-resume="${t.id}" title="Copy a command that resumes this session in your terminal. Same session: the agent will remember terminal turns, but this app won't show them.">${icon("term2")}</button>`:"")+
    `<button class="${S.armed===t.id?"tbtn armed":"ib"}" data-delt="${t.id}" title="Delete this thread and its sub-threads">${S.armed===t.id?"Delete thread?":icon("trash")}</button>`));
  node.append(head);
  if(!open&&t.summary){const s=el("div","t-sum",icon("check")+`<span>${DOMPurify.sanitize(marked.parseInline(t.summary))}</span>`);s.dataset.toggle=t.id;node.append(s)}
  if(open){const b=el("div","t-body");b.append(...threadNodes(t.id),inlineComposer(t.id));node.append(b)}
  return node;
}
// A session held by another Claude Code locks the composer; a branched one forks on send.
function sessionNote(tid){
  const o=tid&&S.open[tid];
  if(o)return `<div class="c-note lock">${icon("term")}<span>Open in another Claude Code (pid ${o.pid}). Quit it there to type here; its turns show up here as you go.</span></div>`;
  if(tid&&S.branched.has(tid))return `<div class="c-note warn">${icon("fork")}<span>This session was continued elsewhere on another branch. Your next message forks from this thread's last answer so the agent keeps this line.</span></div>`;
  return "";
}
function sendBtn(tid,k){
  const locked=tid&&S.open[tid],fork=tid&&S.branched.has(tid);
  return `<button class="send" data-send="${k}" title="${locked?"Session open elsewhere":fork?"Fork and send (Enter)":"Send (Enter)"}" ${!locked&&(S.drafts[k]||"").trim()?"":"disabled"}>${icon(fork?"fork":"up")}</button>`;
}
function inlineComposer(tid){
  const busy=!!S.running[tid],locked=!!S.open[tid],c=el("div","composer-wrap");
  c.innerHTML=sessionNote(tid)+`<div class="composer inline${locked?" locked":""}"><textarea rows="1" data-composer="${tid}" ${locked?"disabled":""} placeholder="${busy?"Agent is answering…":locked?"Session open in a terminal":"Reply in thread…"}" aria-label="Reply in thread">${esc(S.drafts[tid]||"")}</textarea>`+
    (busy?`<button class="send stop" data-stop="${tid}" title="Stop the agent">${icon("stop")}</button>`:sendBtn(tid,tid))+`</div>`;
  return c;
}
function rootComposer(tid){
  const busy=tid&&!!S.running[tid],locked=tid&&!!S.open[tid],c=el("div","composer-wrap");const k=tid||"__new";
  c.innerHTML=sessionNote(tid)+`<div class="composer${locked?" locked":""}">${composerInner(tid,k,busy)}</div>`;
  return c;
}
// Model picker plus what the chat's last run really used, as reported by the CLI.
const MODELS=["opus","sonnet","haiku","fable"];
function composerMeta(tid){
  const st=S.settings,root=tid?S.threads[S.threads[tid].root_id]:null,chosen=root?root.model||"":S.newModel||"";
  let info=null;try{info=root&&root.run_info?JSON.parse(root.run_info):null}catch{}
  const want=chosen||st.model||"",ran=info&&info.model,switched=ran&&want&&!ran.includes(want);
  const opts=[["",`Default${st.model?" ("+st.model+")":""}`],...MODELS.map(m=>[m,m[0].toUpperCase()+m.slice(1)])];
  if(chosen&&!MODELS.includes(chosen))opts.push([chosen,chosen]);
  const home=p=>esc((p||"").replace(st.home||"\u0000","~"));
  const perm=(info&&info.permission_mode)||st.permission_mode||"default",cwd=(info&&info.cwd)||(root&&root.cwd)||st.cwd;
  const hasRun=root&&Object.values(S.msgs).some(m=>m.role==="assistant");
  const facts=[ran?(switched?`next message · last ran ${esc(ran)}`:esc(ran)):hasRun?"last run not recorded":"not run yet",esc(perm),home(cwd)];
  const tip=info?`Reported by this chat's last run (Claude Code ${info.version||"?"})`:"Not run yet: the next message starts the session";
  return `<label class="c-model" title="Model for the next message in this chat and its threads. Switching models skips the prompt cache once.">`+
    `<select data-model aria-label="Model">${opts.map(([v,l])=>`<option value="${esc(v)}" ${v===chosen?"selected":""}>${esc(l)}</option>`).join("")}</select>${icon("chevdown")}</label>`+
    `<span class="c-meta" title="${esc(tip)}">${facts.join(" · ")}</span>`;
}
function composerInner(tid,k,busy){
  const locked=tid&&S.open[tid];
  return `<textarea rows="1" data-composer="${k}" ${locked?"disabled":""} placeholder="${busy?"Agent is answering…":locked?"Session open in a terminal":"Ask anything"}" aria-label="Message">${esc(S.drafts[k]||"")}</textarea>`+
    `<div class="c-row">${composerMeta(tid)}`+
    (busy?`<button class="send stop" data-stop="${tid}" title="Stop the agent">${icon("stop")}</button>`:sendBtn(tid,k))+`</div>`;
}
const grow=ta=>{ta.style.height="auto";ta.style.height=Math.min(ta.scrollHeight,260)+"px"};

async function newThread(mid,quote){
  const t=await (await api("/api/threads",{method:"POST",body:JSON.stringify({anchor_msg_id:mid,quote})})).json();
  S.threads[t.id]=t;render();
  const ta=document.querySelector(`[data-composer="${t.id}"]`);if(ta){ta.focus({preventScroll:true});ta.scrollIntoView({block:"nearest",behavior:"smooth"})}
}
async function send(k){
  const text=(S.drafts[k]||"").trim();if(!text)return;
  if(k==="__new"){const c=await (await api("/api/conversations",{method:"POST",body:JSON.stringify({model:S.newModel||null})})).json();S.drafts[c.id]=text;delete S.drafts.__new;await loadConvs();await openConv(c.id);k=c.id}
  if(S.running[k]||S.open[k])return;
  const on_branch=S.branched.has(k)?"fork":null;
  S.drafts[k]="";await stream(k,api(`/api/threads/${k}/send`,{method:"POST",body:JSON.stringify({text,on_branch})}),false,text);
}
async function wrap(tid){
  if(S.running[tid]||S.open[tid])return;
  await stream(tid,api(`/api/threads/${tid}/wrapup`,{method:"POST",body:JSON.stringify({on_branch:S.branched.has(tid)?"fork":null})}));
}
function attach(tid){stream(tid,api(`/api/threads/${tid}/stream`),true)}
async function stream(tid,req,reattach=false,draft=""){
  if(!reattach){S.running[tid]={text:"",tools:[]};if(S.threads[tid].collapsed)S.threads[tid].collapsed=0}
  render();
  let r;try{r=await req}catch(e){delete S.running[tid];
    // Refused because of the session's state: keep the draft and show the lock or fork notice instead.
    const why=e.data&&e.data.reason;
    if(why==="open"){S.open[tid]=e.data.open;S.drafts[tid]=draft;return render()}
    if(why==="branched"){S.branched.add(tid);S.drafts[tid]=draft;return render()}
    localError(tid,e.message);return}
  if(!reattach)S.branched.delete(tid);
  if(reattach)S.running[tid]={text:"",tools:[]};
  const rd=r.body.getReader(),dec=new TextDecoder();let buf="";
  for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});
    let i;while((i=buf.indexOf("\n"))>=0){const line=buf.slice(0,i);buf=buf.slice(i+1);if(line)onEvent(tid,JSON.parse(line))}}
  if(S.running[tid]){delete S.running[tid];render()}
}
function onEvent(tid,ev){
  const p=S.running[tid];
  if(ev.t==="user"){S.msgs[ev.msg.id]=ev.msg;render();reveal(`#pending-${tid}`)}
  else if(ev.t==="delta"&&p){p.text+=ev.text;const b=document.querySelector(`#pending-${tid} .body`);if(b)b.innerHTML=md(p.text)}
  else if(ev.t==="tool"&&p){p.tools.push(ev.summary);const b=document.querySelector(`#pending-${tid} .tools`);if(b)b.insertAdjacentHTML("beforeend",`<span class="tool">${icon("term")}${esc(ev.summary)}</span>`)}
  else if(ev.t==="done"){delete S.running[tid];S.msgs[ev.msg.id]=ev.msg;S.threads[tid]=ev.thread;if(ev.root)S.threads[ev.root.id]=ev.root;
    if(ev.thread.parent_id===null){const c=S.convs.find(c=>c.id===tid);if(c)c.title=ev.thread.title;renderSide()}
    render()}
  else if(ev.t==="error"){delete S.running[tid];localError(tid,ev.error)}
}
function localError(tid,msg){const id="local-"+Date.now();S.msgs[id]={id,thread_id:tid,role:"assistant",kind:"chat",text:"",tools:[],error:msg,created:Date.now()/1e3};render()}
function reveal(sel){const e=document.querySelector(sel);if(!e)return;const r=e.getBoundingClientRect(),sr=$("#scroll").getBoundingClientRect();if(r.bottom>sr.bottom-120||r.top<sr.top)e.scrollIntoView({block:"center",behavior:"smooth"})}
function setCollapsed(tid,v){S.threads[tid].collapsed=v?1:0;render();api(`/api/threads/${tid}`,{method:"PATCH",body:JSON.stringify({collapsed:v?1:0})})}
function setAllThreads(v){const ids=Object.values(S.threads).filter(t=>t.parent_id&&!!t.collapsed!==v).map(t=>t.id);ids.forEach(id=>S.threads[id].collapsed=v?1:0);render();
  ids.forEach(id=>api(`/api/threads/${id}`,{method:"PATCH",body:JSON.stringify({collapsed:v?1:0})}))}
// Turns typed in a terminal and sessions held there show up without a reload.
async function poll(){
  const id=S.conv;
  if(!id||document.hidden||Object.keys(S.running).length)return;
  let d;try{d=await (await api(`/api/conversations/${id}/live`)).json()}catch{return}
  if(S.conv!==id)return;
  const have=Object.values(S.msgs).filter(m=>!String(m.id).startsWith("local-")).length;
  if(d.count!==have)return openConv(id);
  const sig=x=>JSON.stringify([Object.keys(x.open).sort(),[...x.branched].sort()]);
  if(sig(d)!==sig({open:S.open,branched:S.branched})){S.open=d.open;S.branched=new Set(d.branched);render()}
}
setInterval(poll,4000);
function arm(id){S.armed=id;renderSide();render();setTimeout(()=>{if(S.armed===id){S.armed=null;renderSide();render()}},3500)}

document.addEventListener("click",async e=>{
  const d=e.target.closest("button,[data-c],[data-toggle],[data-fold],[data-lt]");if(!d)return;const ds=d.dataset;
  if(ds.delc){e.stopPropagation();if(S.armed!==ds.delc)return arm(ds.delc);await api("/api/threads/"+ds.delc,{method:"DELETE"});S.armed=null;if(S.conv===ds.delc){S.conv=null;history.replaceState(null,""," ");render()}return loadConvs()}
  if(ds.delt){e.stopPropagation();if(S.armed!==ds.delt)return arm(ds.delt);await api("/api/threads/"+ds.delt,{method:"DELETE"});return openConv(S.conv)}
  if(ds.c)return openConv(ds.c);
  if(ds.fold){e.stopPropagation();S.folds.has(ds.fold)?S.folds.delete(ds.fold):S.folds.add(ds.fold);saveFolds();return render()}
  if(ds.lt){e.stopPropagation();if(String(getSelection()).trim())return;const ids=ds.lt.split(","),open=ids.some(id=>!S.threads[id].collapsed);
    ids.forEach(id=>S.threads[id].collapsed=open?1:0);render();ids.forEach(id=>api(`/api/threads/${id}`,{method:"PATCH",body:JSON.stringify({collapsed:open?1:0})}));return}
  if(ds.pin){e.stopPropagation();return newThread(ds.pin,lineText(d.closest(".line")))}
  if(ds.thread)return newThread(ds.thread,null);
  if(ds.resume){e.stopPropagation();const t=S.threads[ds.resume];if(!t||!t.session_id)return;
    const cmd=resumeCommand(t);navigator.clipboard.writeText(cmd).then(()=>toast("Copied: "+cmd),()=>toast("Couldn't copy. Run: "+cmd));return}
  if("copycode" in ds){const c=d.closest("pre").querySelector("code");navigator.clipboard.writeText(c?c.textContent:"");d.innerHTML=icon("check")+"Copied";setTimeout(()=>d.innerHTML=icon("copy")+"Copy",1200);return}
  if("sidebar" in ds){document.body.classList.toggle("side-off");try{localStorage.setItem("tc-side-off",document.body.classList.contains("side-off")?"1":"")}catch{}return}
  if("newchat" in ds)return $("#newc").onclick();
  if(ds.copy){navigator.clipboard.writeText(S.msgs[ds.copy].text);d.innerHTML=icon("check");setTimeout(()=>d.innerHTML=icon("copy"),1200);return}
  if(ds.send)return send(ds.send);
  if(ds.stop)return api(`/api/threads/${ds.stop}/stop`,{method:"POST"});
  if(ds.wrap){e.stopPropagation();return wrap(ds.wrap).catch(err=>localError(ds.wrap,err.message))}
  if(ds.toggle)setCollapsed(ds.toggle,!S.threads[ds.toggle].collapsed);
});
document.addEventListener("change",e=>{if(!e.target.matches("select[data-model]"))return;const v=e.target.value;
  if(!S.conv){S.newModel=v;return render()}
  const root=S.threads[S.conv];root.model=v||null;render();api(`/api/threads/${root.id}`,{method:"PATCH",body:JSON.stringify({model:v})})});
document.addEventListener("input",e=>{const k=e.target.dataset.composer;if(!k)return;S.drafts[k]=e.target.value;grow(e.target);
  const b=e.target.parentElement.querySelector("[data-send]");if(b)b.disabled=!e.target.value.trim()});
document.addEventListener("keydown",e=>{const k=e.target.dataset&&e.target.dataset.composer;if(!k)return;
  if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();send(k)}
  if(e.key==="Escape"&&S.threads[k]&&S.threads[k].parent_id)setCollapsed(k,true)});
// Selecting words inside any message offers a thread anchored on exactly them.
const selbtn=$("#selbtn");let selCtx=null;
document.addEventListener("mouseup",e=>{if(selbtn.contains(e.target))return;setTimeout(()=>{
  const s=window.getSelection(),txt=s.toString().trim(),n=s.anchorNode&&(s.anchorNode.nodeType===1?s.anchorNode:s.anchorNode.parentElement);
  const body=n&&n.closest(".msg[data-m]>.body"),mid=body&&body.parentElement.dataset.m;
  if(!txt||!mid||!S.msgs[mid]){selbtn.style.display="none";selCtx=null;return}
  const r=s.getRangeAt(0).getBoundingClientRect();selCtx={mid,quote:txt};
  selbtn.style.display="flex";selbtn.style.top=Math.max(8,r.top-40)+"px";selbtn.style.left=Math.min(innerWidth-190,Math.max(8,r.left))+"px"},0)});
selbtn.addEventListener("click",()=>{if(selCtx)newThread(selCtx.mid,selCtx.quote);selbtn.style.display="none";window.getSelection().removeAllRanges()});
$("#newc").onclick=()=>{S.conv=null;history.replaceState(null,""," ");renderSide();render();document.querySelector("[data-composer]").focus()};
$("#unfold").onclick=()=>{S.folds.clear();saveFolds();setAllThreads(false)};
$("#fold").onclick=()=>setAllThreads(true);
try{if(localStorage.getItem("tc-side-off"))document.body.classList.add("side-off")}catch{}
(async()=>{S.settings=await (await api("/api/settings")).json().catch(()=>({}));await loadConvs();const c=location.hash.slice(1);if(c&&S.convs.some(x=>x.id===c))openConv(c);else render()})();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite file holding chats")
    parser.add_argument("--cwd", default=os.getcwd(), help="working directory of new chats' agent")
    parser.add_argument("--model", help="claude --model for every run, e.g. opus, sonnet")
    parser.add_argument("--permission-mode", help="claude --permission-mode, e.g. auto, acceptEdits, plan")
    parser.add_argument("--claude-bin", default="claude")
    parser.add_argument("--no-open", action="store_true", help="don't open the browser")
    parser.add_argument("--here", action="store_true",
                        help="open the Claude Code session running this command, starting the server if needed")
    parser.add_argument("--session", help="open this Claude Code session id, starting the server if needed")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.here or args.session:
        raise SystemExit(open_session(args))
    settings = Settings(claude_bin=args.claude_bin, model=args.model,
                        permission_mode=args.permission_mode, cwd=os.path.abspath(os.path.expanduser(args.cwd)))
    app = create_app(Store(args.db), settings)
    url = f"http://{args.host}:{args.port}"
    LOG.info("Thread GPT on %s (db %s, agent cwd %s)", url, args.db, settings.cwd)
    if not args.no_open:
        with contextlib.suppress(Exception):
            webbrowser.open(url)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/settings", timeout=1):
            return True
    except OSError:
        return False


def open_session(args: argparse.Namespace) -> int:
    """Imports a Claude Code session into the app and opens it in the browser.

    The server is started detached when none answers, so it outlives the terminal command.
    """
    home = Settings().claude_home
    sid = args.session or current_session(home)
    if not sid:
        LOG.error("no Claude Code session found: run this from inside Claude Code or pass --session ID")
        return 1
    url = f"http://{args.host}:{args.port}"
    if not _up(url):
        cmd = [sys.executable, os.path.abspath(__file__), "--host", args.host, "--port", str(args.port),
               "--db", args.db, "--cwd", args.cwd, "--claude-bin", args.claude_bin, "--no-open"]
        cmd += ["--model", args.model] if args.model else []
        cmd += ["--permission-mode", args.permission_mode] if args.permission_mode else []
        log = Path(args.db).expanduser().parent / "server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log.open("a"), stderr=subprocess.STDOUT,
                         start_new_session=True)
        for _ in range(100):
            if _up(url):
                break
            time.sleep(0.1)
        else:
            LOG.error("server did not start, see %s", log)
            return 1
        LOG.info("started Thread GPT on %s (log %s)", url, log)
    try:
        root = _post(url + "/api/import", {"session_id": sid})
    except urllib.error.HTTPError as exc:
        LOG.error("import failed: %s", json.loads(exc.read()).get("error"))
        return 1
    LOG.info("session %s is chat %s/#%s", sid, url, root["id"])
    if not args.no_open:
        webbrowser.open(f"{url}/#{root['id']}")
    return 0


if __name__ == "__main__":
    main()
