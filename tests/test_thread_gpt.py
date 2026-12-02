"""Thread GPT: fork-point resolution, prompt composition, stream parsing, HTTP flow.

The e2e tests drive the real app against a stub `claude` executable that
records its argv and answers in stream-json, so no agent or network is used.
"""
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time

import pytest
from starlette.testclient import TestClient

from thread_gpt import (
    SYSTEM_PROMPT,
    Settings,
    Store,
    StreamParser,
    build_command,
    compose_prompt,
    conversation_turns,
    create_app,
    current_session,
    fork_point,
    import_session,
    open_sessions,
    prompt_text,
    resume_leaf,
    sync_thread,
)


@pytest.fixture
def store():
    return Store(":memory:")


@pytest.fixture
def chat(store):
    """Root chat with one exchange: user `q1`, agent `a1` in session S1 at uuid U1."""
    root = store.create_root("/tmp")
    q1 = store.add_message(root["id"], "user", "q1")
    a1 = store.add_message(root["id"], "assistant", "line one\n\nline two", session_id="S1", claude_uuid="U1")
    return root, q1, a1


def test_root_start_is_fresh_session(store):
    root = store.create_root("/tmp")
    assert fork_point(store, root["id"]) is None


def test_thread_on_agent_message_forks_at_it(store, chat):
    _, _, a1 = chat
    thread = store.create_thread(a1["id"], "line two")
    assert fork_point(store, thread["id"]) == ("S1", "U1")


def test_thread_on_agent_message_ignores_later_parent_turns(store, chat):
    root, _, a1 = chat
    thread = store.create_thread(a1["id"], None)
    store.add_message(root["id"], "user", "q2")
    store.add_message(root["id"], "assistant", "a2", session_id="S1", claude_uuid="U2")
    assert fork_point(store, thread["id"]) == ("S1", "U1")


def test_thread_on_first_user_message_is_fresh(store, chat):
    _, q1, _ = chat
    thread = store.create_thread(q1["id"], None)
    assert fork_point(store, thread["id"]) is None


def test_thread_on_later_user_message_forks_before_it(store, chat):
    root, _, _ = chat
    q2 = store.add_message(root["id"], "user", "q2")
    thread = store.create_thread(q2["id"], None)
    assert fork_point(store, thread["id"]) == ("S1", "U1")


def test_nested_thread_forks_in_its_parent_thread_session(store, chat):
    _, _, a1 = chat
    thread = store.create_thread(a1["id"], None)
    store.add_message(thread["id"], "user", "sub q")
    sub_a = store.add_message(thread["id"], "assistant", "sub a", session_id="S2", claude_uuid="V1")
    nested = store.create_thread(sub_a["id"], None)
    assert fork_point(store, nested["id"]) == ("S2", "V1")


def test_nested_thread_on_user_message_of_unanswered_thread_uses_thread_origin(store, chat):
    _, _, a1 = chat
    thread = store.create_thread(a1["id"], None)
    sub_q = store.add_message(thread["id"], "user", "sub q")
    nested = store.create_thread(sub_q["id"], None)
    assert fork_point(store, nested["id"]) == ("S1", "U1")


def test_first_thread_prompt_quotes_the_line(store, chat):
    _, _, a1 = chat
    thread = store.create_thread(a1["id"], "line two")
    assert compose_prompt(store, thread, "why?") == (
        "[Side thread about this part of your answer:\n> line two]\n\nwhy?")


def test_thread_prompt_without_quote_is_plain(store, chat):
    _, _, a1 = chat
    thread = store.create_thread(a1["id"], None)
    assert compose_prompt(store, thread, "why?") == "why?"


def test_thread_on_user_message_quotes_that_message(store, chat):
    _, q1, _ = chat
    thread = store.create_thread(q1["id"], None)
    assert compose_prompt(store, thread, "rephrase") == "[Side thread about my earlier message:\n> q1]\n\nrephrase"


def test_later_thread_prompt_drops_the_quote(store, chat):
    _, _, a1 = chat
    thread = store.create_thread(a1["id"], "line two")
    store.add_message(thread["id"], "user", "why?")
    store.add_message(thread["id"], "assistant", "because", session_id="S2", claude_uuid="V1")
    assert compose_prompt(store, thread, "and?") == "and?"


def test_parent_prompt_carries_pending_wrapups(store, chat):
    root, _, a1 = chat
    thread = store.create_thread(a1["id"], "line two")
    store.update_thread(thread["id"], summary="It is fine.")
    assert compose_prompt(store, root, "next") == (
        "[Side threads concluded meanwhile:\n- On “line two”: It is fine.]\n\nnext")


def test_delivered_wrapups_are_not_repeated(store, chat):
    root, _, a1 = chat
    thread = store.create_thread(a1["id"], "line two")
    store.update_thread(thread["id"], summary="It is fine.", summary_delivered=1)
    assert compose_prompt(store, root, "next") == "next"


def test_fork_command_uses_resume_at_and_fork_flags():
    cmd = build_command(Settings(claude_bin="claude"), "hi", ("S1", "U1"), None)
    assert cmd[cmd.index("--resume"):] == ["--resume", "S1", "--resume-session-at", "U1", "--fork-session"]


def test_continue_command_resumes_in_place():
    cmd = build_command(Settings(claude_bin="claude"), "hi", ("S1", "U1"), "S2")
    assert cmd[cmd.index("--resume"):] == ["--resume", "S2"]


def test_system_prompt_is_identical_for_fork_and_continue():
    fork = build_command(Settings(), "a", ("S1", "U1"), None)
    cont = build_command(Settings(), "b", None, "S2")
    assert fork[fork.index("--append-system-prompt") + 1] == cont[cont.index("--append-system-prompt") + 1] == SYSTEM_PROMPT


def lines(*events):
    return [json.dumps(e) for e in events]


STREAM = lines(
    {"type": "system", "subtype": "init", "session_id": "S9"},
    {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "tool_use"}}},
    {"type": "assistant", "uuid": "U-tool", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": "echo hi"}}]}},
    {"type": "assistant", "uuid": "U-sub", "parent_tool_use_id": "toolu_x", "message": {"content": [
        {"type": "text", "text": "subagent noise"}]}},
    {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "text"}}},
    {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Do"}}},
    {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ne"}}},
    {"type": "assistant", "uuid": "U-final", "message": {"content": [{"type": "text", "text": "Done"}]}},
    {"type": "result", "subtype": "success", "result": "Done", "session_id": "S9"},
)


@pytest.fixture
def parsed():
    parser = StreamParser()
    events = []
    for line in ["Warning: no stdin data received", *STREAM]:
        events += parser.feed(line)
    return parser, events


def test_parser_accumulates_top_level_text(parsed):
    assert parsed[0].text == "Done"


def test_parser_records_last_top_level_uuid(parsed):
    assert parsed[0].last_uuid == "U-final"


def test_parser_records_session_id(parsed):
    assert parsed[0].session_id == "S9"


def test_parser_summarises_tool_calls(parsed):
    assert parsed[0].tools == ["Bash: echo hi"]


def test_parser_emits_ui_events(parsed):
    assert parsed[1] == [{"t": "tool", "summary": "Bash: echo hi"}, {"t": "delta", "text": "Do"},
                         {"t": "delta", "text": "ne"}]


def test_parser_separates_text_blocks():
    parser = StreamParser()
    for line in lines(
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "A"}}},
        {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "text"}}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "B"}}},
    ):
        parser.feed(line)
    assert parser.text == "A\n\nB"


def test_parser_reports_agent_error():
    parser = StreamParser()
    parser.feed(json.dumps({"type": "result", "is_error": True, "result": "boom"}))
    assert parser.error == "boom"


STUB_CLAUDE = textwrap.dedent("""\
    import json, sys, uuid
    argv = sys.argv[1:]
    with open(LOG, "a") as f:
        f.write(json.dumps(argv) + "\\n")
    prompt = argv[argv.index("-p") + 1]
    resume = argv[argv.index("--resume") + 1] if "--resume" in argv else None
    session = resume if resume and "--fork-session" not in argv else "S-" + uuid.uuid4().hex[:6]
    reply = "summary of thread" if prompt.startswith("Wrap up") else "echo: " + prompt
    for ev in [
        {"type": "system", "subtype": "init", "session_id": session, "permissionMode": "auto", "cwd": "/w",
         "model": argv[argv.index("--model") + 1] if "--model" in argv else "claude-default"},
        {"type": "stream_event", "event": {"type": "content_block_start", "content_block": {"type": "text"}}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": reply}}},
        {"type": "assistant", "uuid": "U-" + uuid.uuid4().hex[:6], "message": {"content": [{"type": "text", "text": reply}]}},
        {"type": "result", "subtype": "success", "result": reply, "session_id": session},
    ]:
        print(json.dumps(ev), flush=True)
""")


@pytest.fixture
def stub(tmp_path):
    """Stub claude executable plus the file its argv log goes to."""
    log = tmp_path / "argv.jsonl"
    script = tmp_path / "claude"
    script.write_text(f"#!{sys.executable}\nLOG = {str(log)!r}\n" + STUB_CLAUDE)
    script.chmod(0o755)
    return script, log


@pytest.fixture
def client(stub, tmp_path):
    settings = Settings(claude_bin=str(stub[0]), cwd=str(tmp_path), claude_home=tmp_path / "claude-home")
    with TestClient(create_app(Store(":memory:"), settings)) as c:
        yield c


def send(client, thread_id, text):
    """Final event of a send, after the stream completes."""
    events = [json.loads(x) for x in client.post(f"/api/threads/{thread_id}/send", json={"text": text}).text.splitlines()]
    return events[-1]


def argv_log(stub):
    return [json.loads(x) for x in stub[1].read_text().splitlines()]


@pytest.fixture
def answered(client):
    """A chat with one agent answer; returns (root id, answer message, done event)."""
    root = client.post("/api/conversations", json={}).json()
    done = send(client, root["id"], "hello")
    return root["id"], done["msg"], done


def test_send_streams_agent_answer(answered):
    assert answered[1]["text"] == "echo: hello"


def test_user_event_carries_tool_list(client):
    root = client.post("/api/conversations", json={}).json()
    events = [json.loads(x) for x in client.post(f"/api/threads/{root['id']}/send", json={"text": "hi"}).text.splitlines()]
    assert events[0]["msg"]["tools"] == []


def test_first_message_titles_the_chat(client, answered):
    assert client.get("/api/conversations").json()[0]["title"] == "hello"


def test_second_root_message_resumes_same_session(client, stub, answered):
    root_id, msg, _ = answered
    send(client, root_id, "again")
    assert argv_log(stub)[-1][argv_log(stub)[-1].index("--resume"):] == ["--resume", msg["session_id"]]


def test_thread_forks_at_anchor(client, stub, answered):
    _, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"], "quote": "echo"}).json()
    send(client, thread["id"], "why?")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("--resume"):] == ["--resume", msg["session_id"], "--resume-session-at",
                                             msg["claude_uuid"], "--fork-session"]


def test_thread_second_message_continues_fork(client, stub, answered):
    _, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    first = send(client, thread["id"], "why?")
    send(client, thread["id"], "and?")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("--resume"):] == ["--resume", first["thread"]["session_id"]]


def test_conversation_returns_nested_threads(client, answered):
    root_id, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    sub = send(client, thread["id"], "why?")["msg"]
    client.post("/api/threads", json={"anchor_msg_id": sub["id"], "quote": "deep"})
    assert len(client.get(f"/api/conversations/{root_id}").json()["threads"]) == 3


def test_wrapup_folds_thread_with_summary(client, answered):
    _, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    send(client, thread["id"], "why?")
    events = [json.loads(x) for x in client.post(f"/api/threads/{thread['id']}/wrapup").text.splitlines()]
    assert (events[-1]["thread"]["collapsed"], events[-1]["thread"]["summary"]) == (1, "summary of thread")


def test_wrapup_refused_without_agent_reply(client, answered):
    _, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    assert client.post(f"/api/threads/{thread['id']}/wrapup").status_code == 400


def test_wrapup_reaches_parent_next_prompt(client, stub, answered):
    root_id, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"], "quote": "echo"}).json()
    send(client, thread["id"], "why?")
    client.post(f"/api/threads/{thread['id']}/wrapup")
    send(client, root_id, "continue")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("-p") + 1] == (
        "[Side threads concluded meanwhile:\n- On “echo”: summary of thread]\n\ncontinue")


def test_wrapup_is_delivered_once(client, stub, answered):
    root_id, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    send(client, thread["id"], "why?")
    client.post(f"/api/threads/{thread['id']}/wrapup")
    send(client, root_id, "continue")
    send(client, root_id, "more")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("-p") + 1] == "more"


def test_delete_thread_removes_descendants(client, answered):
    root_id, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    sub = send(client, thread["id"], "why?")["msg"]
    client.post("/api/threads", json={"anchor_msg_id": sub["id"]})
    client.delete(f"/api/threads/{thread['id']}")
    assert len(client.get(f"/api/conversations/{root_id}").json()["threads"]) == 1


def test_collapse_state_persists(client, answered):
    root_id, msg, _ = answered
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    client.patch(f"/api/threads/{thread['id']}", json={"collapsed": 1})
    threads = client.get(f"/api/conversations/{root_id}").json()["threads"]
    assert [t["collapsed"] for t in threads if t["id"] == thread["id"]] == [1]


def test_empty_message_is_rejected(client, answered):
    assert client.post(f"/api/threads/{answered[0]}/send", json={"text": "  "}).status_code == 400


def test_failed_agent_run_surfaces_error(tmp_path):
    settings = Settings(claude_bin=shutil.which("false"), cwd=str(tmp_path))
    with TestClient(create_app(Store(":memory:"), settings)) as c:
        root = c.post("/api/conversations", json={}).json()
        assert send(c, root["id"], "hi")["msg"]["error"] == "agent exited early"


def test_settings_expose_model_for_the_composer(stub, tmp_path):
    settings = Settings(claude_bin=str(stub[0]), cwd=str(tmp_path), model="opus")
    with TestClient(create_app(Store(":memory:"), settings)) as c:
        assert c.get("/api/settings").json()["model"] == "opus"


def test_parser_captures_reported_run_settings():
    parser = StreamParser()
    parser.feed(json.dumps({"type": "system", "subtype": "init", "model": "claude-opus-5-5",
                            "permissionMode": "auto", "cwd": "/w", "claude_code_version": "2.1"}))
    assert parser.init == {"model": "claude-opus-5-5", "permission_mode": "auto", "cwd": "/w", "version": "2.1"}


def test_chat_model_wins_over_server_default():
    cmd = build_command(Settings(model="opus"), "hi", None, None, "sonnet")
    assert cmd[cmd.index("--model") + 1] == "sonnet"


def test_chosen_model_reaches_next_run(client, stub, answered):
    root_id, _, _ = answered
    client.patch(f"/api/threads/{root_id}", json={"model": "haiku"})
    send(client, root_id, "again")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("--model") + 1] == "haiku"


def test_thread_runs_use_the_chat_model(client, stub, answered):
    root_id, msg, _ = answered
    client.patch(f"/api/threads/{root_id}", json={"model": "sonnet"})
    thread = client.post("/api/threads", json={"anchor_msg_id": msg["id"]}).json()
    send(client, thread["id"], "why?")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("--model") + 1] == "sonnet"


def test_run_info_reports_what_the_cli_ran(client, answered):
    root_id, _, _ = answered
    client.patch(f"/api/threads/{root_id}", json={"model": "haiku"})
    done = send(client, root_id, "again")
    assert json.loads(done["root"]["run_info"])["model"] == "haiku"


def test_new_chat_can_start_with_a_model(client):
    assert client.post("/api/conversations", json={"model": "fable"}).json()["model"] == "fable"


def test_old_database_gains_new_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, root_id TEXT NOT NULL, parent_id TEXT, anchor_msg_id TEXT,"
                " quote TEXT, title TEXT, cwd TEXT, session_id TEXT, collapsed INTEGER DEFAULT 0, summary TEXT,"
                " summary_delivered INTEGER DEFAULT 0, created REAL, updated REAL)")
    old.commit()
    old.close()
    assert Store(path).create_root("/tmp", model="opus")["model"] == "opus"


# Session files written by Claude Code, and its registry of running sessions.

def rec(uuid, parent, kind, text, ts, **extra):
    """One session-file record; `ts` is seconds from now."""
    content = text if kind == "user" else [{"type": "text", "text": text}]
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() + ts))
    return {"uuid": uuid, "parentUuid": parent, "type": kind, "timestamp": stamp,
            "message": {"role": kind, "content": content}, **extra}


def write_session(home, session_id, records):
    path = home / "projects" / "-tmp" / f"{session_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def register(home, pid, session_id, **extra):
    (home / "sessions").mkdir(parents=True, exist_ok=True)
    (home / "sessions" / f"{pid}.json").write_text(json.dumps({"pid": pid, "sessionId": session_id, **extra}))


def test_resume_leaf_follows_last_prompt():
    records = [rec("a", None, "user", "q", -5), rec("b", "a", "assistant", "x", -4),
               {"type": "last-prompt", "leafUuid": "a"}]
    assert resume_leaf(records) == "a"


def test_resume_leaf_defaults_to_newest_record():
    assert resume_leaf([rec("a", None, "user", "q", -5), rec("b", "a", "assistant", "x", -4)]) == "b"


def test_prompt_text_skips_tool_results():
    record = {"message": {"content": [{"type": "tool_result", "content": "ok"}]}}
    assert prompt_text(record) is None


def test_prompt_text_skips_command_plumbing():
    assert prompt_text({"message": {"content": "<command-name>/clear</command-name>"}}) is None


def test_turn_is_keyed_by_its_last_answer_record():
    chain = [rec("a", None, "user", "q", -5), rec("b", "a", "assistant", "one", -4), rec("c", "b", "assistant", "two", -3)]
    assert conversation_turns(chain)[0]["answer_uuid"] == "c"


def test_turn_joins_answer_text_blocks():
    chain = [rec("a", None, "user", "q", -5), rec("b", "a", "assistant", "one", -4), rec("c", "b", "assistant", "two", -3)]
    assert conversation_turns(chain)[0]["answer"] == ["one", "two"]


def test_forked_copies_of_older_turns_are_not_imported(store, tmp_path):
    root = store.create_root("/tmp")
    store.update_thread(root["id"], session_id="S1")
    store.add_message(root["id"], "assistant", "mine", session_id="S1", claude_uuid="b")
    write_session(tmp_path, "S1", [rec("a", None, "user", "q", -60), rec("b", "a", "assistant", "mine", -59),
                                   rec("c", "b", "user", "old", -50), rec("d", "c", "assistant", "old a", -49)])
    assert sync_thread(store, store.thread(root["id"]), tmp_path)["imported"] == 0


def test_registered_live_session_is_open(tmp_path):
    register(tmp_path, os.getpid(), "S1")
    assert open_sessions(tmp_path)["S1"]["pid"] == os.getpid()


def test_registry_entry_of_dead_process_is_stale(tmp_path):
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    register(tmp_path, int(done.stdout), "S1")
    assert open_sessions(tmp_path) == {}


def test_registry_entry_of_reused_pid_is_stale(tmp_path):
    register(tmp_path, os.getpid(), "S1", startedAt=1000)
    assert open_sessions(tmp_path) == {}


def test_app_own_runs_are_not_open_elsewhere(tmp_path):
    register(tmp_path, os.getpid(), "S1")
    assert open_sessions(tmp_path, {os.getpid()}) == {}


@pytest.fixture
def home(tmp_path):
    return tmp_path / "claude-home"


@pytest.fixture
def terminal_turn(client, home, answered):
    """The app's answer followed by a turn typed in a terminal on the same line."""
    root_id, msg, _ = answered
    write_session(home, msg["session_id"], [
        rec("p1", None, "user", "hello", -60), rec(msg["claude_uuid"], "p1", "assistant", "echo: hello", -59),
        rec("p2", msg["claude_uuid"], "user", "yes from terminal", 5), rec("T2", "p2", "assistant", "terminal answer", 6)])
    return root_id, msg


def outside(client, root_id):
    return [m for m in client.get(f"/api/conversations/{root_id}").json()["messages"] if m["kind"] == "outside"]


def test_terminal_prompt_appears_in_the_chat(client, terminal_turn):
    assert outside(client, terminal_turn[0])[0]["text"] == "yes from terminal"


def test_terminal_answer_appears_in_the_chat(client, terminal_turn):
    assert outside(client, terminal_turn[0])[1]["claude_uuid"] == "T2"


def test_terminal_turn_is_imported_once(client, terminal_turn):
    outside(client, terminal_turn[0])
    assert len(outside(client, terminal_turn[0])) == 2


def test_live_counts_imported_turns(client, terminal_turn):
    assert client.get(f"/api/conversations/{terminal_turn[0]}/live").json()["count"] == 4


def test_send_after_terminal_turn_continues_session(client, stub, terminal_turn):
    root_id, msg = terminal_turn
    send(client, root_id, "back in the app")
    argv = argv_log(stub)[-1]
    assert argv[argv.index("--resume"):] == ["--resume", msg["session_id"]]


@pytest.fixture
def branched(client, home, answered):
    """A terminal recap hung off an earlier record, so `--resume` no longer reaches the app's answer."""
    root_id, msg, _ = answered
    write_session(home, msg["session_id"], [
        rec("p1", None, "user", "hello", -60), rec(msg["claude_uuid"], "p1", "assistant", "echo: hello", -59),
        rec("R1", "p1", "system", "recap", 5), {"type": "last-prompt", "leafUuid": "R1"}])
    return root_id, msg


def test_send_on_branched_session_is_refused(client, branched):
    r = client.post(f"/api/threads/{branched[0]}/send", json={"text": "hi"})
    assert r.json()["reason"] == "branched"


def test_live_reports_branched_thread(client, branched):
    assert client.get(f"/api/conversations/{branched[0]}/live").json()["branched"] == [branched[0]]


def test_fork_on_branch_resumes_a_copy_of_the_app_line(client, stub, branched):
    root_id, _ = branched
    client.post(f"/api/threads/{root_id}/send", json={"text": "hi", "on_branch": "fork"})
    session = client.get(f"/api/conversations/{root_id}").json()["threads"][0]["session_id"]
    argv = argv_log(stub)[-1]
    assert argv[argv.index("--resume"):] == ["--resume", session]


def test_line_copy_leaves_out_the_other_branch(client, home, branched):
    root_id, msg = branched
    client.post(f"/api/threads/{root_id}/send", json={"text": "hi", "on_branch": "fork"})
    session = client.get(f"/api/conversations/{root_id}").json()["threads"][0]["session_id"]
    copy = home / "projects" / "-tmp" / f"{session}.jsonl"
    assert [json.loads(x)["uuid"] for x in copy.read_text().splitlines()] == ["p1", msg["claude_uuid"]]


def test_fork_on_branch_moves_thread_to_new_session(client, branched):
    root_id, msg = branched
    client.post(f"/api/threads/{root_id}/send", json={"text": "hi", "on_branch": "fork"})
    assert client.get(f"/api/conversations/{root_id}").json()["threads"][0]["session_id"] != msg["session_id"]


def test_send_while_session_open_elsewhere_is_refused(client, home, answered):
    root_id, msg, _ = answered
    register(home, os.getpid(), msg["session_id"])
    r = client.post(f"/api/threads/{root_id}/send", json={"text": "hi"})
    assert r.json()["reason"] == "open"


def test_live_reports_open_session_pid(client, home, answered):
    root_id, msg, _ = answered
    register(home, os.getpid(), msg["session_id"])
    assert client.get(f"/api/conversations/{root_id}/live").json()["open"][root_id]["pid"] == os.getpid()


FAILING_CLAUDE = textwrap.dedent("""\
    import json, sys
    print("No message found with message.uuid of: X", file=sys.stderr)
    print(json.dumps({"type": "system", "subtype": "init", "session_id": "S-broken"}), flush=True)
    print(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                      "session_id": "S-broken"}), flush=True)
""")


@pytest.fixture
def failed_resume(stub, tmp_path):
    """A chat answered once, whose next run fails with a message on stderr; returns (client, root id)."""
    settings = Settings(claude_bin=str(stub[0]), cwd=str(tmp_path), claude_home=tmp_path / "claude-home")
    with TestClient(create_app(Store(":memory:"), settings)) as c:
        root = c.post("/api/conversations", json={}).json()
        send(c, root["id"], "hello")
        failing = tmp_path / "claude-failing"
        failing.write_text(f"#!{sys.executable}\n" + FAILING_CLAUDE)
        failing.chmod(0o755)
        settings.claude_bin = str(failing)
        yield c, root["id"], send(c, root["id"], "again")


def test_failed_run_shows_claude_stderr(failed_resume):
    assert "No message found" in failed_resume[2]["msg"]["error"]


def test_failed_run_keeps_the_thread_session(failed_resume):
    c, root_id, _ = failed_resume
    assert c.get(f"/api/conversations/{root_id}").json()["threads"][0]["session_id"] != "S-broken"


# Opening an existing Claude Code session in the app.

@pytest.fixture
def terminal_session(tmp_path):
    """A session typed in a terminal: two turns, the second on top of the first."""
    write_session(tmp_path, "T-1", [
        {**rec("p1", None, "user", "first question", -60), "cwd": "/work"},
        rec("a1", "p1", "assistant", "first answer", -59),
        rec("p2", "a1", "user", "second question", -30), rec("a2", "p2", "assistant", "second answer", -29)])
    return tmp_path


def test_import_brings_every_turn(store, terminal_session):
    root = import_session(store, terminal_session, "T-1")
    assert [m["text"] for m in store.thread_messages(root["id"])] == [
        "first question", "first answer", "second question", "second answer"]


def test_import_titles_chat_with_first_prompt(store, terminal_session):
    assert import_session(store, terminal_session, "T-1")["title"] == "first question"


def test_import_uses_session_folder(store, terminal_session):
    assert import_session(store, terminal_session, "T-1")["cwd"] == "/work"


def test_import_continues_the_session(store, terminal_session):
    assert import_session(store, terminal_session, "T-1")["session_id"] == "T-1"


def test_second_import_reuses_the_chat(store, terminal_session):
    first = import_session(store, terminal_session, "T-1")
    assert import_session(store, terminal_session, "T-1")["id"] == first["id"]


def test_second_import_adds_new_turns(store, terminal_session):
    root = import_session(store, terminal_session, "T-1")
    path = terminal_session / "projects" / "-tmp" / "T-1.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(rec("p3", "a2", "user", "third", 5)) + "\n")
        f.write(json.dumps(rec("a3", "p3", "assistant", "third answer", 6)) + "\n")
    import_session(store, terminal_session, "T-1")
    assert store.thread_messages(root["id"])[-1]["text"] == "third answer"


def test_unknown_session_import_is_404(client):
    assert client.post("/api/import", json={"session_id": "nope"}).status_code == 404


def test_current_session_reads_claude_env(monkeypatch, tmp_path):
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "S-env")
    assert current_session(tmp_path) == "S-env"


def test_compaction_summary_is_not_a_turn():
    chain = [{**rec("s", None, "user", "This session is being continued", -9), "isCompactSummary": True},
             rec("a", "s", "user", "real question", -5), rec("b", "a", "assistant", "x", -4)]
    assert [t["prompt"] for t in conversation_turns(chain)] == ["real question"]
