---
name: thread-gpt
description: Open the current Claude Code session in Thread GPT, a local chat UI where any line of an answer can start a nested, foldable thread. Use when the user says "open this in thread gpt", "/thread-gpt", "continue this in the threaded UI", or wants to ask several side questions about one answer without losing the main line.
---

# Thread GPT

Opens this Claude Code session as a chat in Thread GPT (local web app,
http://127.0.0.1:8765), starting the server in the background if it is not
running. Run it with the Bash tool from this session, so the script can find
the session id (`CLAUDE_CODE_SESSION_ID`):

```bash
uv run https://raw.githubusercontent.com/ClementWalter/thread-gpt/main/thread_gpt.py --here
```

Extra flags are passed to the server when it starts, e.g. `--model opus
--permission-mode auto`. `--no-open` prints the link instead of opening the
browser.

Tell the user, in one or two lines:

- The chat link the command printed.
- While this terminal session stays open, the app shows the conversation but
  its main line is read-only: two writers on one session would branch it.
  Threads started on any line work right away, since each is its own fork.
  Quitting Claude Code here unlocks the main line in the app.
