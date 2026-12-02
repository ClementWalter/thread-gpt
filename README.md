# Thread GPT

A local chat UI for [Claude Code](https://docs.claude.com/en/docs/claude-code)
where **any line of an answer can start a thread**, threads nest as deep as you
like, and everything folds.

![Thread GPT: a thread opened under one line of an answer](docs/screenshot.jpg)

One answer often raises five questions. In a plain chat, asking them buries the
main line. Here each question opens right under the line it is about, gets its
own answers, and folds away. When a thread is settled, **Wrap up** turns it into
a one-line conclusion that is handed back to the main conversation.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a logged-in `claude` CLI.

```bash
uv run https://raw.githubusercontent.com/ClementWalter/thread-gpt/main/thread_gpt.py
```

It opens http://127.0.0.1:8765. Useful flags: `--cwd ~/code/project` (folder
the agent works in), `--model opus`, `--permission-mode auto`.

## Open a terminal session in it

From inside a Claude Code session, this opens that same session in the app
(starting the server in the background if needed):

```bash
uv run https://raw.githubusercontent.com/ClementWalter/thread-gpt/main/thread_gpt.py --here
```

To have Claude do it when you say "open this in thread gpt", install the skill:

```bash
mkdir -p ~/.claude/skills/thread-gpt
curl -fsSL https://raw.githubusercontent.com/ClementWalter/thread-gpt/main/skills/thread-gpt/SKILL.md \
  -o ~/.claude/skills/thread-gpt/SKILL.md
```

While the terminal session stays open, the app shows it but keeps its main line
read-only, so the two don't branch the session. Threads on any line work right
away. Turns you type in the terminal show up in the app, marked "From terminal".

## How it works

- Every thread is a real fork of the Claude Code session at the message it
  hangs from (`claude -p --resume S --resume-session-at U --fork-session`), so
  the agent sees exactly the conversation up to that line.
- **A thread costs what a reply costs.** The system prompt is identical for every
  run and the quoted line goes in the user message, so the prompt cache hits
  either way.
- Chats live in SQLite at `~/.local/share/thread-gpt/chat.db`; the agent's own
  history stays in Claude Code's session files, so any thread can be resumed in
  a terminal (the terminal button in the top bar copies the `claude --resume` command).
- The app reads Claude Code's session files to show turns typed elsewhere, to
  lock a session that another Claude Code holds open, and to fork from the
  app's last answer when someone else branched the session.

## Develop

```bash
uv run pytest
```

The tests drive the real app against a stub `claude` executable, so they need
no network and no account.

## License

MIT
