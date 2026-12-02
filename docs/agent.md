# The agent

The model works through tools, with OpenAI-style tool calls (`llama-server --jinja` for
local models). There is no limit on steps: a run ends when the model is done or you press
Stop.

## Tools

| Tool | What it does |
|---|---|
| `Read`, `LS`, `Glob`, `Grep` | Read files (images too, for models that see them), list and search |
| `Write`, `Edit` | Create and change files |
| `Bash` | Run a command in the project; the working directory carries over between calls |
| `TaskOutput`, `TaskStop`, `TaskInput` | Look at, stop, or type into a command still running |
| `WebFetch`, `WebSearch` | Read a page, search Google ([Web access](web.md)) |
| `TodoWrite` | Keep a task list |
| `History` | Search and read the whole conversation, including what compaction took out |
| `AskUserQuestion` | Ask you 1–4 multiple-choice questions |
| `ExitPlanMode` | Present a plan for approval |
| `Agent` | Hand a question or a piece of work to a subagent |
| `GenerateImage` | Make an image, only while image generation is on ([Making images](images.md)) |

## Permission modes

Pick the mode under the message box; Settings → General sets the default.

| Mode | Asks before |
|---|---|
| **Ask** (default) | edits, commands, web pages and searches |
| **Accept edits** | commands, web pages and searches |
| **Plan** | commands, web pages and searches; edits are refused until you approve a plan |
| **Bypass** | nothing |

Reading, searching files and the todo list never ask. Writing to the session's scratchpad
never asks either.

On a permission card, **Always allow** is saved for the project folder: per program for
commands (never for compound commands with `;`, `|`, `&&` and the like), per site for web
pages, and for web searches. Settings → Permissions lists and removes these rules.
**Allow all edits** lasts for the session.

## Plan mode and questions

In Plan mode the model looks around, then presents a plan. Approving it ("Yes, and accept
edits", "Yes, and manually approve edits", or "Yes, and bypass permissions" when you were
in Bypass before) switches the mode and the model carries the plan out; **Keep planning**
sends your feedback instead.

![A plan in Plan mode, waiting for approval](screenshots/plan.png)

When a choice is yours the model asks with a question card. Click an answer, press its
number, or type your own under **Other**; **Skip** tells the model you won't answer.

![The model asks how the JSON output should look before revising its plan](screenshots/question.png)

## Commands

- A command times out after 2 minutes unless the model gives another limit (at most
  10 minutes).
- Servers, watchers and long builds run in the background. When one exits, the model gets
  a notice with its status and the end of its output, once. If the agent is idle at that
  moment, it wakes up and carries on by itself; tasks you stop don't wake it. The
  **Background tasks** pane shows them all; quitting the app stops them.
- Commands that ask questions (installers, `npm create`, REPLs) run in a terminal when the
  model marks them interactive; it answers with `TaskInput`.
- When an interactive command asks for a password (`sudo`), a password card appears. What
  you type goes straight to the command, never to the model or the saved session. **Skip**
  tells the model you didn't.

## Subagents

The `Agent` tool hands a broad question ("where is X handled?") or a separate piece of work
to a subagent: `explore` (read-only) or `general`. It runs in the same server slot with the
same system prompt and tools, so the server reuses the cached start, and only its report
comes back to the main conversation. The transcript shows it on one line that opens to its
steps.

## Scratchpad and project instructions

- Each session has a scratchpad folder for the model's temporary files. It is named in the
  system prompt and deleted with the session.
- Instructions are read from `AGENTS.md`, `CLAUDE.md` or `LLAMA.md` in the project folder.
  The system prompt is built once per session, so editing them later doesn't make the
  server read the whole conversation again; start a new session to pick up changes.
- Python packages go into a virtual environment in the project; the model is told never to
  use `sudo pip`, `--user` or `--break-system-packages`.

## Long sessions

When the conversation reaches 80% of the context window:

1. Old tool outputs are cleared (the newest few stay). If that frees enough, nothing else
   happens.
2. Otherwise the model writes a summary of the older part and the newest part stays word
   for word. Next to the summary the app keeps its own record: your messages and the final
   reply to each, files changed, commands run, the todo list and running tasks. Files edited
   recently are read again.
3. Only if it is still too full are old tool outputs shortened per tool.

Nothing is lost: the transcript keeps everything, with a "Context compacted" divider, and
the model can read it back with `History`. `/compact [focus]` or the context ring's menu
compacts now.

A single tool result is cut to a sixth of the window. For local models and Strata, each
reply may think for at most half of the free context, and at most 4k tokens at Low effort,
8k at Medium and 16k above; the server then ends the thinking so the model acts. A reply
cut off by a full window is retried once.
