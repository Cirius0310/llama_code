# Using the app

The window is laid out like the Claude Code desktop app: sessions on the left, the
conversation in the middle, panes on the right.

![A finished task with the session details pane](screenshots/hero.png)

## Sessions and folders

- Each session works in a folder. For a new session, pick it under the message box: search
  the recent folders or type a path, **Open folder…**, or **No folder** (the session then
  works in a scratch folder of its own). In a git repository the same menu shows the
  branch and can switch it.
- The sidebar groups sessions by folder. Hover a folder's header for a **+** that starts a
  session there; Ctrl+N starts one in the current folder.
- A session's **⋯** menu: **Pin** (P), **Rename** (R), **Fork** (F: a copy of the
  conversation to try something else) and **Delete** (D, asks first). The sidebar has a
  search box.
- The model names a session once there is a task to name it after. Settings → General
  turns that off; a title you renamed is never replaced.
- Sessions are saved as they change and reopen at the next launch, with the window size.
  Starting the app again brings the open window to the front.
- One run works at a time in the whole app (llama-server has one slot). Other sessions can
  still be opened meanwhile; they are read-only until the run ends, and keep a draft.

## Writing to the agent

- Enter sends, Shift+Enter adds a line. While the agent works, Enter queues the message.
- `/compact [focus]` frees context now (see [The agent](agent.md#long-sessions));
  `/clear` starts a new session in the same folder.
- Under the box: the folder, the permission mode, the model with its effort level, and a
  ring showing how full the context is (its menu breaks it down and compacts).
- Attach images with **+**, paste or drag and drop, when the model reads images.
- **Stop** ends the run and keeps what was written so far, marked as interrupted.

## The transcript

- Each stretch of tool calls folds into one line in the order things happened, e.g.
  "Ran 2 commands, read notes.txt". Open it for the steps: commands, their output, diffs,
  the model's thinking. While the model thinks, the line previews its latest thought.
- The view follows new output until you scroll up; a button jumps back down.
- Hover a message for its time, **Copy**, **Edit** and **Rewind to here**. Editing resends
  the message and drops what came after it; a rewind drops the message and everything
  after. Either can also put back the files the agent changed since then (it asks when
  they differ). Changes made by shell commands aren't covered.
- Images the model shows with Markdown (`![caption](shots/chart.png)`) are drawn from local
  files and reloaded when the file changes. Remote images are never loaded. Click any image
  for a viewer that pages through all of them (arrow keys, Esc).
- When a run ends with an error, the error stays under the conversation, with **Retry**
  when the run can go on.

## Panes

Open them from the **⋯** menu at the top right.

- **Session details**: folder and branch, the model and llama.cpp build, context use,
  speed (with multi-token prediction, the share of drafted tokens accepted), files the
  agent changed, and the background tasks.
- **Changes**: the git diff of the folder, file by file.

  ![The Changes pane beside the agent's summary, with the sidebar hidden](screenshots/changes.png)
- **Terminal**: shell tabs in the session's folder, each a real terminal, so prompts,
  `sudo`, REPLs and full-screen programs work. Up/Down for history and Ctrl+L to clear at
  the prompt; Ctrl+C goes to the program, and **Interrupt** kills it.
- **Files**: the folder's tree with files open in tabs. Markdown is rendered with an
  outline, other files are highlighted. The filter narrows by name, or searches contents
  when it starts with `?`.
- **Background tasks**: every command the agent ran, running ones first, with live output;
  stop running ones and clear finished ones.

In a narrow window the sidebar steps aside to leave room for the conversation and panes;
its button brings it back over the content.

## Keyboard

| Key | What it does |
|---|---|
| Enter / Shift+Enter | Send / new line |
| Ctrl+N | New session in this folder |
| `/` | List the commands |
| P, R, F, D | In a session's ⋯ menu: pin, rename, fork, delete |
| 1–9 | In the model menu: pick a model. On a question or plan card: pick an answer |
| Esc | Close a menu or the image viewer |

## Settings

Settings (the menu at the top left) has these pages:

- **General**: theme, default permission mode, the llama.cpp update check, session titles
- **Model**, **Sampling**, **llama.cpp** and **Strata**: see [Models](models.md)
- **Web**: see [Web access](web.md)
- **Images**: see [Making images](images.md)
- **Permissions**: the "Always allow" rules saved per folder

The **⋯** menu at the top right has **Unload model**, which stops llama-server or Strata to
free the GPU.

On Wayland the app draws with the GPU and paces frames to the display (a steady 120 fps
on a 4K 120 Hz screen). If the window stays blank or flickers (some graphics drivers),
Settings → General → **Compatible drawing** goes back to XWayland and CPU drawing from the
next start. When the window is too blank to reach Settings, start the app with **Llama Code
(compatible drawing)** from its launcher's right-click menu, or `llama-code
--compatible-display`; `LLAMA_CODE_LEGACY_DISPLAY=1` does the same.
