//! Tools exposed to the model: file ops, shell, search, web pages, a task list,
//! questions for the user and plans for approval.

pub mod ask;
pub mod bash;
pub mod chrome;
pub mod extension;
pub mod fs;
pub mod github;
pub mod image;
pub mod kwin;
pub mod mcp;
pub mod metasearch;
pub mod plan;
pub mod search;
pub mod subagent;
pub mod tasks;
pub mod web;
pub mod web_search;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

/// Max characters of tool output returned to the model (the agent also fits it
/// to the context window, `agent::fit_output`).
pub const MAX_OUTPUT_CHARS: usize = 30_000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Todo {
    pub content: String,
    /// pending | in_progress | completed
    pub status: String,
}

/// Extra structured data for the UI (not sent to the model).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Display {
    Diff { path: String, diff: String },
    Todos { todos: Vec<Todo> },
    /// Read returned an image (the image itself travels on the tool message).
    Image { path: String },
    /// The user's answers to AskUserQuestion.
    Answers { answers: Vec<ask::Answer> },
    /// What the user did with a plan (ExitPlanMode): the permission mode it was
    /// approved in (`PermissionMode::key`), or the feedback when it wasn't.
    Plan {
        mode: Option<String>,
        feedback: Option<String>,
    },
    /// What a subagent (Agent) did: its whole conversation, for the transcript
    /// (the model only gets the report, in `content`).
    Subagent(Box<SubagentRun>),
}

/// A subagent's whole conversation ([`Display::Subagent`]; boxed, so tool
/// results stay small).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SubagentRun {
    pub agent: subagent::SubKind,
    pub description: String,
    pub messages: Vec<crate::llama::client::ChatMessage>,
    pub tool_results: std::collections::HashMap<String, ToolOutput>,
    #[serde(default)]
    pub compactions: Vec<crate::agent::compact::Compaction>,
    /// Its context at the end (prompt + reply of its last request).
    pub tokens: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub display: Option<Display>,
    /// Images for the model (data URLs), attached to the tool message. Not stored
    /// here: the session keeps them on the message.
    #[serde(skip)]
    pub images: Vec<String>,
    /// How the file a Write or Edit changed was before (`crate::file_history`),
    /// for rewinding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup: Option<crate::file_history::Backup>,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            display: None,
            images: Vec::new(),
            backup: None,
        }
    }
    pub fn err(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            display: None,
            images: Vec::new(),
            backup: None,
        }
    }
    pub fn with_display(mut self, d: Display) -> Self {
        self.display = Some(d);
        self
    }
}

/// Per-session state shared by tool invocations.
#[derive(Clone)]
pub struct ToolContext {
    pub project: PathBuf,
    /// Session that owns the commands run here (labels its shell tasks).
    pub owner: String,
    /// Working directory of the Bash tool; persists across calls.
    pub cwd: Arc<Mutex<PathBuf>>,
    pub todos: Arc<Mutex<Vec<Todo>>>,
    pub cancel: CancellationToken,
    /// The session's scratchpad (`crate::scratch`): Write and Edit there run
    /// without asking. `None` where there is none (Terminal tabs, tests).
    pub scratch: Option<PathBuf>,
    /// The session's file history (`crate::file_history`): Write and Edit keep
    /// a copy of each file they change there. `None`: no copies (CLI, tests).
    pub history: Option<PathBuf>,
    /// Someone can type a password into the model's interactive commands (the
    /// app's password card): a password prompt waits for them instead of going
    /// back to the model. Not for the CLI or tests.
    pub user_types_secrets: bool,
}

impl ToolContext {
    pub fn new(project: PathBuf) -> Self {
        Self {
            cwd: Arc::new(Mutex::new(project.clone())),
            project,
            owner: String::new(),
            todos: Arc::new(Mutex::new(Vec::new())),
            cancel: CancellationToken::new(),
            scratch: None,
            history: None,
            user_types_secrets: false,
        }
    }

    /// Resolve a model-supplied path against the project directory.
    pub fn resolve(&self, p: &str) -> PathBuf {
        let p = p.trim();
        let path = if let Some(rest) = p.strip_prefix("~/") {
            dirs::home_dir().unwrap_or_default().join(rest)
        } else {
            PathBuf::from(p)
        };
        if path.is_absolute() {
            path
        } else {
            self.project.join(path)
        }
    }

    /// Path as shown to the user: relative to the project when inside it.
    pub fn display_path(&self, p: &Path) -> String {
        p.strip_prefix(&self.project)
            .map(|r| r.to_string_lossy().to_string())
            .unwrap_or_else(|_| p.to_string_lossy().to_string())
    }
}

/// Tools that never need permission (stopping a task only ends what the agent
/// started; a question or a plan waits for the user anyway).
pub const READ_ONLY_TOOLS: &[&str] = &[
    "Read",
    "LS",
    "Glob",
    "Grep",
    "TodoWrite",
    "TaskOutput",
    "TaskStop",
    "History",
    ask::NAME,
    plan::NAME,
    // Starting a subagent asks nothing; its own calls ask like any other.
    subagent::NAME,
];
/// Tools that write a file the model names (`file_path`): allowed in "accept edits"
/// mode, and inside the scratchpad in every mode.
pub const EDIT_TOOLS: &[&str] = &["Write", "Edit", image::NAME];

pub fn is_read_only(name: &str) -> bool {
    READ_ONLY_TOOLS.contains(&name)
}

pub fn is_edit(name: &str) -> bool {
    EDIT_TOOLS.contains(&name)
}

pub(crate) fn tool(name: &str, description: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": { "name": name, "description": description, "parameters": parameters }
    })
}

/// OpenAI-style tool schemas sent to llama-server. `images`: GenerateImage too
/// (Settings → Images is on).
pub fn definitions(images: bool) -> Vec<Value> {
    let mut v = vec![
        tool(
            "Read",
            "Read a text file, or look at an image (png, jpg, webp, gif, bmp). Text comes back as lines prefixed with line numbers (`N\\t`); use offset/limit for large files. Always read a file before editing it. An image you read is shown to you only; to show it to the user, put a markdown image in your reply: ![caption](path/to/image.png).",
            json!({"type":"object","properties":{
                "file_path":{"type":"string","description":"Path to the file (absolute or relative to the project)"},
                "offset":{"type":"integer","description":"1-based line number to start from"},
                "limit":{"type":"integer","description":"Number of lines to read (default 2000)"}
            },"required":["file_path"]}),
        ),
        tool(
            "Write",
            "Create a new file or completely overwrite an existing one. Prefer Edit for changing existing files.",
            json!({"type":"object","properties":{
                "file_path":{"type":"string"},
                "content":{"type":"string","description":"Full file content"}
            },"required":["file_path","content"]}),
        ),
        tool(
            "Edit",
            "Replace an exact string in a file. old_string must match the file exactly (including indentation, without the line-number prefix from Read) and be unique unless replace_all is true.",
            json!({"type":"object","properties":{
                "file_path":{"type":"string"},
                "old_string":{"type":"string","description":"Exact text to replace"},
                "new_string":{"type":"string","description":"Replacement text"},
                "replace_all":{"type":"boolean","description":"Replace every occurrence (default false)"}
            },"required":["file_path","old_string","new_string"]}),
        ),
        tool(
            "Bash",
            "Run a bash command in the project. The working directory persists between calls. Output (stdout+stderr) is truncated if very long. Commands get no input: one that asks a question reads end-of-input and usually fails. For a command that needs answers (installers, `npm create`, prompts, REPLs), set interactive: it runs in a terminal, and the call returns when it ends or waits for input, with what it printed and a task id; answer with TaskInput. A password prompt (sudo) needs interactive too: the user types the password in the app, and you see what follows. For servers, watchers or anything that runs for a long time, set run_in_background: the command keeps running, you get a task id at once, and you are notified automatically (<task-notification>) when it exits. Don't start processes with `&` in a normal call: they are stopped when the command finishes.",
            json!({"type":"object","properties":{
                "command":{"type":"string"},
                "description":{"type":"string","description":"5-10 word description of what the command does"},
                "timeout_ms":{"type":"integer","description":"Timeout in milliseconds (default 120000, max 600000)"},
                "run_in_background":{"type":"boolean","description":"Start the command and return at once (no timeout). You are notified when it exits; don't poll or sleep"},
                "interactive":{"type":"boolean","description":"Run in a terminal that takes input: returns when the command ends or waits for input (or after timeout_ms; it keeps running); answer with TaskInput"}
            },"required":["command"]}),
        ),
        tool(
            "TaskInput",
            "Type into a command started with Bash interactive: true, then wait until it ends or waits for input again, and see what it printed since. `text` is typed as is, and a newline in it presses Enter (\"y\\n\" answers a yes/no question); `keys` are pressed after it: Enter, Tab, Escape, Backspace, Up, Down, Left, Right, Space, Ctrl+C, Ctrl+D and other Ctrl+letter keys. With neither, it just waits for more output. Never type passwords.",
            json!({"type":"object","properties":{
                "task_id":{"type":"string"},
                "text":{"type":"string","description":"Text to type (a newline presses Enter)"},
                "keys":{"type":"array","items":{"type":"string"},"description":"Keys to press after the text, e.g. [\"Down\", \"Enter\"]"},
                "timeout_ms":{"type":"integer","description":"Wait at most this long for it to end or want input (default 120000, max 600000)"}
            },"required":["task_id"]}),
        ),
        tool(
            "TaskOutput",
            "Status and output so far of a background task started with Bash run_in_background. You are notified when a task exits anyway, so use this to peek at a running task, or with wait_ms to block until it finishes when you can't continue without the result.",
            json!({"type":"object","properties":{
                "task_id":{"type":"string"},
                "wait_ms":{"type":"integer","description":"Wait up to this long for the task to finish (max 600000)"}
            },"required":["task_id"]}),
        ),
        tool(
            "TaskStop",
            "Stop a background task.",
            json!({"type":"object","properties":{
                "task_id":{"type":"string"}
            },"required":["task_id"]}),
        ),
        tool(
            "Glob",
            "Find files by glob pattern (e.g. `**/*.rs`, `src/**/test_*.py`). Respects .gitignore. Results sorted by modification time, newest first.",
            json!({"type":"object","properties":{
                "pattern":{"type":"string"},
                "path":{"type":"string","description":"Directory to search (default: project root)"}
            },"required":["pattern"]}),
        ),
        tool(
            "Grep",
            "Search file contents with a regular expression. Respects .gitignore.",
            json!({"type":"object","properties":{
                "pattern":{"type":"string","description":"Regex (Rust syntax)"},
                "path":{"type":"string","description":"File or directory to search (default: project root)"},
                "glob":{"type":"string","description":"Only search files matching this glob, e.g. `*.ts`"},
                "case_insensitive":{"type":"boolean"},
                "output_mode":{"type":"string","enum":["files_with_matches","content","count"],"description":"Default files_with_matches"},
                "context":{"type":"integer","description":"Lines of context around matches (content mode)"}
            },"required":["pattern"]}),
        ),
        tool(
            "LS",
            "List a directory's entries (directories end with /).",
            json!({"type":"object","properties":{
                "path":{"type":"string","description":"Directory (default: project root)"}
            }}),
        ),
        tool(
            "WebFetch",
            "Fetch web pages (http/https) and read their content: the main text of HTML pages as Markdown (menus, ads and scripts left out; links to the same site shown as paths), plain text, JSON, the text of PDFs, or an image for you to look at. Pages that block plain requests, refuse them, or only show content with JavaScript are loaded in a browser automatically: the user's own Chrome (logged in as the user) if Settings say so. Long pages are cut: call again with `offset` to read on. If a page is still blocked, look for the information elsewhere. Pages are cached for 15 minutes.",
            json!({"type":"object","properties":{
                "urls":{"type":"array","items":{"type":"string"},"description":"One or more URLs (at most 10), fetched in parallel"},
                "offset":{"type":"integer","description":"Character offset to continue a long page from (the number the previous call gave)"},
                "browser":{"type":"boolean","description":"Load the pages in the browser right away: pages that need the user's login, or a page that came back incomplete (a table, list or text you expected is missing, often filled in by a script) (default false: plain request first)"}
            },"required":["urls"]}),
        ),
        tool(
            "WebSearch",
            "Search the web with Google (run in the user's own Chrome). Returns the results, each with its title, link and snippet, plus Google's AI Overview when there is one. Read the pages that matter with WebFetch. Results are cached for 15 minutes.",
            json!({"type":"object","properties":{
                "query":{"type":"string","description":"What to search for, as you would type it into Google: a few keywords. Put quotes only around an exact error message or name; several quoted phrases in one query often match nothing"},
                "page":{"type":"integer","description":"Results page: 1 for the first ten results (default), 2 for the next ten"}
            },"required":["query"]}),
        ),
        tool(
            "TodoWrite",
            "Create or update the task list for the current work. Send the whole list each time. Use it for multi-step tasks; keep exactly one item in_progress.",
            json!({"type":"object","properties":{
                "todos":{"type":"array","items":{"type":"object","properties":{
                    "content":{"type":"string"},
                    "status":{"type":"string","enum":["pending","in_progress","completed"]}
                },"required":["content","status"]}}
            },"required":["todos"]}),
        ),
        tool(
            "History",
            "Search or read this session's full conversation, including earlier messages that were summarized, tool outputs that were shortened or cleared to save context, and your thinking from earlier steps (it leaves the context when old outputs are cleared or the conversation is summarized). Use `query` to find text (an error message, file name, value or anything the user said); use `message` (a number from the search results or from a note like History(message=42)) to read one message in full.",
            json!({"type":"object","properties":{
                "query":{"type":"string","description":"Text to search for (case-insensitive; a regex also works)"},
                "message":{"type":"integer","description":"Message number to read in full"},
                "offset":{"type":"integer","description":"Character offset for reading a long message in pages"}
            }}),
        ),
        ask::definition(),
        plan::definition(),
        subagent::definition(),
    ];
    if images {
        v.push(image::definition());
    }
    v
}

fn s<'a>(args: &'a Value, key: &str) -> &'a str {
    args.get(key).and_then(|v| v.as_str()).unwrap_or("")
}

/// One-line human summary of a tool call, e.g. `Read src/main.rs`.
pub fn summarize(name: &str, args: &Value, ctx: Option<&ToolContext>) -> String {
    let path = |key: &str| {
        let raw = s(args, key);
        match ctx {
            Some(c) if !raw.is_empty() => c.display_path(&c.resolve(raw)),
            _ => raw.to_string(),
        }
    };
    match name {
        "Read" | "Write" | "Edit" => path("file_path"),
        "Bash" => {
            let d = s(args, "description");
            if d.is_empty() {
                s(args, "command").lines().next().unwrap_or("").to_string()
            } else {
                d.to_string()
            }
        }
        "Glob" | "Grep" => {
            let p = s(args, "pattern");
            let at = path("path");
            if at.is_empty() {
                p.to_string()
            } else {
                format!("{p} in {at}")
            }
        }
        "LS" => {
            let p = path("path");
            if p.is_empty() { ".".into() } else { p }
        }
        "TaskOutput" | "TaskStop" => s(args, "task_id").to_string(),
        "TaskInput" => {
            let typed = bash::input_summary(args);
            if typed.is_empty() {
                s(args, "task_id").to_string()
            } else {
                format!("{}: {typed}", s(args, "task_id"))
            }
        }
        "WebFetch" => match web::urls(args).as_slice() {
            [] => String::new(),
            [one] => one.clone(),
            many => format!(
                "{} pages: {}",
                many.len(),
                many.iter().map(|u| web::host_of(u)).collect::<Vec<_>>().join(", ")
            ),
        },
        "WebSearch" => web_search::query(args),
        "History" => match args.get("message").filter(|v| !v.is_null()) {
            Some(m) => format!("message {}", m.as_str().map_or_else(|| m.to_string(), str::to_string)),
            None => s(args, "query").to_string(),
        },
        "TodoWrite" => {
            let n = args
                .get("todos")
                .and_then(|t| t.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            format!("{n} tasks")
        }
        ask::NAME => ask::summary(args),
        subagent::NAME => subagent::parse(args).map(|c| c.description).unwrap_or_default(),
        plan::NAME => plan::summary(args),
        image::NAME => image::summary(args),
        _ => String::new(),
    }
}

/// Parse arguments (tolerating models that wrap JSON in strings) and run a tool.
/// The output is cut to [`MAX_OUTPUT_CHARS`].
pub async fn execute(name: &str, raw_args: &str, ctx: &ToolContext) -> ToolOutput {
    let out = execute_uncut(name, raw_args, ctx).await;
    ToolOutput {
        content: truncate(&out.content, MAX_OUTPUT_CHARS),
        ..out
    }
}

/// [`execute`] without cutting the output, for callers that cut it themselves
/// (the agent fits it to the context window).
pub async fn execute_uncut(name: &str, raw_args: &str, ctx: &ToolContext) -> ToolOutput {
    let args = match parse_args(raw_args) {
        Ok(a) => a,
        Err(e) => return ToolOutput::err(format!("Invalid JSON arguments for {name}: {e}")),
    };
    match name {
        "Read" => fs::read(&args, ctx).await,
        "Write" => fs::write(&args, ctx).await,
        "Edit" => fs::edit(&args, ctx).await,
        "LS" => fs::ls(&args, ctx).await,
        "Bash" => bash::run(&args, ctx).await,
        "Glob" => search::glob(&args, ctx).await,
        "Grep" => search::grep(&args, ctx).await,
        "TodoWrite" => todo_write(&args, ctx),
        "TaskOutput" => bash::task_output(&args, ctx).await,
        "TaskStop" => bash::task_stop(&args, ctx).await,
        "TaskInput" => bash::task_input(&args, ctx).await,
        "WebFetch" => web::run(&args, ctx).await,
        "WebSearch" => web_search::run(&args, ctx).await,
        // Answered by the user through the agent loop, never run here.
        ask::NAME => ToolOutput::err(format!("{} needs the app to show the questions.", ask::NAME)),
        plan::NAME => ToolOutput::err(format!("{} needs the app to show the plan.", plan::NAME)),
        subagent::NAME => ToolOutput::err(format!("{} runs in the agent loop.", subagent::NAME)),
        image::NAME => ToolOutput::err(format!("{} runs in the agent loop.", image::NAME)),
        other => ToolOutput::err(format!(
            "Unknown tool `{other}`. Available: Read, Write, Edit, Bash, TaskOutput, TaskStop, TaskInput, Glob, Grep, LS, WebFetch, WebSearch, TodoWrite, History, AskUserQuestion, ExitPlanMode, Agent, GenerateImage (when image generation is on)"
        )),
    }
}

pub fn parse_args(raw: &str) -> Result<Value, serde_json::Error> {
    let raw = if raw.trim().is_empty() { "{}" } else { raw };
    let v: Value = serde_json::from_str(raw)?;
    match v {
        Value::String(inner) => serde_json::from_str(&inner),
        v => Ok(v),
    }
}

fn todo_write(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let todos: Vec<Todo> = match args.get("todos").cloned().map(serde_json::from_value) {
        Some(Ok(t)) => t,
        Some(Err(e)) => return ToolOutput::err(format!("Invalid todos: {e}")),
        None => return ToolOutput::err("Missing `todos`"),
    };
    *ctx.todos.lock().unwrap() = todos.clone();
    ToolOutput::ok("Task list updated.").with_display(Display::Todos { todos })
}

/// Keep the head and tail of long output.
pub fn truncate(text: &str, max: usize) -> String {
    let total = text.chars().count();
    if total <= max {
        return text.to_string();
    }
    let half = max / 2;
    let head: String = text.chars().take(half).collect();
    let tail: String = text.chars().skip(total - half).collect();
    let omitted = total - 2 * half;
    format!("{head}\n\n... [{omitted} characters truncated] ...\n\n{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_args_unwraps_string_json() {
        let v = parse_args("\"{\\\"a\\\":1}\"").unwrap();
        assert_eq!(v["a"], 1);
        assert_eq!(parse_args("").unwrap(), json!({}));
    }

    #[test]
    fn truncate_keeps_head_and_tail() {
        let t = truncate(&"a".repeat(50).to_string().replace("aaaaa", "abcde"), 10);
        assert!(t.contains("truncated"));
        assert!(t.starts_with("abcde"));
    }

    #[test]
    fn web_search_summary_is_the_query() {
        assert_eq!(summarize("WebSearch", &json!({"query": " rust wreq "}), None), "rust wreq");
        assert!(definitions(false).iter().any(|d| d["function"]["name"] == "WebSearch"));
    }

    #[tokio::test]
    async fn unknown_tool_is_error() {
        let ctx = ToolContext::new(std::env::temp_dir());
        assert!(execute("Nope", "{}", &ctx).await.is_error);
    }
}
