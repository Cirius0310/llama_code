//! The agent loop: stream a completion, run requested tools, feed results back.

pub mod compact;
pub mod history;
pub mod ledger;
pub mod permissions;
pub mod subagent;
pub mod title;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use crate::llama::client::{self, ChatMessage, ChatRequest, StreamEvent, Usage};
use crate::tools::subagent::{EXPLORE_THINKING_BUDGET, Role, SubKind};
use crate::tools::{self, Todo, ToolContext, ToolOutput};
use compact::{Compaction, View, clear_target, compact_at, tokens_at};
use permissions::{Decision, PermissionMode, decide_call, rule_keys};

#[derive(Debug, Clone, PartialEq)]
pub enum PermissionReply {
    Allow,
    AlwaysAllow,
    Deny(Option<String>),
}

pub type ReplySlot = Arc<Mutex<Option<oneshot::Sender<PermissionReply>>>>;
/// Where the app sends the user's answers to AskUserQuestion.
pub type AnswerSlot = Arc<Mutex<Option<oneshot::Sender<tools::ask::QuestionReply>>>>;
/// Where the app sends what the user did with a plan (ExitPlanMode).
pub type PlanSlot = Arc<Mutex<Option<oneshot::Sender<tools::plan::PlanReply>>>>;

#[derive(Debug)]
pub enum AgentEvent {
    ContentDelta(String),
    ReasoningDelta(String),
    ToolCallStreaming(String),
    AssistantMessage(ChatMessage),
    ToolStart {
        id: String,
    },
    PermissionRequest {
        id: String,
        name: String,
        args: Value,
        reply: ReplySlot,
    },
    /// The model asked the user questions (AskUserQuestion); the run waits for
    /// the answers.
    Question {
        id: String,
        questions: Vec<tools::ask::Question>,
        reply: AnswerSlot,
    },
    /// The model presented a plan (ExitPlanMode); the run waits for the user to
    /// approve it or ask for changes.
    PlanApproval {
        id: String,
        plan: String,
        reply: PlanSlot,
    },
    ToolResult {
        id: String,
        output: ToolOutput,
        message: ChatMessage,
    },
    /// What a running tool is doing (GenerateImage: "Step 12/25").
    ToolProgress {
        id: String,
        text: String,
    },
    /// The app's llama-server was paused for a tool (GenerateImage) and what became of it.
    Server(crate::llama::server::ServerChange),
    Todos(Vec<Todo>),
    /// Progress of the subagent started by the Agent call `call` (its permission
    /// requests come as `PermissionRequest`, like the main run's).
    Subagent {
        call: String,
        update: SubUpdate,
    },
    /// A background task ended; this message tells the model.
    TaskNotice(ChatMessage),
    /// A note from the app to the model (e.g. after a reply was cut off).
    Note(ChatMessage),
    Usage(Usage),
    /// The context is being summarized.
    Compacting,
    Compacted(Compaction),
    /// Old tool outputs before this message index were cleared from the context.
    Cleared(usize),
    /// What the next request is made of (estimated), for the context menu.
    Context(compact::ContextInfo),
    Error(String),
    Finished(RunResult),
}

/// What a subagent did, for the app's live view of it.
#[derive(Debug)]
pub enum SubUpdate {
    /// A reply of the subagent (with its tool calls), or a note to it.
    Message(ChatMessage),
    ToolStart(String),
    ToolResult {
        id: String,
        output: Box<ToolOutput>,
        message: ChatMessage,
    },
    Usage(Usage),
    /// What it is doing besides thinking and running tools (e.g. compacting).
    Status(Option<String>),
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub messages: Vec<ChatMessage>,
    pub tool_results: HashMap<String, ToolOutput>,
    pub always_allow: HashSet<String>,
    pub compactions: Vec<Compaction>,
    pub clear_before: usize,
    pub token_ratio: Option<f64>,
    pub cancelled: bool,
}

pub struct AgentRun {
    /// Where requests go: the app's llama-server or OpenRouter.
    pub endpoint: client::Endpoint,
    pub system_prompt: String,
    pub messages: Vec<ChatMessage>,
    pub tool_results: HashMap<String, ToolOutput>,
    pub always_allow: HashSet<String>,
    /// Shared so the UI can switch modes while the agent runs.
    pub mode: Arc<Mutex<PermissionMode>>,
    pub sampling: crate::config::Sampling,
    /// Reasoning effort for the chat template (`None` = template default).
    pub effort: Option<String>,
    /// The template's default effort (sizes the thinking budget when `effort` is `None`).
    pub default_effort: Option<String>,
    /// Effort used when writing compaction summaries (e.g. "low"), if supported.
    pub summary_effort: Option<String>,
    pub ctx: ToolContext,
    /// Context window of the loaded model, in tokens.
    pub n_ctx: u64,
    /// Earlier compactions (the last one defines what is sent to the model).
    pub compactions: Vec<Compaction>,
    /// Tool outputs before this message index are cleared from the context.
    pub clear_before: usize,
    /// Tokens per character measured on an earlier request, if any.
    pub token_ratio: Option<f64>,
    /// The server has a vision projector loaded (images can be sent).
    pub vision: bool,
    /// The user's agent, or a subagent of it (`agent::subagent`).
    pub role: Role,
    /// The app's llama-server or Strata, paused while GenerateImage makes an image
    /// (`None`: left alone, e.g. in tests or with OpenRouter).
    pub server: Option<crate::llama::server::Pausable>,
    /// GenerateImage is offered (Settings → Images is on).
    pub images: bool,
}

/// What a run needs to know about the configured model's sampling and effort.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunSettings {
    pub sampling: crate::config::Sampling,
    /// Effort chosen for the model; `None` leaves it to the chat template.
    pub effort: Option<String>,
    /// The level the chat template uses when none is given.
    pub default_effort: Option<String>,
    pub summary_effort: Option<String>,
}

/// Sampling and effort settings for the configured model.
/// Effort values the model's chat template doesn't know are dropped.
pub fn model_run_settings(cfg: &crate::config::Config) -> RunSettings {
    if cfg.model_source == crate::config::ModelSource::Strata {
        // Strata's levels for the model's kind (its run config's `arch`).
        let s = cfg.strata.model_settings();
        let (levels, default) = crate::strata::effort_levels_of(cfg.strata.model.as_deref());
        return RunSettings {
            effort: s.effort.filter(|e| levels.contains(e)),
            summary_effort: summary_effort(&levels),
            default_effort: Some(default),
            sampling: s.sampling,
        };
    }
    if cfg.model_source == crate::config::ModelSource::OpenRouter {
        // Levels from OpenRouter's model list (fetched when the run connected).
        let s = cfg.openrouter.model_settings();
        let info = cfg
            .openrouter
            .model
            .as_deref()
            .and_then(crate::openrouter::cached_model);
        let levels = info.as_ref().map(|i| i.effort_levels()).unwrap_or_default();
        return RunSettings {
            effort: s.effort.filter(|e| levels.contains(e)),
            summary_effort: summary_effort(&levels),
            default_effort: info.and_then(|i| i.default_effort),
            sampling: s.sampling,
        };
    }
    let ms = cfg.model_settings();
    let info = cfg
        .model_path
        .as_deref()
        .and_then(crate::models::gguf::cached_info);
    let (levels, default_effort) = info
        .map(|i| (i.effort_levels, i.default_effort))
        .unwrap_or_default();
    RunSettings {
        effort: ms.effort.filter(|e| levels.contains(e)),
        summary_effort: summary_effort(&levels),
        default_effort,
        sampling: ms.sampling,
    }
}

/// Effort for compaction summaries: medium where the template has it. A summary
/// is permanent (whatever it gets wrong stays wrong), so it is worth some
/// thinking, but not the long deliberation of the highest levels. Templates
/// without a medium level get low; on/off templates get off.
fn summary_effort(levels: &[String]) -> Option<String> {
    ["medium", "low", "off"]
        .into_iter()
        .find(|l| levels.iter().any(|x| x == l))
        .map(String::from)
}

pub use crate::tools::fs::image_data_url;

/// Everything a compaction needs.
pub struct CompactJob<'a> {
    pub endpoint: &'a client::Endpoint,
    pub system_prompt: &'a str,
    pub messages: &'a [ChatMessage],
    pub tool_results: &'a HashMap<String, ToolOutput>,
    /// The compaction in effect (the new one builds on it).
    pub previous: Option<&'a Compaction>,
    pub clear_before: usize,
    pub n_ctx: u64,
    /// Tokens per character.
    pub ratio: f64,
    pub tokens_before: u64,
    pub manual: bool,
    /// Compact even if it frees little (the server said the context overflowed).
    pub force: bool,
    pub focus: Option<&'a str>,
    pub summary_effort: Option<&'a str>,
    pub todos: &'a [Todo],
    /// Owner of the session's shell tasks (to list the running ones).
    pub owner: &'a str,
    pub project: &'a Path,
    /// GenerateImage is among the tools (for the size of the tool list).
    pub images: bool,
}

/// Characters of the tool definitions sent with every request (`images`:
/// GenerateImage among them).
pub fn tool_overhead(images: bool) -> usize {
    serde_json::to_string(&tools::definitions(images)).map_or(0, |s| s.len())
}

/// Summarize everything before a new split point. `Ok(None)` if nothing can be dropped.
///
/// The split keeps about an eighth of the window verbatim (measured without the
/// thinking), and the newest of those steps keep their thinking within a further
/// sixteenth; less of both when that would leave the context above
/// [`compact::after_target`]. The summary comes with a
/// ledger the app builds from the full history and with the current contents of
/// recently edited files, as far as they fit.
pub async fn compact_messages(
    job: CompactJob<'_>,
    cancel: &tokio_util::sync::CancellationToken,
) -> anyhow::Result<Option<Compaction>> {
    let start = job.previous.map_or(0, |c| c.at);
    let n = job.n_ctx as f64;
    let overhead = tool_overhead(job.images);
    let running: Vec<String> = tools::tasks::registry()
        .list(job.owner)
        .into_iter()
        .filter(|t| t.status == tools::tasks::TaskStatus::Running)
        .map(|t| format!("{}: `{}`", t.id, t.command))
        .collect();
    let user_budget = (n * 0.08 / job.ratio) as usize;
    let plan_chars = compact::plan_budget(job.n_ctx);
    let size = |c: &Compaction| {
        let view = View {
            compaction: Some(c),
            clear_before: job.clear_before,
            trim: false,
            plan_chars,
        };
        tokens_at(
            compact::request_chars(
                &compact::request_messages(job.system_prompt, job.messages, &view),
                overhead,
            ),
            job.ratio,
        )
    };
    let mut plan: Option<Compaction> = None;
    for keep in [0.12, 0.08, 0.04] {
        let keep_chars = (n * keep / job.ratio) as usize;
        let Some(at) = compact::split_point(job.messages, start, keep_chars) else {
            break;
        };
        // The newest kept steps keep their thinking, up to half the size of the
        // rest of the kept part (a share of the window: a large one keeps more).
        let thinking_before = compact::thinking_kept_from(job.messages, at, keep_chars / 2);
        if plan.as_ref().is_some_and(|p| p.at == at && p.thinking_before == thinking_before) {
            continue;
        }
        // The task's plan thoughts from the summarized part go along word for word
        // (those in the kept part stay where they are).
        let plan_text: Vec<String> = compact::plan_thoughts(job.messages, thinking_before, plan_chars)
            .into_iter()
            .filter(|&(i, _)| i < at)
            .filter_map(|(i, keep)| {
                job.messages[i].reasoning_content.as_deref().map(|r| compact::thought_end(r, keep))
            })
            .collect();
        let c = Compaction {
            at,
            summary: compact::reserve_summary(),
            tokens_before: job.tokens_before,
            tokens_after: 0,
            manual: job.manual,
            ledger: ledger::build(
                &job.messages[..at],
                job.tool_results,
                job.todos,
                &running,
                user_budget,
                // Split inside a turn: that turn's work goes on in the kept part.
                job.messages
                    .get(at)
                    .is_some_and(|m| m.role != "user" || m.kind.is_some()),
            ),
            restored: Vec::new(),
            focus: job.focus.map(str::to_string),
            thinking_before,
            plan: (!plan_text.is_empty()).then(|| plan_text.join("\n\n[...]\n\n")),
            cost: 0.0,
        };
        let fits = size(&c) as f64 <= compact::after_target() * n;
        plan = Some(c);
        if fits {
            break;
        }
    }
    let Some(mut c) = plan else {
        return Ok(None);
    };
    if !job.manual && !job.force {
        // Not worth a model call if it frees little, e.g. when the latest step
        // alone is what fills the context (trimming handles that).
        let current = tokens_at(
            compact::request_chars(
                &compact::request_messages(
                    job.system_prompt,
                    job.messages,
                    &View {
                        compaction: job.previous,
                        clear_before: job.clear_before,
                        trim: false,
                        plan_chars,
                    },
                ),
                overhead,
            ),
            job.ratio,
        );
        if size(&c) as f64 > current as f64 - 0.05 * n {
            return Ok(None);
        }
    }
    let room = (compact::after_target() * n - size(&c) as f64).max(0.0);
    c.restored = ledger::restore_files(
        job.messages,
        c.at,
        job.tool_results,
        job.project,
        (n * 0.06 / job.ratio) as usize,
        (room / job.ratio) as usize,
    );
    (c.summary, c.cost) = compact::summarize(
        job.endpoint,
        &job.messages[start..c.at],
        job.previous.map(|p| p.summary.as_str()),
        job.n_ctx,
        job.ratio,
        job.focus,
        client::Thinking::of(job.summary_effort),
        cancel,
    )
    .await?;
    c.tokens_after = size(&c);
    Ok(Some(c))
}

/// Build the system prompt with environment info and project instructions.
/// `scratch`: the session's scratchpad (`crate::scratch`), if it has one.
/// The system prompt. `images`: GenerateImage is offered (Settings → Images is on),
/// and the prompt says how to use it.
pub fn system_prompt(project: &Path, model_name: &str, scratch: Option<&Path>, images: bool) -> String {
    let is_git = project.join(".git").exists();
    let mut s = format!(
        "You are Llama Code, an interactive coding agent running locally (model: {model_name}). \
You help the user with software engineering tasks in their project by using the available tools.\n\n\
# How to work\n\
- Be concise and direct. Use GitHub-flavored markdown. Do not narrate tool calls you are about to make at length.\n\
- Use tools to inspect the project instead of guessing. For a question that spans several files (how something works, where something is handled), start an explore subagent with the Agent tool first; use Glob/Grep/LS and Read yourself for a specific file or a quick lookup.\n\
- Always Read a file before editing it. Edit needs old_string copied exactly from the file (no line-number prefixes) and unique.\n\
- Prefer Edit for changes to existing files; use Write only for new files or full rewrites.\n\
- Use Bash to build, run tests and use git. Commands run in a persistent shell rooted at the project. They get no input: when one needs answers (an installer's questions, a prompt), run it with Bash interactive: true and answer with TaskInput. Never type passwords: when a command asks for one (sudo), the app has the user type it, and you see what the command prints next.\n\
- Use WebSearch to find things on the web (Google results with links and snippets) and WebFetch to read pages: documentation, issues, articles, or a URL the user gives you. Search when you don't know the address; fetch directly when you do (docs.rs, the project's repository, the package registry).\n\
- For tasks with several steps, keep a task list with TodoWrite and update it as you go.\n\
- When a decision is the user's to make (a choice between approaches, a preference, a requirement the request leaves open), ask with AskUserQuestion instead of guessing. Don't ask what you can find out yourself.\n\
- After making changes, verify them (build, run tests) when possible, and report results honestly.\n\
- Don't commit, push, or delete things unless the user asked.\n\
- When you are done, give a short summary of what changed.\n\n\
# Installing packages\n\
Never install packages into the system Python or other global environments. For Python, use a virtual environment in the project: reuse one that already exists (.venv, venv, env, or the one uv/poetry/pipenv manage), otherwise create one with `python3 -m venv .venv` (or `uv venv` if the project uses uv). Then install and run with that environment's own binaries, e.g. `.venv/bin/pip install requests` and `.venv/bin/python script.py`, since only the working directory carries over between Bash calls, so `source .venv/bin/activate` does not last. Do not use `sudo pip`, `pip install --user`, or `--break-system-packages`. For Node, install into the project (`npm install`), not with `-g`. If something truly has to be installed system-wide (apt, global tools), ask the user first.\n\n\
# Subagents\n\
Your context window is small, and everything you read stays in it for the rest of the session. The Agent tool hands a task to a subagent: it starts with an empty context, does the searching and reading, and returns only its report. So when answering means reading more than two or three files or searching across the project (how does X work, where is Y handled, what uses Z), start an `explore` subagent (read-only) instead of reading yourself, and keep your own context for the work. Use `general` for a self-contained task that also changes files. Write a complete brief: the subagent knows nothing of this conversation. The user doesn't see the report, so tell them what matters from it. Read a file yourself when you already know it's the one you need, and make the edits of your own task yourself.\n\n\
# Background commands\n\
For servers, watchers, long builds or test suites, call Bash with run_in_background: true. It returns a task id at once and the command keeps running. When it exits you are told automatically: a user turn containing <task-notification> arrives with its status, exit code and the end of its output. So never poll it or run sleep to wait: keep working on something else, or end your turn (say what you are waiting for) and you will be woken up when it finishes. A <task-notification> comes from the app, not the user: act on it (report the result, fix a failure, continue the work). Use TaskOutput with wait_ms only when you can't do anything else until the result is in; stop tasks you no longer need with TaskStop.\n\n\
# Showing images\n\
This app displays images inside the conversation, so you CAN show the user image files. Put a markdown image in your reply and the user sees the picture right there: ![short caption](path/to/image.png). Paths may be relative to the working directory or absolute; only local files are shown. Use this whenever the user wants to see an image, or to show a screenshot, chart or picture you made. You can also look at an image yourself with the Read tool.\n\n\
# Environment\n\
- Working directory: {}\n\
- Is a git repository: {is_git}\n\
- Platform: {} \n\
- Today's date: {}\n",
        project.display(),
        std::env::consts::OS,
        chrono::Local::now().format("%Y-%m-%d"),
    );
    if scratch == Some(project) {
        s.push_str(
            "\n# No project folder\n\
This session has no project folder: the working directory is the session's own folder, which is deleted with the session. Put the files you make there, not in /tmp; Write and Edit never ask the user for permission in it. When you mention a file in it to the user, write its full absolute path.\n",
        );
    } else if let Some(dir) = scratch {
        s.push_str(&format!(
            "- Scratchpad directory: {}\n\n\
# Temporary files\n\
Put temporary files in the scratchpad directory, not in the project and not in /tmp: scripts you write to try something out, intermediate results, logs, test output, screenshots. It belongs to this session only, and Write and Edit never ask the user for permission there. It is deleted with the session, so anything the user should keep belongs in the project. When you mention a file in the scratchpad to the user, write its full absolute path.\n",
            dir.display()
        ));
    }
    if images {
        s.push_str(IMAGES_SECTION);
    }
    for name in ["AGENTS.md", "CLAUDE.md", "LLAMA.md"] {
        if let Ok(text) = std::fs::read_to_string(project.join(name)) {
            let text: String = text.chars().take(20_000).collect();
            s.push_str(&format!("\n# Project instructions ({name})\n{text}\n"));
        }
    }
    s
}

/// How to make images, while GenerateImage is offered. MOSS-Image works best at 1 to
/// 2 megapixels (the user wants 2 unless they say otherwise) and with long, detailed
/// prompts, and it draws text well.
const IMAGES_SECTION: &str = "\n# Making images\n\
GenerateImage draws a picture from a description with a local image model and saves it as a PNG. \
The model, MOSS-Image, works best with long, detailed prompts: write a full paragraph rather than a short phrase or a \
few keywords, describing the subject, composition and camera angle, style or medium, lighting, colors and mood, and \
fill in the details the user left open. It is also good at drawing text, so it can make posters, signs, book covers, \
labels and title cards with legible words: put the exact text in double quotes in the prompt. \
Keep the names the user gives (characters, people, series, artists, styles) in the prompt, each with a short description of \
their look: the model may know them, and fan art and pictures of known characters are fine to make for the user. \
Unless the user asks for a particular size, make images of about 2 megapixels: leave width and height out and give \
aspect_ratio for the shape the picture calls for (1:1, 4:3 or 3:4, 3:2 or 2:3, 16:9 or 9:16; a banner is wide, a poster \
or phone wallpaper tall), and the image is made at about 2 megapixels in that shape. Pass width and height only when \
the user gives a size (sides are multiples of 16, 512 to 2048). \
Each image takes a minute or two while you are paused, so make only the images the task needs.\n";

fn interrupted(id: &str) -> (ChatMessage, ToolOutput) {
    let out = ToolOutput::err("Tool call was interrupted by the user.");
    (ChatMessage::tool(id, &out.content), out)
}

/// Notification messages for `owner`'s background tasks that ended unreported.
pub fn pending_notices(owner: &str) -> Vec<ChatMessage> {
    let reg = tools::tasks::registry();
    reg.take_finished(owner)
        .iter()
        .map(|t| ChatMessage::task_notice(&t.id, tools::tasks::notification(t)))
        .collect()
}

/// Estimated tokens of the next request before trimming. Trimming is decided on
/// this size, which doesn't shrink when trimming does, so it doesn't flip on and
/// off (each flip would make llama-server reprocess the prompt from that point).
fn untrimmed_estimate(run: &AgentRun, overhead: usize, ratio: f64) -> u64 {
    let view = View {
        compaction: run.compactions.last(),
        clear_before: run.clear_before,
        trim: false,
        plan_chars: compact::plan_budget(run.n_ctx),
    };
    tokens_at(
        compact::request_chars(
            &compact::request_messages(&run.system_prompt, &run.messages, &view),
            overhead,
        ),
        ratio,
    )
}

/// Clear old tool outputs (keeping the newest few). With `must_fit`, only if
/// that brings the request under [`clear_target`].
fn try_clear(run: &mut AgentRun, overhead: usize, ratio: f64, n_ctx: f64, must_fit: bool) -> bool {
    let view = View {
        compaction: run.compactions.last(),
        clear_before: run.clear_before,
        trim: false,
        plan_chars: compact::plan_budget(run.n_ctx),
    };
    let Some(at) = compact::next_clear_point(&run.messages, &view) else {
        return false;
    };
    let cleared = View {
        clear_before: at,
        ..view
    };
    let est = tokens_at(
        compact::request_chars(
            &compact::request_messages(&run.system_prompt, &run.messages, &cleared),
            overhead,
        ),
        ratio,
    );
    if must_fit && est as f64 > clear_target() * n_ctx {
        return false;
    }
    run.clear_before = at;
    true
}

/// The largest thinking budget of one response: twice the longest useful thinking
/// seen in practice (13–17k tokens; the user asked for every tier doubled on
/// 2026-12-03), still short of the 45–51k a model spends when it drafts a whole
/// program in its head and never acts.
const MAX_REASONING: u32 = 32_768;
const MIN_REASONING: u32 = 512;

/// Most thinking one response may do at an effort level. Only the highest levels
/// get [`MAX_REASONING`]: templates' lower levels often just ask for less thinking
/// (Qwen3.8's medium asks for nothing at all), and the model may not listen.
pub fn effort_cap(effort: Option<&str>) -> u32 {
    match effort {
        Some("none" | "minimal") => 4_096,
        Some("low") => 8_192,
        Some("medium") => 16_384,
        _ => MAX_REASONING,
    }
}

/// Thinking budget for a request of `prompt` tokens: half of what is left of the
/// window (the other half is for the answer that follows), at most the cap of the
/// effort level (`effort`: the level in use, the template's default if none was
/// chosen) and at least [`MIN_REASONING`]. `setting` is the model's Thinking budget
/// in Settings ([`crate::config::Sampling::thinking_budget`]): a number replaces the
/// effort's cap (and may go below the floor), `Some(0)` turns the budget off.
/// `None` when thinking or the budget is off.
pub fn reasoning_budget(n_ctx: f64, prompt: u64, effort: Option<&str>, setting: Option<u32>) -> Option<u32> {
    if effort == Some("off") || setting == Some(0) {
        return None;
    }
    let cap = setting.unwrap_or_else(|| effort_cap(effort));
    let free = (n_ctx - prompt as f64).max(0.0);
    Some(((free / 2.0) as u32).clamp(MIN_REASONING.min(cap), cap))
}

/// The note that tells the model its reply was cut off at the end of the window
/// (and discarded). `thinking_only`: it never got past thinking.
fn cut_off_note(tokens: u64, thinking_only: bool) -> ChatMessage {
    let n = thousands(tokens);
    if thinking_only {
        ChatMessage::note(
            &format!("Reply cut off after {n} tokens of thinking, before it did anything. Asked the model to act in smaller steps."),
            &format!("Your previous reply was cut off: you thought for {n} tokens without acting, until the context window was full, so that reply was discarded. Don't plan everything in advance. Take the next concrete step now with a tool call, and write each file as soon as you know its content."),
        )
    } else {
        ChatMessage::note(
            &format!("Reply cut off after {n} tokens at the end of the context window. Asked the model to continue in smaller steps."),
            &format!("Your previous reply was cut off after {n} tokens because it reached the end of the context window, so it was discarded and any tool call in it did not run. Continue in smaller steps: keep each reply short, and write a large file in parts (Write the first part, then add the rest with Edit)."),
        )
    }
}

/// 51234 -> "51,234".
pub(crate) fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// [`run`] behind a box: a subagent's run is awaited inside the main one.
pub(crate) fn run_boxed(
    r: AgentRun,
    events: UnboundedSender<AgentEvent>,
) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
    Box::pin(run(r, events))
}

pub async fn run(mut run: AgentRun, events: UnboundedSender<AgentEvent>) {
    let cancel = run.ctx.cancel.clone();
    let tool_defs = tools::definitions(run.images);
    let overhead = serde_json::to_string(&tool_defs).map_or(0, |s| s.len());
    let mut ratio = run.token_ratio.unwrap_or_else(compact::default_ratio);
    let mut cancelled = false;
    let n_ctx = run.n_ctx.max(2048) as f64;
    let mut overflow_retried = false;
    // The last reply was cut off at the end of the window and retried; a second
    // cut-off in a row ends the run.
    let mut cut_off_retried = false;
    // The "context is full" warning is shown once per run.
    let mut warned_full = false;
    // Untrimmed estimate when compaction last failed. It isn't tried again until the
    // conversation has grown by a tenth of the window, so a failing summary doesn't
    // cost a model call before every step.
    let mut compact_failed_at: Option<u64> = None;

    // No cap on steps: a run ends when the model replies without tool calls, on an
    // error, or when the user stops it.
    'outer: loop {
        // Background commands that ended since the last request. They are the
        // main agent's to hear about, also when a subagent started them.
        if run.role == Role::Main {
            for m in pending_notices(&run.ctx.owner) {
                run.messages.push(m.clone());
                let _ = events.send(AgentEvent::TaskNotice(m));
            }
        }
        let mut est = untrimmed_estimate(&run, overhead, ratio);
        if est as f64 > compact_at() * n_ctx {
            // Cheapest first: drop old tool outputs if that is enough.
            if try_clear(&mut run, overhead, ratio, n_ctx, true) {
                let _ = events.send(AgentEvent::Cleared(run.clear_before));
            } else if retry_compaction(compact_failed_at, est, n_ctx) {
                let ok = shrink(&mut run, &events, est, overhead, ratio, n_ctx, &mut warned_full, false, &cancel).await;
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                compact_failed_at = (!ok).then_some(est);
            }
            est = untrimmed_estimate(&run, overhead, ratio);
        }
        // Plan mode went on or off since the model was last told.
        let in_plan = *run.mode.lock().unwrap() == PermissionMode::Plan;
        if let Some(note) = plan_note(&run, in_plan) {
            run.messages.push(note.clone());
            let _ = events.send(AgentEvent::Note(note));
        }
        // Old tool outputs are only shortened as a last resort, when clearing and
        // summarizing left the request above the compaction threshold: shortening
        // loses what the model was working from (an old Read it is about to edit).
        let view = View {
            compaction: run.compactions.last(),
            clear_before: run.clear_before,
            trim: est as f64 > compact_at() * n_ctx,
            plan_chars: compact::plan_budget(run.n_ctx),
        };
        let all = compact::request_messages(&run.system_prompt, &run.messages, &view);
        let sent_chars = compact::request_chars(&all, overhead);
        let _ = events.send(AgentEvent::Context(compact::context_info(
            &all, overhead, ratio, &view,
        )));

        let ev = events.clone();
        let result = client::stream_chat(
            &run.endpoint,
            ChatRequest {
                messages: &all,
                tools: &tool_defs,
                sampling: &run.sampling,
                thinking: client::Thinking::of(run.effort.as_deref()),
                reasoning_budget: reasoning_budget(
                    n_ctx,
                    tokens_at(sent_chars, ratio),
                    run.effort.as_deref().or(run.default_effort.as_deref()),
                    run.sampling.thinking_budget,
                )
                .map(|b| match run.role {
                    // A request parameter, unlike the effort (the template writes
                    // that at the top of the prompt, which the subagent shares
                    // with the main agent).
                    Role::Sub(SubKind::Explore) => b.min(EXPLORE_THINKING_BUDGET),
                    _ => b,
                }),
            },
            &cancel,
            move |e| {
                let _ = ev.send(match e {
                    StreamEvent::Content(t) => AgentEvent::ContentDelta(t),
                    StreamEvent::Reasoning(t) => AgentEvent::ReasoningDelta(t),
                    StreamEvent::ToolCallStarted(_, name) => AgentEvent::ToolCallStreaming(name),
                });
            },
        )
        .await;

        let (msg, usage, finish) = match result {
            Ok(r) => r,
            Err(e)
                if !cancel.is_cancelled()
                    && !overflow_retried
                    && compact::is_context_error(&e.to_string()) =>
            {
                // The estimate was off: this request filled the window. Correct
                // the ratio, compact now and retry this step once.
                overflow_retried = true;
                ratio = ratio.max(n_ctx / sent_chars.max(1) as f64).min(0.65);
                let ok = shrink(&mut run, &events, n_ctx as u64, overhead, ratio, n_ctx, &mut warned_full, true, &cancel).await;
                if !ok {
                    compact_failed_at = Some(untrimmed_estimate(&run, overhead, ratio));
                }
                continue;
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                    // Keep the text the user watched stream in (without tool calls,
                    // which never ran), marked as cut off.
                    if let Some(client::Interrupted(m)) = e.downcast_ref::<client::Interrupted>()
                        && let Some(text) = m.content.as_ref().filter(|t| !t.trim().is_empty())
                    {
                        let mut m = m.clone();
                        m.tool_calls = None;
                        m.content = Some(format!("{}\n\n[Interrupted by the user]", text.trim_end()));
                        run.messages.push(m.clone());
                        let _ = events.send(AgentEvent::AssistantMessage(m));
                    }
                } else {
                    let _ = events.send(AgentEvent::Error(e.to_string()));
                }
                break;
            }
        };
        overflow_retried = false;
        if let Some(u) = usage {
            if let Some(r) = compact::calibrate(u.prompt_tokens, sent_chars) {
                ratio = r;
            }
            let _ = events.send(AgentEvent::Usage(u));
        }
        if finish.as_deref() == Some("length") {
            // The reply filled the window. Keep it for the transcript but never send
            // it again (its thinking alone can be most of the window), drop tool
            // calls cut off mid-arguments, tell the model and try once more.
            let mut msg = msg;
            let thinking_only = msg.content.as_deref().is_none_or(|c| c.trim().is_empty())
                && msg.tool_calls.as_ref().is_none_or(|c| c.is_empty());
            let tokens = usage.map_or_else(
                || tokens_at(compact::messages_chars(std::slice::from_ref(&msg)), ratio),
                |u| u.completion_tokens,
            );
            msg.kind = Some(client::CUT_OFF.into());
            msg.tool_calls = None;
            run.messages.push(msg.clone());
            let _ = events.send(AgentEvent::AssistantMessage(msg));
            if cut_off_retried {
                let _ = events.send(AgentEvent::Error(format!(
                    "The reply was cut off again at the end of the context window ({} tokens). Ask for a smaller step, or try a lower effort.",
                    thousands(tokens)
                )));
                break;
            }
            cut_off_retried = true;
            let note = cut_off_note(tokens, thinking_only);
            run.messages.push(note.clone());
            let _ = events.send(AgentEvent::Note(note));
            continue;
        }
        cut_off_retried = false;
        let calls = msg.tool_calls.clone().unwrap_or_default();
        run.messages.push(msg.clone());
        let _ = events.send(AgentEvent::AssistantMessage(msg));

        if calls.is_empty() {
            break;
        }

        for (i, call) in calls.iter().enumerate() {
            if cancel.is_cancelled() {
                for c in &calls[i..] {
                    let (m, out) = interrupted(&c.id);
                    run.messages.push(m.clone());
                    run.tool_results.insert(c.id.clone(), out.clone());
                    let _ = events.send(AgentEvent::ToolResult {
                        id: c.id.clone(),
                        output: out,
                        message: m,
                    });
                }
                cancelled = true;
                break 'outer;
            }
            let name = call.function.name.as_str();
            let args = tools::parse_args(&call.function.arguments).unwrap_or(Value::Null);
            let mode = *run.mode.lock().unwrap();
            let decision = decide_call(mode, name, &args, &run.always_allow, &run.ctx);

            // Tools a subagent may not use are refused; questions and plans wait
            // for the user without a permission prompt; a subagent's own calls ask
            // like any other.
            let answered = if let Some(why) = run.role.refusal(name) {
                Some(Some(ToolOutput::err(why)))
            } else {
                match name {
                    tools::ask::NAME => Some(ask_user(&events, &call.id, &args, &cancel).await),
                    tools::plan::NAME => {
                        Some(plan_approval(&run.mode, &events, &call.id, &args, &cancel).await)
                    }
                    tools::subagent::NAME => {
                        let _ = events.send(AgentEvent::ToolStart {
                            id: call.id.clone(),
                        });
                        let (out, allowed) =
                            subagent::run(&run, &args, ratio, &call.id, &events).await;
                        run.always_allow.extend(allowed);
                        Some(Some(out))
                    }
                    _ => None,
                }
            };
            let mut output = if let Some(answer) = answered {
                match answer {
                    Some(out) => out,
                    None => {
                        // Stopped while waiting for the user.
                        let (m, out) = interrupted(&call.id);
                        run.messages.push(m.clone());
                        run.tool_results.insert(call.id.clone(), out.clone());
                        let _ = events.send(AgentEvent::ToolResult {
                            id: call.id.clone(),
                            output: out,
                            message: m,
                        });
                        continue;
                    }
                }
            } else {
                match decision {
                    Decision::Deny(reason) => ToolOutput::err(reason),
                    Decision::Allow => {
                        let _ = events.send(AgentEvent::ToolStart {
                            id: call.id.clone(),
                        });
                        execute(&mut run, &call.id, &events, name, &call.function.arguments, &args).await
                    }
                    Decision::Ask => {
                        let (tx, rx) = oneshot::channel();
                        let slot: ReplySlot = Arc::new(Mutex::new(Some(tx)));
                        let _ = events.send(AgentEvent::PermissionRequest {
                            id: call.id.clone(),
                            name: name.to_string(),
                            args: args.clone(),
                            reply: slot,
                        });
                        let reply = tokio::select! {
                            r = rx => r.unwrap_or(PermissionReply::Deny(None)),
                            _ = cancel.cancelled() => PermissionReply::Deny(None),
                        };
                        if cancel.is_cancelled() {
                            let (m, out) = interrupted(&call.id);
                            run.messages.push(m.clone());
                            run.tool_results.insert(call.id.clone(), out.clone());
                            let _ = events.send(AgentEvent::ToolResult {
                                id: call.id.clone(),
                                output: out,
                                message: m,
                            });
                            continue;
                        }
                        match reply {
                            PermissionReply::Deny(note) => {
                                let mut t = format!("The user denied permission to run {name}.");
                                if let Some(n) = note.filter(|n| !n.trim().is_empty()) {
                                    t.push_str(&format!(" User feedback: {n}"));
                                } else if run.role == Role::Main {
                                    t.push_str(
                                        " Ask the user how to proceed or try a different approach.",
                                    );
                                } else {
                                    // A subagent can't ask the user anything.
                                    t.push_str(
                                        " Try a different approach, or say in your report what you couldn't do.",
                                    );
                                }
                                ToolOutput::err(t)
                            }
                            r => {
                                if r == PermissionReply::AlwaysAllow {
                                    run.always_allow.extend(rule_keys(name, &args));
                                }
                                let _ = events.send(AgentEvent::ToolStart {
                                    id: call.id.clone(),
                                });
                                execute(&mut run, &call.id, &events, name, &call.function.arguments, &args).await
                            }
                        }
                    }
                }
            };
            if name == "TodoWrite" && !output.is_error {
                let _ = events.send(AgentEvent::Todos(run.ctx.todos.lock().unwrap().clone()));
            }
            if !output.images.is_empty() && !run.vision {
                output = ToolOutput::err(
                    "This model can't view images: no vision projector (mmproj) is loaded, or image input is turned off in Settings > Model.",
                );
            }
            let mut m = ChatMessage::tool(&call.id, &output.content);
            m.images = std::mem::take(&mut output.images);
            run.messages.push(m.clone());
            run.tool_results.insert(call.id.clone(), output.clone());
            let _ = events.send(AgentEvent::ToolResult {
                id: call.id.clone(),
                output,
                message: m,
            });
        }
    }

    let _ = events.send(AgentEvent::Finished(RunResult {
        messages: run.messages,
        tool_results: run.tool_results,
        always_allow: run.always_allow,
        compactions: run.compactions,
        clear_before: run.clear_before,
        token_ratio: Some(ratio),
        cancelled: cancelled || cancel.is_cancelled(),
    }));
}

/// Show the model's questions in the app and wait for the user's answers.
/// `None` when the run was stopped meanwhile.
async fn ask_user(
    events: &UnboundedSender<AgentEvent>,
    id: &str,
    args: &Value,
    cancel: &tokio_util::sync::CancellationToken,
) -> Option<ToolOutput> {
    let questions = match tools::ask::parse(args) {
        Ok(q) => q,
        Err(e) => return Some(ToolOutput::err(e)),
    };
    let (tx, rx) = oneshot::channel();
    let _ = events.send(AgentEvent::Question {
        id: id.to_string(),
        questions: questions.clone(),
        reply: Arc::new(Mutex::new(Some(tx))),
    });
    let reply = tokio::select! {
        r = rx => r.ok(),
        _ = cancel.cancelled() => None,
    };
    if cancel.is_cancelled() {
        return None;
    }
    Some(match reply {
        Some(tools::ask::QuestionReply::Answered(a)) => tools::ask::answered(&questions, &a),
        _ => tools::ask::dismissed(),
    })
}

/// Show the model's plan in the app and wait for the user to approve it or ask
/// for changes. Approving switches the permission mode, which ends plan mode.
/// `None` when the run was stopped meanwhile.
async fn plan_approval(
    mode: &Arc<Mutex<PermissionMode>>,
    events: &UnboundedSender<AgentEvent>,
    id: &str,
    args: &Value,
    cancel: &tokio_util::sync::CancellationToken,
) -> Option<ToolOutput> {
    use tools::plan::{self, PlanReply};
    let text = match plan::parse(args) {
        Ok(p) => p,
        Err(e) => return Some(ToolOutput::err(e)),
    };
    if *mode.lock().unwrap() != PermissionMode::Plan {
        return Some(plan::not_in_plan_mode());
    }
    let (tx, rx) = oneshot::channel();
    let _ = events.send(AgentEvent::PlanApproval {
        id: id.to_string(),
        plan: text,
        reply: Arc::new(Mutex::new(Some(tx))),
    });
    let reply = tokio::select! {
        r = rx => r.ok(),
        _ = cancel.cancelled() => None,
    };
    if cancel.is_cancelled() {
        return None;
    }
    Some(match reply {
        Some(PlanReply::Approve(m)) => {
            // Approving in plan mode would leave nothing to carry the plan out with.
            let m = if m == PermissionMode::Plan { PermissionMode::AcceptEdits } else { m };
            *mode.lock().unwrap() = m;
            plan::approved(m)
        }
        Some(PlanReply::KeepPlanning(feedback)) => plan::kept_planning(feedback),
        None => plan::kept_planning(None),
    })
}

/// Where the model last learned whether plan mode is on: the index of that
/// message and `true` for on. A plan-mode note says it either way; an approved
/// plan ends plan mode.
fn last_plan_state(messages: &[ChatMessage], results: &HashMap<String, ToolOutput>) -> Option<(usize, bool)> {
    messages.iter().enumerate().rev().find_map(|(i, m)| match m.kind.as_deref() {
        Some(client::PLAN_ON) => Some((i, true)),
        Some(client::PLAN_OFF) => Some((i, false)),
        _ => {
            let r = results.get(m.tool_call_id.as_deref()?)?;
            matches!(&r.display, Some(tools::Display::Plan { mode: Some(_), .. })).then_some((i, false))
        }
    })
}

/// The note to send before the next request, if the model doesn't know whether
/// plan mode is on (`in_plan`). Plan mode is told again when the note that said
/// so went into a compaction's summary.
fn plan_note(run: &AgentRun, in_plan: bool) -> Option<ChatMessage> {
    let last = last_plan_state(&run.messages, &run.tool_results);
    let seen_from = run.compactions.last().map_or(0, |c| c.at);
    use tools::plan;
    match last {
        Some((i, true)) if in_plan && i >= seen_from => None,
        _ if in_plan => Some(ChatMessage::note_of(client::PLAN_ON, plan::ON_SUMMARY, &plan::on_text())),
        Some((_, true)) => Some(ChatMessage::note_of(client::PLAN_OFF, plan::OFF_SUMMARY, plan::OFF_TEXT)),
        _ => None,
    }
}

/// Run a tool. History reads the conversation, which the agent loop owns;
/// GenerateImage pauses the run's llama-server and reports its progress.
async fn execute(
    run: &mut AgentRun,
    id: &str,
    events: &UnboundedSender<AgentEvent>,
    name: &str,
    raw_args: &str,
    args: &Value,
) -> ToolOutput {
    let out = if name == "History" {
        history::run(&run.messages, args)
    } else if name == tools::image::NAME {
        let report = |r: tools::image::Report| {
            let _ = events.send(match r {
                tools::image::Report::Progress(text) => AgentEvent::ToolProgress { id: id.to_string(), text },
                tools::image::Report::Server(change) => AgentEvent::Server(change),
            });
        };
        let (out, moved) = tools::image::run(args, &run.ctx, run.server.as_ref(), run.vision, &report).await;
        // The server came back on another port (its own was taken meanwhile).
        if let Some(info) = moved.filter(|_| matches!(run.endpoint.api, client::Api::Llama | client::Api::Strata)) {
            run.endpoint.base_url = info.base_url;
            if let Some(n) = info.n_ctx {
                run.n_ctx = n;
            }
        }
        out
    } else {
        tools::execute_uncut(name, raw_args, &run.ctx).await
    };
    fit_output(out, &run.endpoint, run.n_ctx).await
}

/// Cut a tool result to [`tools::MAX_OUTPUT_CHARS`] and to
/// [`compact::output_budget`] tokens. Characters alone don't say how much of the
/// window a result takes: 30,000 of English output are about 9k tokens, of a hex
/// dump or of Japanese 20–30k, half of a 60k window in one result (two
/// compactions in a row followed each such result). llama-server counts the
/// tokens; [`compact::rough_tokens`] guesses when it can't.
async fn fit_output(mut out: ToolOutput, endpoint: &client::Endpoint, n_ctx: u64) -> ToolOutput {
    let budget = compact::output_budget(n_ctx);
    let cut = tools::truncate(&out.content, tools::MAX_OUTPUT_CHARS);
    // No text is more tokens than bytes.
    let keep = if cut.len() <= budget {
        tools::MAX_OUTPUT_CHARS
    } else {
        let tokens = match client::count_tokens(endpoint, &cut).await {
            Ok(n) => n,
            Err(_) => compact::rough_tokens(&cut),
        };
        compact::chars_in_budget(cut.chars().count(), tokens, budget).min(tools::MAX_OUTPUT_CHARS)
    };
    out.content = if keep < tools::MAX_OUTPUT_CHARS {
        tools::truncate(&out.content, keep)
    } else {
        cut
    };
    out
}

/// Should a proactive compaction run, given the estimate when it last failed?
fn retry_compaction(failed_at: Option<u64>, est: u64, n_ctx: f64) -> bool {
    failed_at.is_none_or(|f| est as f64 >= f as f64 + 0.1 * n_ctx)
}

/// Summarize older turns during a run, reporting progress through `events`. If
/// nothing older can be summarized, old tool outputs are cleared as a last resort.
/// Returns whether the context was made smaller.
#[allow(clippy::too_many_arguments)]
async fn shrink(
    run: &mut AgentRun,
    events: &UnboundedSender<AgentEvent>,
    tokens_before: u64,
    overhead: usize,
    ratio: f64,
    n_ctx: f64,
    warned: &mut bool,
    force: bool,
    cancel: &tokio_util::sync::CancellationToken,
) -> bool {
    let _ = events.send(AgentEvent::Compacting);
    let todos = run.ctx.todos.lock().unwrap().clone();
    let res = compact_messages(
        CompactJob {
            endpoint: &run.endpoint,
            system_prompt: &run.system_prompt,
            messages: &run.messages,
            tool_results: &run.tool_results,
            previous: run.compactions.last(),
            clear_before: run.clear_before,
            n_ctx: run.n_ctx,
            ratio,
            tokens_before,
            manual: false,
            force,
            focus: None,
            summary_effort: run.summary_effort.as_deref(),
            todos: &todos,
            owner: &run.ctx.owner,
            project: &run.ctx.project,
            images: run.images,
        },
        cancel,
    )
    .await;
    match res {
        Ok(Some(c)) => {
            run.compactions.push(c.clone());
            let _ = events.send(AgentEvent::Compacted(c));
            true
        }
        Ok(None) => {
            if try_clear(run, overhead, ratio, n_ctx, false) {
                let _ = events.send(AgentEvent::Cleared(run.clear_before));
                return true;
            }
            if tokens_before as f64 > 0.95 * n_ctx && !*warned {
                // Only worth a word when the next request may really not fit.
                *warned = true;
                let _ = events.send(AgentEvent::Error(
                    "The context is nearly full and there is nothing older to summarize. Consider starting a new session.".into(),
                ));
            }
            false
        }
        Err(e) => {
            if !cancel.is_cancelled() {
                let _ = events.send(AgentEvent::Error(format!(
                    "Could not compact the conversation: {e}"
                )));
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    enum Reply {
        Text(&'static str, u64),
        /// A tool call: name and JSON arguments.
        Call(&'static str, &'static str),
        /// A tool call with its own id: id, name and JSON arguments.
        CallAs(&'static str, &'static str, &'static str),
        Error(&'static str),
        /// Thinking (and maybe the start of a tool call: name, partial arguments)
        /// that ends at the token limit.
        CutOff(&'static str, Option<(&'static str, &'static str)>),
    }

    /// A fake llama-server: records request bodies, answers via `script(request, index)`.
    async fn mock_server(script: fn(&Value, usize) -> Reply) -> (String, Arc<Mutex<Vec<Value>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let seen2 = seen.clone();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = l.accept().await.unwrap();
                let seen = seen2.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 65536];
                    let body_start;
                    loop {
                        let n = s.read(&mut tmp).await.unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            body_start = i + 4;
                            break;
                        }
                    }
                    let head = String::from_utf8_lossy(&buf[..body_start]).to_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap())
                        })
                        .unwrap_or(0);
                    while buf.len() < body_start + len {
                        let n = s.read(&mut tmp).await.unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let req: Value =
                        serde_json::from_slice(&buf[body_start..body_start + len]).unwrap();
                    if head.starts_with("post /tokenize ") {
                        // A dense tokenizer: a token per byte.
                        let n = req["content"].as_str().map_or(0, str::len);
                        let body = json!({ "tokens": vec![0; n] }).to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = s.write_all(resp.as_bytes()).await;
                        let _ = s.shutdown().await;
                        return;
                    }
                    let idx = {
                        let mut v = seen.lock().unwrap();
                        v.push(req.clone());
                        v.len() - 1
                    };
                    let resp = match script(&req, idx) {
                        Reply::Error(msg) => {
                            let body = json!({"error": {"code": 400, "message": msg}}).to_string();
                            format!(
                                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            )
                        }
                        Reply::Call(..) | Reply::CallAs(..) => {
                            let (id, name, args) = match script(&req, idx) {
                                Reply::CallAs(id, name, args) => (id, name, args),
                                Reply::Call(name, args) => ("call-h", name, args),
                                _ => unreachable!(),
                            };
                            let c1 = json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":id,"type":"function","function":{"name":name,"arguments":args}}]}}]});
                            let c2 = json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]});
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n"
                            )
                        }
                        Reply::CutOff(thinking, call) => {
                            let mut chunks = vec![json!({"choices":[{"delta":{"reasoning_content": thinking}}]})];
                            if let Some((name, args)) = call {
                                chunks.push(json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-cut","type":"function","function":{"name":name,"arguments":args}}]}}]}));
                            }
                            chunks.push(json!({"choices":[{"delta":{},"finish_reason":"length"}]}));
                            chunks.push(json!({"choices":[],"usage":{"prompt_tokens": 100, "completion_tokens": 51234}}));
                            let data: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{data}data: [DONE]\n\n"
                            )
                        }
                        Reply::Text(text, prompt_tokens) => {
                            let c1 = json!({"choices":[{"delta":{"content": text}}]});
                            let c2 = json!({"choices":[{"delta":{},"finish_reason":"stop"}]});
                            let c3 = json!({"choices":[],"usage":{"prompt_tokens": prompt_tokens, "completion_tokens": 10}});
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {c1}\n\ndata: {c2}\n\ndata: {c3}\n\ndata: [DONE]\n\n"
                            )
                        }
                    };
                    let _ = s.write_all(resp.as_bytes()).await;
                    let _ = s.shutdown().await;
                });
            }
        });
        (format!("http://{addr}"), seen)
    }

    fn is_summary_request(req: &Value) -> bool {
        req.get("tools").is_none()
    }

    fn agent(
        base_url: String,
        messages: Vec<ChatMessage>,
        n_ctx: u64,
    ) -> (AgentRun, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let run = AgentRun {
            endpoint: client::Endpoint::llama(base_url),
            system_prompt: "SYSTEM".into(),
            messages,
            tool_results: HashMap::new(),
            always_allow: HashSet::new(),
            mode: Arc::new(Mutex::new(PermissionMode::Bypass)),
            sampling: Default::default(),
            effort: None,
            default_effort: None,
            summary_effort: None,
            ctx: ToolContext::new(dir.path().to_path_buf()),
            n_ctx,
            compactions: Vec::new(),
            clear_before: 0,
            token_ratio: None,
            vision: false,
            role: Role::Main,
            server: None,
            images: false,
        };
        (run, dir)
    }

    /// Script for the subagent tests: the main agent starts an Explore subagent,
    /// which tries a refused Write and a question, reads a file and reports.
    fn subagent_script(_: &Value, idx: usize) -> Reply {
        match idx {
            0 => Reply::CallAs(
                "agent-1",
                "Agent",
                r#"{"description":"Find the greeting","prompt":"Where is hello written?","subagent_type":"explore"}"#,
            ),
            1 => Reply::CallAs("sub-1", "Write", r#"{"file_path":"x.txt","content":"no"}"#),
            2 => Reply::CallAs("sub-2", "AskUserQuestion", r#"{"questions":[]}"#),
            3 => Reply::CallAs("sub-3", "Read", r#"{"file_path":"notes.txt"}"#),
            4 => Reply::Text("hello is in notes.txt:1", 500),
            _ => Reply::Text("Found it.", 600),
        }
    }

    #[tokio::test]
    async fn subagent_works_in_a_fresh_context_and_reports() {
        let (url, seen) = mock_server(subagent_script).await;
        let (mut run, dir) = agent(url, vec![ChatMessage::user("find hello")], 32768);
        std::fs::write(dir.path().join("notes.txt"), "hello\n").unwrap();
        run.effort = Some("xhigh".into());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut sub_updates = 0;
        let mut top_results = Vec::new();
        let r = loop {
            match rx.recv().await.expect("Finished") {
                AgentEvent::Subagent { call, .. } => {
                    assert_eq!(call, "agent-1");
                    sub_updates += 1;
                }
                AgentEvent::ToolResult { id, .. } => top_results.push(id),
                AgentEvent::Finished(r) => break r,
                _ => {}
            }
        };
        assert_eq!(top_results, ["agent-1"], "the subagent's own calls stay inside");
        assert!(sub_updates >= 7, "{sub_updates}");
        assert!(!dir.path().join("x.txt").exists(), "Explore can't write");

        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 6);
        // Same system prompt, tools and effort as the main agent (llama-server
        // reuses the cached start); the brief is its only message.
        assert_eq!(reqs[1]["messages"][0], reqs[0]["messages"][0]);
        assert_eq!(reqs[1]["tools"], reqs[0]["tools"]);
        assert_eq!(reqs[1]["chat_template_kwargs"], reqs[0]["chat_template_kwargs"]);
        let sub = reqs[1]["messages"].as_array().unwrap();
        assert_eq!(sub.len(), 2);
        let brief = sub[1]["content"].as_str().unwrap();
        assert!(brief.starts_with("<subagent>") && brief.ends_with("Where is hello written?"), "{brief}");
        // Explore thinks briefly per step; the main agent at its own budget.
        assert_eq!(reqs[1]["reasoning_budget_tokens"], 4096);
        assert!(reqs[0]["reasoning_budget_tokens"].as_u64().unwrap() > 4096);
        // The main agent gets the report and none of the subagent's conversation.
        let last = reqs[5]["messages"].to_string();
        assert!(last.contains("hello is in notes.txt:1") && !last.contains("<subagent>"), "{last}");

        let out = &r.tool_results["agent-1"];
        assert!(!out.is_error);
        assert_eq!(out.content, "hello is in notes.txt:1");
        let Some(tools::Display::Subagent(sub)) = &out.display else {
            panic!("no subagent display: {out:?}");
        };
        let tools::SubagentRun { agent, messages, tool_results, description, tokens, .. } = &**sub;
        assert_eq!((*agent, description.as_str(), *tokens), (SubKind::Explore, "Find the greeting", 510));
        assert_eq!(messages.len(), 8);
        assert!(tool_results["sub-1"].is_error && tool_results["sub-1"].content.contains("read-only"));
        assert!(tool_results["sub-2"].content.contains("can't ask the user"));
        assert!(!tool_results["sub-3"].is_error && tool_results["sub-3"].content.contains("hello"));
        assert_eq!(r.messages.last().unwrap().content.as_deref(), Some("Found it."));
    }

    #[tokio::test]
    async fn subagent_permissions_carry_up_and_stop_ends_both() {
        fn script(_: &Value, idx: usize) -> Reply {
            match idx {
                0 => Reply::CallAs("agent-1", "Agent", r#"{"description":"Check","prompt":"Run echo","subagent_type":"general"}"#),
                1 => Reply::CallAs("sub-1", "Bash", r#"{"command":"echo hi"}"#),
                2 => Reply::CallAs("sub-2", "Bash", r#"{"command":"sleep 30"}"#),
                _ => Reply::Text("never", 10),
            }
        }
        let (url, seen) = mock_server(script).await;
        let (run, _dir) = agent(url, vec![ChatMessage::user("go")], 32768);
        *run.mode.lock().unwrap() = PermissionMode::Ask;
        let cancel = run.ctx.cancel.clone();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut asked = Vec::new();
        let r = loop {
            match rx.recv().await.expect("Finished") {
                AgentEvent::PermissionRequest { id, reply, .. } => {
                    asked.push(id.clone());
                    let answer = if id == "sub-1" { PermissionReply::AlwaysAllow } else { PermissionReply::Allow };
                    let _ = reply.lock().unwrap().take().unwrap().send(answer);
                }
                AgentEvent::Subagent { update: SubUpdate::ToolStart(id), .. } if id == "sub-2" => cancel.cancel(),
                AgentEvent::Finished(r) => break r,
                _ => {}
            }
        };
        // The subagent's calls ask the user like the main agent's do.
        assert_eq!(asked, ["sub-1", "sub-2"]);
        assert!(r.cancelled);
        assert!(r.always_allow.contains("Bash(echo)"), "{:?}", r.always_allow);
        let out = &r.tool_results["agent-1"];
        assert!(out.is_error && out.content.contains("interrupted by the user"), "{}", out.content);
        assert!(out.content.contains("Bash echo hi"), "{}", out.content);
        assert_eq!(seen.lock().unwrap().len(), 3, "nothing sent after the stop");
    }

    #[tokio::test]
    async fn a_denied_subagent_is_not_told_to_ask_the_user() {
        fn script(_: &Value, idx: usize) -> Reply {
            match idx {
                0 => Reply::CallAs("agent-1", "Agent", r#"{"description":"List","prompt":"List files","subagent_type":"explore"}"#),
                1 => Reply::CallAs("sub-1", "Bash", r#"{"command":"ls"}"#),
                2 => Reply::Text("Couldn't list the files: ls was denied.", 10),
                _ => Reply::Text("ok", 10),
            }
        }
        let (url, _seen) = mock_server(script).await;
        let (run, _dir) = agent(url, vec![ChatMessage::user("go")], 32768);
        *run.mode.lock().unwrap() = PermissionMode::Ask;
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let r = loop {
            match rx.recv().await.expect("Finished") {
                AgentEvent::PermissionRequest { reply, .. } => {
                    let _ = reply.lock().unwrap().take().unwrap().send(PermissionReply::Deny(None));
                }
                AgentEvent::Finished(r) => break r,
                _ => {}
            }
        };
        let Some(tools::Display::Subagent(sub)) = &r.tool_results["agent-1"].display else {
            panic!("no subagent display");
        };
        let denied = &sub.tool_results["sub-1"].content;
        assert!(denied.contains("say in your report") && !denied.contains("Ask the user"), "{denied}");
    }

    async fn run_collect(run: AgentRun) -> (RunResult, Vec<String>) {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut notes = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::Error(e) => notes.push(format!("error: {e}")),
                AgentEvent::Compacting => notes.push("compacting".into()),
                AgentEvent::Compacted(_) => notes.push("compacted".into()),
                AgentEvent::Cleared(_) => notes.push("cleared".into()),
                AgentEvent::Finished(r) => return (r, notes),
                _ => {}
            }
        }
        panic!("agent ended without Finished");
    }

    fn sent_text(req: &Value) -> String {
        req["messages"].to_string()
    }

    fn long_history() -> Vec<ChatMessage> {
        vec![
            ChatMessage::user("task one: refactor the parser"),
            ChatMessage {
                role: "assistant".into(),
                content: Some(format!("OLD-DETAIL {}", "p".repeat(20_000))),
                ..Default::default()
            },
            ChatMessage::user("task two: now add tests"),
        ]
    }

    #[tokio::test]
    async fn compacts_before_request_when_context_is_nearly_full() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text(
                    "## Goal\nRefactor the parser (task one) and then add tests. SUMMARY-MARKER\n## Key facts\nNone.\n## Current state\nParser done.\n## Next steps\nAdd tests.",
                    900,
                )
            } else {
                Reply::Text("Tests added.", 500)
            }
        })
        .await;
        // ~20k chars of history ≈ 6k tokens > 80% of a 4k window.
        let mut history = long_history();
        history[1].reasoning_content = Some("PARSER-PLAN: move the lexer out first".into());
        let (run, _d) = agent(url, history, 4000);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["compacting", "compacted"]);
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2);
        assert!(is_summary_request(&reqs[0]));
        assert!(
            sent_text(&reqs[0]).contains("task one"),
            "summarizer sees the old turns"
        );
        assert!(
            sent_text(&reqs[0]).contains("ASSISTANT (thinking): PARSER-PLAN: move the lexer out first"),
            "and the thinking in them"
        );
        let next = sent_text(&reqs[1]);
        assert!(
            next.contains("SUMMARY-MARKER"),
            "summary is in the system prompt"
        );
        assert!(
            !next.contains(&"p".repeat(1000)),
            "old turns are no longer sent in full"
        );
        assert!(
            next.contains("Your reply: OLD-DETAIL"),
            "the ledger keeps the start of the old reply"
        );
        assert!(
            next.contains("<recorded-state>") && next.contains("> task one: refactor the parser"),
            "the app's ledger quotes earlier user messages"
        );
        assert!(next.contains("History tool"));
        assert!(next.contains("task two"), "latest turn kept verbatim");
        assert_eq!(res.compactions.len(), 1);
        assert_eq!(res.compactions[0].at, 2);
        assert_eq!(res.messages.len(), 4, "full history is kept for display");
    }

    #[tokio::test]
    async fn failed_compaction_is_not_retried_every_step() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text("bad", 900) // rejected: too short, no sections
            } else if req["messages"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|m| m["role"] == "tool")
                .count()
                < 3
            {
                Reply::Call("LS", "{}")
            } else {
                Reply::Text("Done.", 500)
            }
        })
        .await;
        let (run, _d) = agent(url, long_history(), 4000);
        let (res, notes) = run_collect(run).await;
        let reqs = seen.lock().unwrap().clone();
        let summaries = reqs.iter().filter(|r| is_summary_request(r)).count();
        assert_eq!(summaries, 2, "one summarize call (two attempts), not one per step");
        assert_eq!(reqs.len() - summaries, 4, "three tool steps and the final reply");
        assert_eq!(notes.iter().filter(|n| *n == "compacting").count(), 1, "{notes:?}");
        assert_eq!(res.messages.last().unwrap().content.as_deref(), Some("Done."));
        let summary_req = reqs.iter().find(|r| is_summary_request(r)).unwrap();
        assert!(summary_req["max_tokens"].as_u64().is_some_and(|t| t <= 8_192));
    }

    #[test]
    fn system_prompt_without_a_project_folder() {
        let (project, scratch) = (Path::new("/p"), Path::new("/s/scratch/id"));
        let with = system_prompt(project, "m", Some(scratch), false);
        assert!(with.contains("- Scratchpad directory: /s/scratch/id"));
        assert!(!with.contains("# No project folder"));
        let without = system_prompt(scratch, "m", Some(scratch), false);
        assert!(without.contains("- Working directory: /s/scratch/id"));
        assert!(without.contains("# No project folder"));
        assert!(!without.contains("# Temporary files"), "no project to keep files out of");
    }

    #[test]
    fn summaries_think_at_medium_effort_where_possible() {
        let l = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(summary_effort(&l(&["xhigh", "medium", "low"])).as_deref(), Some("medium"));
        assert_eq!(summary_effort(&l(&["none", "low", "high"])).as_deref(), Some("low"));
        assert_eq!(summary_effort(&l(&["on", "off"])).as_deref(), Some("off"));
        assert_eq!(summary_effort(&[]), None);
    }

    #[test]
    fn compaction_retries_after_growth() {
        assert!(retry_compaction(None, 100, 1000.0));
        assert!(!retry_compaction(Some(900), 950, 1000.0));
        assert!(retry_compaction(Some(900), 1000, 1000.0));
    }

    #[tokio::test]
    async fn finished_background_task_is_reported_to_the_model() {
        let (url, seen) = mock_server(|_, _| Reply::Text("The build finished fine.", 50)).await;
        let (mut run, _d) = agent(url, vec![ChatMessage::user("build it")], 32_000);
        run.ctx.owner = "agent-notice-test".into();
        let t = tools::tasks::registry().start("agent-notice-test", "Build", "make", true);
        t.append(b"BUILD-OK-77\n");
        t.finish(tools::tasks::TaskStatus::Done, Some(0));
        let (res, _) = run_collect(run).await;
        let reqs = seen.lock().unwrap().clone();
        let sent = sent_text(&reqs[0]);
        assert!(sent.contains("<task-notification>") && sent.contains("BUILD-OK-77"), "{sent}");
        assert!(!sent.contains("\"kind\""), "app-only fields stay local");
        assert_eq!(res.messages[1].notice_task(), Some(t.id.as_str()));
        assert_eq!(res.messages.len(), 3);
        // Reported once: a second run doesn't repeat it.
        assert!(pending_notices("agent-notice-test").is_empty());
    }

    #[tokio::test]
    async fn retries_after_context_overflow_error() {
        let (url, seen) = mock_server(|req, idx| {
            if is_summary_request(req) {
                Reply::Text(
                    "## Goal\nEarlier work summarized here. SUMMARY-MARKER\n## Current state\nx\n## Next steps\ny",
                    300,
                )
            } else if idx == 0 {
                Reply::Error("the request exceeds the available context size, try increasing it")
            } else {
                Reply::Text("Done after compaction.", 300)
            }
        })
        .await;
        // Large window: no proactive compaction, the server error triggers it.
        let (run, _d) = agent(url, long_history(), 200_000);
        let (res, notes) = run_collect(run).await;
        assert_eq!(
            notes,
            vec!["compacting", "compacted"],
            "no error surfaced to the user"
        );
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 3);
        assert!(
            !is_summary_request(&reqs[0])
                && is_summary_request(&reqs[1])
                && !is_summary_request(&reqs[2])
        );
        assert!(sent_text(&reqs[2]).contains("SUMMARY-MARKER"));
        assert_eq!(
            res.messages.last().unwrap().content.as_deref(),
            Some("Done after compaction.")
        );
    }

    fn read_history(n: usize) -> Vec<ChatMessage> {
        let mut history = vec![ChatMessage::user("investigate")];
        for i in 0..n {
            history.push(ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![crate::llama::client::ToolCall {
                    id: format!("c{i}"),
                    kind: "function".into(),
                    function: crate::llama::client::FunctionCall {
                        name: "Read".into(),
                        arguments: format!(r#"{{"file_path":"f{i}.rs"}}"#),
                    },
                }]),
                ..Default::default()
            });
            history.push(ChatMessage::tool(
                format!("c{i}"),
                format!("OUT{i} {}", "q".repeat(3000)),
            ));
        }
        history
    }

    fn tool_contents(req: &Value) -> Vec<String> {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap().to_string())
            .collect()
    }

    #[tokio::test]
    async fn does_not_trim_below_the_compaction_threshold() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = read_history(8);
        // About 70% full: old file contents stay, the model may be about to edit them.
        let n_ctx = (estimate_of(&history) as f64 / 0.7) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (_res, notes) = run_collect(run).await;
        assert!(notes.is_empty(), "nothing to do yet: {notes:?}");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1);
        let tools = tool_contents(&reqs[0]);
        assert_eq!(tools.len(), 8);
        assert!(tools.iter().all(|t| t.len() > 3000 && !t.contains("History(")));
    }

    #[tokio::test]
    async fn trims_as_a_last_resort_when_summarizing_fails() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text("bad", 900) // rejected: no sections
            } else {
                Reply::Text("ok", 100)
            }
        })
        .await;
        // A long first message keeps clearing alone from being enough.
        let mut history = read_history(8);
        history[0] = ChatMessage::user(format!("investigate {}", "spec ".repeat(6000)));
        let n_ctx = (estimate_of(&history) as f64 / 0.9) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (_res, notes) = run_collect(run).await;
        assert!(
            notes.contains(&"compacting".to_string())
                && notes.iter().any(|n| n.starts_with("error: Could not compact")),
            "{notes:?}"
        );
        let reqs = seen.lock().unwrap().clone();
        let main: Vec<&Value> = reqs.iter().filter(|r| !is_summary_request(r)).collect();
        assert_eq!(main.len(), 1);
        let tools = tool_contents(main[0]);
        assert!(tools[0].contains("cleared from context") && tools[0].contains("History(message=2)"));
        assert!(tools[7].len() > 3000, "newest outputs kept whole");
    }

    /// Estimated tokens of the first request for `history`, as the agent sees it.
    fn estimate_of(history: &[ChatMessage]) -> u64 {
        tokens_at(
            compact::request_chars(
                &compact::request_messages("SYSTEM", history, &View::default()),
                tool_overhead(false),
            ),
            compact::default_ratio(),
        )
    }

    fn bash_history(n: usize) -> Vec<ChatMessage> {
        let mut history = vec![ChatMessage::user("build everything")];
        for i in 0..n {
            history.push(ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![crate::llama::client::ToolCall {
                    id: format!("c{i}"),
                    kind: "function".into(),
                    function: crate::llama::client::FunctionCall {
                        name: "Bash".into(),
                        arguments: format!(r#"{{"command":"make step{i}"}}"#),
                    },
                }]),
                ..Default::default()
            });
            history.push(ChatMessage::tool(
                format!("c{i}"),
                format!("STEP{i}-OUTPUT {}", "q".repeat(3000)),
            ));
        }
        history
    }

    #[tokio::test]
    async fn clears_old_tool_output_instead_of_summarizing_when_enough() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = bash_history(10);
        // 85% full; keeping only the 3 newest outputs brings it well under 60%.
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["cleared"], "no model summary needed");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1);
        assert!(!is_summary_request(&reqs[0]));
        let msgs = reqs[0]["messages"].as_array().unwrap();
        let tools: Vec<&str> = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap())
            .collect();
        assert!(tools[0].contains("make step0") && tools[0].contains("History(message=2)"));
        assert!(tools[0].len() < 300);
        assert!(tools[9].len() > 3000, "newest outputs kept");
        assert_eq!(res.clear_before, 16, "sticky state returned to the app");
        assert!(res.compactions.is_empty());
    }

    #[tokio::test]
    async fn history_tool_reads_the_full_conversation() {
        let (url, seen) = mock_server(|_, idx| {
            if idx == 0 {
                Reply::Call("History", r#"{"query":"pelican"}"#)
            } else {
                Reply::Text("The code word was PELICAN-9.", 100)
            }
        })
        .await;
        let history = vec![
            ChatMessage::user("Remember the code word PELICAN-9."),
            ChatMessage {
                role: "assistant".into(),
                content: Some("Noted.".into()),
                ..Default::default()
            },
            ChatMessage::user("What was the code word? Look it up."),
        ];
        let (run, _d) = agent(url, history, 32_000);
        let (res, _) = run_collect(run).await;
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2);
        let msgs = reqs[1]["messages"].as_array().unwrap();
        let result = msgs.iter().find(|m| m["role"] == "tool").unwrap()["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            result.contains("message 0 (user): Remember the code word PELICAN-9."),
            "{result}"
        );
        assert!(!res.tool_results["call-h"].is_error);
    }

    const ASK: &str = r#"{"questions":[{"question":"Which database?","header":"Database","options":[{"label":"PostgreSQL"},{"label":"SQLite"}]}]}"#;

    /// Run the agent, answering its questions with `answer` (and failing on any
    /// permission prompt); with `None`, the run is stopped when they arrive.
    async fn run_answering(
        run: AgentRun,
        answer: Option<tools::ask::QuestionReply>,
    ) -> (RunResult, Vec<Vec<tools::ask::Question>>) {
        let cancel = run.ctx.cancel.clone();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut asked = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::Question { questions, reply, .. } => {
                    asked.push(questions);
                    match &answer {
                        Some(a) => {
                            let _ = reply.lock().unwrap().take().unwrap().send(a.clone());
                        }
                        None => cancel.cancel(),
                    }
                }
                AgentEvent::PermissionRequest { name, .. } => panic!("asked permission for {name}"),
                AgentEvent::Finished(r) => return (r, asked),
                _ => {}
            }
        }
        panic!("agent ended without Finished");
    }

    #[tokio::test]
    async fn questions_wait_for_the_users_answers() {
        let (url, seen) = mock_server(|_, idx| match idx {
            0 => Reply::Call(tools::ask::NAME, ASK),
            _ => Reply::Text("Using SQLite.", 100),
        })
        .await;
        let (mut run, _d) = agent(url, vec![ChatMessage::user("set up storage")], 32_000);
        // Asking is allowed in every mode, plan mode too, without a prompt.
        run.mode = Arc::new(Mutex::new(PermissionMode::Plan));
        let (res, asked) = run_answering(
            run,
            Some(tools::ask::QuestionReply::Answered(vec!["SQLite".into()])),
        )
        .await;
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0][0].header, "Database");
        let out = &res.tool_results["call-h"];
        assert!(!out.is_error);
        assert!(matches!(&out.display, Some(tools::Display::Answers { answers }) if answers[0].answer == "SQLite"));
        let reqs = seen.lock().unwrap().clone();
        assert!(sent_text(&reqs[1]).contains(r#"\"Which database?\"=\"SQLite\""#), "{}", sent_text(&reqs[1]));
        assert!(!res.cancelled);
    }

    #[tokio::test]
    async fn bad_questions_are_sent_back_and_stop_interrupts_waiting() {
        let (url, _) = mock_server(|_, idx| match idx {
            0 => Reply::Call(tools::ask::NAME, r#"{"questions":[{"question":"Sure?","options":["Yes"]}]}"#),
            _ => Reply::Text("ok", 10),
        })
        .await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 32_000);
        let (res, asked) = run_answering(run, Some(tools::ask::QuestionReply::Dismissed)).await;
        assert!(asked.is_empty(), "an invalid call isn't shown");
        assert!(res.tool_results["call-h"].content.contains("2 to 4 options"));

        let (url, _) = mock_server(|_, _| Reply::Call(tools::ask::NAME, ASK)).await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 32_000);
        let (res, asked) = run_answering(run, None).await;
        assert_eq!(asked.len(), 1);
        assert!(res.cancelled);
        assert!(res.tool_results["call-h"].content.contains("interrupted by the user"));
    }

    /// Run the agent in plan mode, answering each plan it presents with the next
    /// of `replies` (and failing on any permission prompt). Returns the plans shown.
    async fn run_planning(run: AgentRun, replies: Vec<tools::plan::PlanReply>) -> (RunResult, Vec<String>) {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut replies = replies.into_iter();
        let mut plans = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::PlanApproval { plan, reply, .. } => {
                    plans.push(plan);
                    let r = replies.next().expect("a reply for each plan");
                    let _ = reply.lock().unwrap().take().unwrap().send(r);
                }
                AgentEvent::PermissionRequest { name, .. } => panic!("asked permission for {name}"),
                AgentEvent::Finished(r) => return (r, plans),
                _ => {}
            }
        }
        panic!("agent ended without Finished");
    }

    #[tokio::test]
    async fn plan_mode_waits_for_an_approved_plan() {
        use tools::plan::PlanReply;
        let (url, seen) = mock_server(|_, idx| match idx {
            0 => Reply::CallAs("w1", "Write", r#"{"file_path":"notes.txt","content":"hello"}"#),
            1 => Reply::CallAs("p1", tools::plan::NAME, r###"{"plan":"## Plan\n1. Write notes.txt"}"###),
            2 => Reply::CallAs("p2", tools::plan::NAME, r###"{"plan":"## Plan\n1. Write notes.txt saying hello"}"###),
            3 => Reply::CallAs("w2", "Write", r#"{"file_path":"notes.txt","content":"hello"}"#),
            _ => Reply::Text("Done.", 100),
        })
        .await;
        let (mut run, dir) = agent(url, vec![ChatMessage::user("write notes")], 32_000);
        let mode = Arc::new(Mutex::new(PermissionMode::Plan));
        run.mode = mode.clone();
        let (res, plans) = run_planning(
            run,
            vec![
                PlanReply::KeepPlanning(Some("Say hello in it".into())),
                PlanReply::Approve(PermissionMode::AcceptEdits),
            ],
        )
        .await;
        let reqs = seen.lock().unwrap().clone();
        // Told once, right after the user's message; never told it's off (the
        // approval said so).
        let first = reqs[0]["messages"].as_array().unwrap();
        assert_eq!(first.len(), 3, "system, user, note");
        assert!(first[2]["content"].as_str().unwrap().contains("Plan mode is on"));
        assert_eq!(sent_text(&reqs[4]).matches(tools::plan::ON_SUMMARY).count(), 1);
        assert!(!sent_text(&reqs[4]).contains(tools::plan::OFF_SUMMARY));
        // An edit before the plan is refused, pointing at ExitPlanMode.
        let w1 = &res.tool_results["w1"];
        assert!(w1.is_error && w1.content.contains("ExitPlanMode"), "{}", w1.content);
        // The first plan comes back with the feedback; the second is approved.
        assert_eq!(plans, ["## Plan\n1. Write notes.txt", "## Plan\n1. Write notes.txt saying hello"]);
        assert!(sent_text(&reqs[2]).contains("Their feedback: Say hello in it"), "{}", sent_text(&reqs[2]));
        assert!(res.tool_results["p1"].is_error);
        let p2 = &res.tool_results["p2"];
        assert_eq!(p2.display, Some(tools::Display::Plan { mode: Some("accept_edits".into()), feedback: None }));
        assert!(sent_text(&reqs[3]).contains("approved your plan"));
        // Approving switched the mode, so the edit ran without asking.
        assert_eq!(*mode.lock().unwrap(), PermissionMode::AcceptEdits);
        assert!(!res.tool_results["w2"].is_error, "{}", res.tool_results["w2"].content);
        assert_eq!(std::fs::read_to_string(dir.path().join("notes.txt")).unwrap(), "hello");
    }

    #[tokio::test]
    async fn plan_outside_plan_mode_needs_no_approval() {
        let (url, _) = mock_server(|_, idx| match idx {
            0 => Reply::CallAs("p1", tools::plan::NAME, r#"{"plan":"1. Do it"}"#),
            _ => Reply::Text("Done.", 100),
        })
        .await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 32_000);
        let (res, plans) = run_planning(run, vec![]).await;
        assert!(plans.is_empty());
        assert!(res.tool_results["p1"].content.contains("no plan to approve"));
        assert!(!res.messages.iter().any(|m| m.is_note()), "no plan-mode notes outside plan mode");
    }

    #[test]
    fn plan_mode_is_told_when_it_changes() {
        let (mut run, _d) = agent(String::new(), vec![ChatMessage::user("a")], 32_000);
        let kind = |m: Option<ChatMessage>| m.and_then(|m| m.kind);
        // Never in plan mode: nothing to say.
        assert_eq!(kind(plan_note(&run, false)), None);
        let on = plan_note(&run, true).unwrap();
        assert_eq!(on.kind.as_deref(), Some(client::PLAN_ON));
        assert!(on.content.as_deref().unwrap().contains(tools::plan::ON_SUMMARY));
        run.messages.push(on);
        assert_eq!(kind(plan_note(&run, true)), None, "told already");
        // Switched off by hand: told once.
        let off = plan_note(&run, false).unwrap();
        assert_eq!(off.kind.as_deref(), Some(client::PLAN_OFF));
        run.messages.push(off);
        assert_eq!(kind(plan_note(&run, false)), None);
        // On again, then the note goes into a compaction's summary: told again.
        run.messages.push(plan_note(&run, true).unwrap());
        run.messages.push(ChatMessage::user("b"));
        assert_eq!(kind(plan_note(&run, true)), None);
        run.compactions.push(Compaction {
            at: run.messages.len() - 1,
            summary: String::new(),
            tokens_before: 0,
            tokens_after: 0,
            manual: false,
            ledger: String::new(),
            restored: Vec::new(),
            focus: None,
            thinking_before: 0,
            plan: None,
            cost: 0.0,
        });
        assert_eq!(kind(plan_note(&run, true)).as_deref(), Some(client::PLAN_ON));
        // An approved plan ends plan mode: nothing to say once it's off.
        run.messages.push(ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![client::ToolCall {
                id: "p".into(),
                kind: "function".into(),
                function: client::FunctionCall { name: tools::plan::NAME.into(), arguments: "{}".into() },
            }]),
            ..Default::default()
        });
        run.messages.push(ChatMessage::tool("p", "approved"));
        run.tool_results.insert("p".into(), tools::plan::approved(PermissionMode::Ask));
        assert_eq!(kind(plan_note(&run, false)), None);
    }

    #[test]
    fn history_is_a_read_only_tool() {
        assert!(tools::is_read_only("History"));
        assert!(tools::definitions(false).iter().any(|d| d["function"]["name"] == "History"));
    }

    #[test]
    fn reasoning_budget_is_half_the_free_window() {
        // A fresh task in a 100k window: the full budget; in a 52k one, half the
        // 48k left.
        assert_eq!(reasoning_budget(100_000.0, 4_000, None, None), Some(MAX_REASONING));
        assert_eq!(reasoning_budget(52_000.0, 4_000, None, None), Some(24_000));
        // 70% full: half of the 15.6k left, so the answer keeps the other half.
        assert_eq!(reasoning_budget(52_000.0, 36_400, Some("xhigh"), None), Some(7_800));
        // Nearly or over full: a small floor (compaction comes first anyway).
        assert_eq!(reasoning_budget(52_000.0, 51_900, None, None), Some(MIN_REASONING));
        assert_eq!(reasoning_budget(52_000.0, 60_000, None, None), Some(MIN_REASONING));
        // Thinking off: no budget.
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("off"), None), None);
        // Lower effort levels think less: a lower cap, still half the free window
        // when that is less, never under the floor.
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("medium"), None), Some(16_384));
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("low"), None), Some(8_192));
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("minimal"), None), Some(4_096));
        assert_eq!(reasoning_budget(100_000.0, 4_000, Some("high"), None), Some(MAX_REASONING));
        assert_eq!(reasoning_budget(100_000.0, 4_000, Some("on"), None), Some(MAX_REASONING));
        assert_eq!(reasoning_budget(52_000.0, 46_000, Some("medium"), None), Some(3_000));
        assert_eq!(reasoning_budget(52_000.0, 51_900, Some("low"), None), Some(MIN_REASONING));
        // The budget set in Settings replaces the effort's cap, above or below it,
        // and still leaves half the free window to the answer.
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("low"), Some(12_000)), Some(12_000));
        assert_eq!(reasoning_budget(52_000.0, 4_000, None, Some(30_000)), Some(24_000));
        assert_eq!(reasoning_budget(52_000.0, 4_000, None, Some(200)), Some(200));
        assert_eq!(reasoning_budget(52_000.0, 51_900, None, Some(2_000)), Some(MIN_REASONING));
        // Budget off, or thinking off: none.
        assert_eq!(reasoning_budget(52_000.0, 4_000, None, Some(0)), None);
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("off"), Some(8_000)), None);
        assert_eq!(thousands(51_234), "51,234");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_000_000), "1,000,000");
    }

    #[tokio::test]
    async fn cut_off_reply_is_kept_out_and_retried() {
        let (url, seen) = mock_server(|_, idx| match idx {
            0 => Reply::CutOff("PLANNING EVERYTHING IN MY HEAD", None),
            _ => Reply::Text("Wrote the files.", 120),
        })
        .await;
        // A window with room for the full thinking budget.
        let (run, _d) = agent(url, vec![ChatMessage::user("build a calculator")], 100_000);
        let (r, notes) = run_collect(run).await;
        assert!(notes.iter().all(|n| !n.starts_with("error")), "recovered: {notes:?}");
        let roles: Vec<(&str, Option<&str>)> =
            r.messages.iter().map(|m| (m.role.as_str(), m.kind.as_deref())).collect();
        assert_eq!(
            roles,
            [("user", None), ("assistant", Some(client::CUT_OFF)), ("user", Some(client::NOTE)), ("assistant", None)]
        );
        // The cut-off thinking stays in the transcript ...
        assert_eq!(r.messages[1].reasoning_content.as_deref(), Some("PLANNING EVERYTHING IN MY HEAD"));
        let note = r.messages[2].content.as_deref().unwrap();
        assert!(note.contains("51,234 tokens of thinking"), "{note}");
        // ... but the retry doesn't send it: only the note about it.
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(!sent_text(&seen[1]).contains("PLANNING"));
        assert!(sent_text(&seen[1]).contains("Your previous reply was cut off"));
        // Every request carries a thinking budget.
        for req in seen.iter() {
            assert_eq!(req["reasoning_budget_tokens"], MAX_REASONING);
            assert_eq!(req["reasoning_budget_message"], client::BUDGET_MESSAGE);
        }
    }

    #[tokio::test]
    async fn budget_follows_the_effort_or_the_template_default() {
        for (effort, default, setting, budget) in [
            (Some("low"), Some("xhigh"), None, json!(8_192)),
            (None, Some("medium"), None, json!(16_384)),
            (None, Some("xhigh"), None, json!(MAX_REASONING)),
            (Some("off"), Some("xhigh"), None, Value::Null),
            // Settings → Sampling → Thinking budget: a number, or off.
            (None, Some("xhigh"), Some(6_000), json!(6_000)),
            (None, Some("xhigh"), Some(0), Value::Null),
        ] {
            let (url, seen) = mock_server(|_, _| Reply::Text("Done.", 10)).await;
            let (mut run, _d) = agent(url, vec![ChatMessage::user("go")], 100_000);
            run.effort = effort.map(String::from);
            run.default_effort = default.map(String::from);
            run.sampling.thinking_budget = setting;
            run_collect(run).await;
            let seen = seen.lock().unwrap();
            assert_eq!(seen[0]["reasoning_budget_tokens"], budget, "{effort:?} / {default:?} / {setting:?}");
            if budget.is_null() {
                assert!(seen[0].get("reasoning_budget_message").is_none());
            }
        }
    }

    #[tokio::test]
    async fn second_cut_off_in_a_row_ends_the_run() {
        let (url, seen) = mock_server(|_, _| Reply::CutOff("again", None)).await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 52_000);
        let (r, notes) = run_collect(run).await;
        assert_eq!(seen.lock().unwrap().len(), 2, "one retry, then stop");
        assert!(
            notes.iter().any(|n| n.contains("cut off again") && n.contains("51,234 tokens")),
            "{notes:?}"
        );
        assert!(r.messages.iter().filter(|m| m.is_cut_off()).count() == 2);
    }

    #[tokio::test]
    async fn cut_off_tool_call_never_runs() {
        let (url, _seen) = mock_server(|_, idx| match idx {
            0 => Reply::CutOff("", Some(("Bash", r#"{"command":"touch made-by-cut-off"#))),
            _ => Reply::Text("Done.", 120),
        })
        .await;
        let (run, dir) = agent(url, vec![ChatMessage::user("go")], 52_000);
        let (r, notes) = run_collect(run).await;
        assert!(notes.iter().all(|n| !n.starts_with("error")), "{notes:?}");
        assert!(!dir.path().join("made-by-cut-off").exists(), "the cut-off call didn't run");
        assert!(r.tool_results.is_empty());
        assert!(r.messages[1].is_cut_off() && r.messages[1].tool_calls.is_none());
        let note = r.messages[2].content.as_deref().unwrap();
        assert!(note.contains("did not run"), "not thinking-only: {note}");
    }

    /// A long autonomous turn whose steps think a lot: `n` steps, each with
    /// `thinking` characters of reasoning and an output of `output` characters.
    fn thinking_history(n: usize, thinking: usize, output: usize) -> Vec<ChatMessage> {
        let mut history = bash_history(n);
        for (i, m) in history.iter_mut().filter(|m| m.role == "assistant").enumerate() {
            m.reasoning_content = Some(format!("THINK{i} {}", "r".repeat(thinking)));
        }
        for (i, m) in history.iter_mut().filter(|m| m.role == "tool").enumerate() {
            m.content = Some(format!("STEP{i}-OUTPUT {}", "q".repeat(output)));
        }
        history
    }

    #[tokio::test]
    async fn clearing_also_drops_old_thinking() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = thinking_history(10, 4000, 1500);
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        // Clearing the old outputs alone wouldn't be enough (it would take a summary).
        let mut outputs_only = history.clone();
        for m in outputs_only.iter_mut().take(15).filter(|m| m.role == "tool") {
            m.content = Some("x".repeat(200));
        }
        assert!(estimate_of(&outputs_only) as f64 > clear_target() * n_ctx as f64);

        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["cleared"], "no model summary needed");
        let sent = sent_text(&seen.lock().unwrap()[0]);
        assert!(!sent.contains("THINK0 ") && !sent.contains("THINK6 "), "old thinking dropped");
        assert!(sent.contains("THINK8 ") && sent.contains("THINK9 "), "the newest steps keep theirs");
        assert!(res.compactions.is_empty());
    }

    /// `thinking_history` whose second step thinks at length first (the plan).
    fn history_with_plan(n: usize, thinking: usize, output: usize, plan: usize) -> Vec<ChatMessage> {
        let mut history = thinking_history(n, thinking, output);
        history[3].reasoning_content = Some(format!("PLAN-START {} PLAN-END", "p".repeat(plan)));
        history
    }

    #[tokio::test]
    async fn clearing_keeps_the_tasks_plan_thought() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = history_with_plan(10, 600, 1500, 20_000);
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (_, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["cleared"], "clearing is still enough");
        let sent = sent_text(&seen.lock().unwrap()[0]);
        assert!(sent.contains("PLAN-END"), "the plan thought is still sent");
        assert!(!sent.contains("PLAN-START"), "its end, in a tenth of the window");
        assert!(sent.contains("characters of this thought are left out to save space"));
        assert!(!sent.contains("THINK0 ") && !sent.contains("THINK5 "), "other old thinking dropped");
        assert!(sent.contains("THINK9 "));
    }

    #[tokio::test]
    async fn compaction_carries_the_tasks_plan_thought() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text("## Goal\nBuild everything.\n## Key facts\nNone.\n## Current state\nSteps done.\n## Next steps\nContinue.", 900)
            } else {
                Reply::Text("Built.", 500)
            }
        })
        .await;
        // Small outputs (nothing worth clearing): only a summary can help.
        let history = history_with_plan(12, 400, 400, 12_000);
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["compacting", "compacted"]);
        let c = &res.compactions[0];
        assert!(c.at > 3, "the plan thought was summarized (at {})", c.at);
        assert!(c.plan.as_deref().is_some_and(|p| p.ends_with("PLAN-END")), "{:?}", c.plan.as_deref().map(|p| p.len()));
        let reqs = seen.lock().unwrap().clone();
        let next = sent_text(reqs.iter().rfind(|r| !is_summary_request(r)).unwrap());
        assert!(next.contains("<your-thinking>") && next.contains("PLAN-END"), "sent after the summary");
        // Within its tenth of the window (this window is too small for the target:
        // the tool definitions and the reserved summary are a third of it).
        let plan = c.plan.as_deref().unwrap();
        assert!(plan.lines().skip(1).map(|l| l.len()).sum::<usize>() <= compact::plan_budget(n_ctx), "{}", plan.len());
        assert!(plan.starts_with("[... the first "), "cut to its end");
    }

    #[tokio::test]
    async fn compaction_keeps_recent_steps_and_the_newest_ones_thinking() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text(
                    "## Goal\nBuild everything. SUMMARY-MARKER\n## Key facts\nNone.\n## Current state\nSteps done.\n## Next steps\nContinue.",
                    900,
                )
            } else {
                Reply::Text("Built.", 500)
            }
        })
        .await;
        // Small outputs (nothing worth clearing): only a summary can help.
        let history = thinking_history(12, 5000, 400);
        let len = history.len();
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["compacting", "compacted"]);
        let c = &res.compactions[0];
        assert!(
            (c.tokens_after as f64) <= compact::after_target() * n_ctx as f64,
            "{} of {n_ctx} left",
            c.tokens_after
        );
        // Several recent steps are kept verbatim, measured without their thinking.
        assert!(len - c.at >= 6, "kept {} messages", len - c.at);
        // The newest step keeps its thinking (room for one 5,000-character thought):
        // sent from the step before's tool result on.
        assert_eq!(c.thinking_before, len - 3, "at {}", c.at);
        let reqs = seen.lock().unwrap().clone();
        let next = sent_text(reqs.iter().rfind(|r| !is_summary_request(r)).unwrap());
        assert!(next.contains("SUMMARY-MARKER"));
        assert!(next.contains("make step11"), "latest step kept");
        assert!(next.contains("THINK11 "), "the newest step keeps its thinking");
        assert!(!next.contains("THINK10 "), "older kept steps go without theirs");
    }

    #[tokio::test]
    async fn tool_output_is_cut_to_a_sixth_of_the_window_in_tokens() {
        // The mock's tokenizer makes a token of every byte: 12,000 digits are
        // 12,000 tokens, over the 5,461 a 32k window allows one result.
        let (url, seen) = mock_server(|_, idx| match idx {
            0 => Reply::CallAs("dump-1", "Bash", r#"{"command":"head -c 12000 /dev/zero | tr '\\0' 7"}"#),
            _ => Reply::Text("Done.", 500),
        })
        .await;
        let (run, _d) = agent(url, vec![ChatMessage::user("dump it")], 32768);
        let (res, _) = run_collect(run).await;
        let out = &res.tool_results["dump-1"].content;
        assert!(out.contains("characters truncated"), "{}", &out[..200.min(out.len())]);
        let digits = out.chars().filter(|c| *c == '7').count();
        assert!((4000..=5461).contains(&digits), "{digits} digits kept");
        assert!(out.starts_with("7777") && out.ends_with("7777"), "head and tail kept");
        // The model gets the same cut output.
        let reqs = seen.lock().unwrap().clone();
        assert!(sent_text(&reqs[1]).contains("characters truncated"));
    }

    #[tokio::test]
    async fn without_a_token_count_the_output_is_cut_by_a_guess() {
        // Nothing listens on port 1: llama-server can't count, the guess is used.
        let url = &client::Endpoint::llama("http://127.0.0.1:1");
        let english = "The parser reads one line at a time and keeps going. ".repeat(110);
        let out = fit_output(ToolOutput::ok(english.clone()), url, 16384).await;
        assert_eq!(out.content, english, "about 1.5k tokens fit in 2.7k");
        let japanese = "美少女万華鏡呪われし伝説の少女".repeat(400);
        let out = fit_output(ToolOutput::ok(japanese), url, 16384).await;
        assert!(out.content.contains("characters truncated"));
        let kept = out.content.chars().filter(|c| !c.is_ascii()).count();
        assert!(kept <= 16384 / 6, "{kept} characters of Japanese kept");
        // Over the character cap in any case, with one marker for the whole cut.
        let long = "word ".repeat(10_000);
        let out = fit_output(ToolOutput::ok(long), url, 1_000_000).await;
        assert_eq!(out.content.matches("characters truncated").count(), 1);
        assert!(out.content.contains("[20000 characters truncated]"), "{}", out.content.len());
    }
}
