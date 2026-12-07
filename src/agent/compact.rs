//! Context compaction: when a conversation nears the model's context window,
//! the request is made smaller in steps. The full history stays in the session
//! for display (and for the History tool); only what is sent to the model changes.
//!
//! Above [`compact_at`]:
//! 1. If clearing all but the newest tool outputs brings the request back under
//!    [`clear_target`], that's done (no model call).
//! 2. Otherwise older turns are replaced by a model-written summary plus a
//!    ledger the app builds itself (user messages, files changed, commands run),
//!    and the latest turns are kept verbatim, aiming to leave [`after_target`] of
//!    the window. Of their thinking only the newest steps' is kept, as much as fits
//!    in half the share kept verbatim ([`thinking_kept_from`]).
//!
//! Other thinking from before a compaction or a clearing point is not sent again
//! (Qwen3.8's and Qwen4's templates resend all of it, and it is half of a long run),
//! except the task's plan: the thoughts that stand out in the task in progress
//! (Qwen4 often starts the work with one many times longer than the rest), within a
//! tenth of the window ([`plan_thoughts`]; at a compaction they go along after the
//! summary, `Compaction::plan`). The rest isn't lost either: the summarizer's
//! transcript has the thinking too (newest first, each thought's end, where it
//! reached its conclusion), and History shows it.
//! 3. If the request is still above [`compact_at`] after that (the latest step
//!    alone is that big, or summarizing failed), old tool outputs are shortened
//!    per tool as a last resort (a Bash run keeps its command, error lines and
//!    end; an old Read is cleared).
//!
//! "The newest tool outputs" are the newest [`KEEP_RECENT_TOOL_RESULTS`] that are
//! big enough to be worth shortening, and the small ones among them, so a few
//! short results (a task list update, an edit confirmation) don't push out the
//! file the model just read.
//!
//! Each step only depends on the messages and on sticky state, so the start of
//! the prompt stays the same between requests and llama-server can reuse its cache.

use std::sync::OnceLock;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::llama::client::{self, ChatMessage, ChatRequest};

/// Compact when the next request is estimated above this share of the window.
const COMPACT_AT_DEFAULT: f64 = 0.80;
/// Tool results that are never shortened or cleared: the newest this many big
/// ones (over [`TRIMMED_TOOL_CHARS`]) and the small ones after the oldest of them.
pub const KEEP_RECENT_TOOL_RESULTS: usize = 3;
/// Old tool outputs longer than this are shortened when trimming.
const TRIMMED_TOOL_CHARS: usize = 1200;
/// Rough characters-per-token used until the server reports real counts.
pub const CHARS_PER_TOKEN: f64 = 3.2;
/// Tokens reserved for the model's summary when planning a compaction.
const SUMMARY_RESERVE_TOKENS: u64 = 2500;

/// Share of the window at which the conversation is compacted (overridable with
/// `LLAMA_CODE_COMPACT_AT`, e.g. `0.3`, to test compaction with short sessions).
pub fn compact_at() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("LLAMA_CODE_COMPACT_AT")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| (0.05..=0.95).contains(v))
            .unwrap_or(COMPACT_AT_DEFAULT)
    })
}

/// Clearing old tool outputs is enough (no summary) if it brings the request
/// under this share of the window (60% by default).
pub fn clear_target() -> f64 {
    compact_at() * 0.75
}

/// What a compaction aims to leave (about 36% by default): low, so that it doesn't
/// fire again a few steps later (with 55% a 52k window compacted every 10–20
/// messages), but with room for the summary, the ledger, a few recent steps and
/// the files being edited.
pub fn after_target() -> f64 {
    compact_at() * 0.45
}

/// One compaction: messages before `at` are represented by `summary` + `ledger`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Compaction {
    pub at: usize,
    pub summary: String,
    /// Estimated context tokens before and after compacting.
    pub tokens_before: u64,
    pub tokens_after: u64,
    #[serde(default)]
    pub manual: bool,
    /// State recorded by the app, not the model (see `ledger::build`).
    #[serde(default)]
    pub ledger: String,
    /// Files edited before `at`, as they were on disk when compacting.
    #[serde(default)]
    pub restored: Vec<RestoredFile>,
    /// What the user asked the summary to focus on (`/compact <focus>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus: Option<String>,
    /// The thinking of messages before this index is not sent: of the messages kept
    /// verbatim only the newest steps keep theirs ([`thinking_kept_from`]; `0` in
    /// sessions from before this), besides the task's plan thoughts ([`plan_thoughts`]).
    #[serde(default)]
    pub thinking_before: usize,
    /// The task's plan thoughts from before `at` (the summarized part), word for
    /// word or their end, sent after the summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    /// What writing the summary cost on OpenRouter (US dollars; 0 locally).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cost: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RestoredFile {
    pub path: String,
    /// Line-numbered like a Read result.
    pub content: String,
}

/// What the model sees of the conversation: the compaction in effect, how many
/// old tool outputs are cleared, and whether old tool outputs are shortened.
#[derive(Debug, Clone, Copy, Default)]
pub struct View<'a> {
    pub compaction: Option<&'a Compaction>,
    /// Tool outputs of messages before this index are replaced by one-line stubs,
    /// and their thinking is not sent.
    pub clear_before: usize,
    pub trim: bool,
    /// Characters of the task's plan thoughts that are still sent from before the
    /// point where thinking stops ([`plan_thoughts`], [`plan_budget`]; 0: none).
    pub plan_chars: usize,
}

impl View<'_> {
    pub fn start(&self) -> usize {
        self.compaction.map_or(0, |c| c.at)
    }
}

/// Estimated tokens per part of the request, for the context menu.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ContextInfo {
    /// System prompt and tool definitions.
    pub system: u64,
    /// Summary, ledger and restored files of the compaction in effect.
    pub memory: u64,
    pub conversation: u64,
    pub tool_outputs: u64,
    pub trimmed: bool,
    pub cleared: bool,
}

/// Tokens for `chars` characters at `ratio` tokens per character.
pub fn tokens_at(chars: usize, ratio: f64) -> u64 {
    (chars as f64 * ratio).ceil() as u64
}

pub fn default_ratio() -> f64 {
    1.0 / CHARS_PER_TOKEN
}

/// Tokens per character measured on a request the server counted.
pub fn calibrate(prompt_tokens: u64, sent_chars: usize) -> Option<f64> {
    (sent_chars > 2000 && prompt_tokens > 0)
        .then(|| (prompt_tokens as f64 / sent_chars as f64).clamp(0.15, 0.65))
}

/// One tool result may fill at most this share of the window (1/6: 30,000
/// characters of English output, `tools::MAX_OUTPUT_CHARS`, in a 60k window).
const OUTPUT_SHARE: u64 = 6;

/// Most tokens one tool result may take in a window of `n_ctx` tokens.
pub fn output_budget(n_ctx: u64) -> usize {
    (n_ctx / OUTPUT_SHARE).max(1024) as usize
}

/// A guess at how many tokens `text` is, for when llama-server can't count
/// them: letters go a few to a token, digits and punctuation often one each,
/// and characters outside ASCII (Japanese, Chinese) a token or more each. On
/// 30,000 characters of English that's about 7.5k tokens, of a hex dump
/// (`0xce, 0xe9, …`) 13k, of Japanese 36k.
pub fn rough_tokens(text: &str) -> usize {
    let t: f64 = text
        .chars()
        .map(|c| {
            if c.is_ascii_alphabetic() {
                0.25
            } else if c.is_ascii_whitespace() {
                0.15
            } else if c.is_ascii() {
                0.6
            } else {
                1.2
            }
        })
        .sum();
    t.ceil() as usize
}

/// How many characters of a text of `chars` characters and `tokens` tokens fit
/// in `budget` tokens, assuming the tokens are spread evenly (with a tenth to
/// spare, since they aren't quite).
pub fn chars_in_budget(chars: usize, tokens: usize, budget: usize) -> usize {
    if tokens <= budget {
        return chars;
    }
    (chars as f64 * budget as f64 / tokens as f64 * 0.9) as usize
}

/// Rough context cost of one image, in characters of text (about 1200 tokens).
const IMAGE_CHARS: usize = 3840;

fn message_chars(m: &ChatMessage) -> usize {
    m.images.len() * IMAGE_CHARS
        + m.content.as_ref().map_or(0, |c| c.len())
        + m.thinking_chars()
        + m.tool_calls
            .iter()
            .flatten()
            .map(|t| t.function.name.len() + t.function.arguments.len() + 16)
            .sum::<usize>()
        + 8
}

pub fn messages_chars(ms: &[ChatMessage]) -> usize {
    ms.iter().map(message_chars).sum()
}

/// The system prompt, extended with a note about the summary if there is one.
pub fn system_with_summary(system: &str, compaction: Option<&Compaction>) -> String {
    match compaction {
        Some(_) => format!(
            "{system}\n\n# Earlier conversation\nThe conversation grew too long for the context window, so its earlier part was replaced by a summary at the start of the conversation. That summary is your memory of it: rely on it, and continue the work from where it left off without repeating finished steps. Exact earlier details (old messages, your earlier thinking, full tool outputs) can be looked up with the History tool.\n"
        ),
        None => system.to_string(),
    }
}

/// The compaction as the model sees it, at the top of the first user turn. Small
/// models pay far more attention to the conversation than to the system prompt.
pub fn summary_preamble(c: &Compaction) -> String {
    let mut s = format!(
        "This session continues an earlier conversation that grew too long for the context window. \
Here is a summary of everything before this point; treat it as your own memory of the conversation, \
including anything the user told you. The messages after this summary are newer than it: where they \
differ from its current state or next steps, follow the messages.\n\n<summary>\n{}\n</summary>",
        c.summary.trim()
    );
    if !c.ledger.trim().is_empty() {
        s.push_str(&format!(
            "\n\n<recorded-state>\nRecorded by the app (exact, not a summary):\n\n{}\n</recorded-state>",
            c.ledger.trim()
        ));
    }
    if let Some(plan) = c.plan.as_deref().filter(|p| !p.trim().is_empty()) {
        s.push_str(&format!(
            "\n\n<your-thinking>\nYour thinking from the task in progress that stood out (far longer than the rest), most likely where you worked out how to do it. The conversation no longer has it, so it is kept here word for word:\n\n{}\n</your-thinking>",
            plan.trim()
        ));
    }
    if !c.restored.is_empty() {
        s.push_str("\n\nFiles edited earlier, as they were when the conversation was compacted:");
        for f in &c.restored {
            s.push_str(&format!(
                "\n<file path=\"{}\">\n{}\n</file>",
                f.path,
                f.content.trim_end()
            ));
        }
    }
    s.push_str(
        "\n\nThe full earlier conversation, with complete tool outputs and your thinking, can be searched and read with the History tool.",
    );
    s
}

/// A tool output big enough to be worth shortening or clearing.
fn is_substantial(m: &ChatMessage) -> bool {
    !m.images.is_empty() || m.content.as_ref().is_some_and(|c| c.len() > TRIMMED_TOOL_CHARS)
}

/// Position in `tool_idx` (indices of the tool messages in `messages`) from which
/// tool outputs are kept whole: the newest [`KEEP_RECENT_TOOL_RESULTS`] substantial
/// ones and the small ones after the oldest of them. `None` if there are fewer.
fn recent_start(messages: &[ChatMessage], tool_idx: &[usize]) -> Option<usize> {
    tool_idx
        .iter()
        .enumerate()
        .rev()
        .filter(|&(_, &i)| is_substantial(&messages[i]))
        .nth(KEEP_RECENT_TOOL_RESULTS - 1)
        .map(|(p, _)| p)
}

/// Tool name and arguments of every tool call, by call id.
fn calls_by_id(messages: &[ChatMessage]) -> std::collections::HashMap<&str, (&str, Value)> {
    messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .map(|t| {
            let args = crate::tools::parse_args(&t.function.arguments).unwrap_or(Value::Null);
            (t.id.as_str(), (t.function.name.as_str(), args))
        })
        .collect()
}

/// Short description of a tool call's main argument, for stubs.
fn call_brief(args: &Value) -> String {
    let urls = crate::tools::web::urls(args).join(" ");
    let main = [
        "file_path",
        "command",
        "pattern",
        "path",
        "query",
        "task_id",
    ]
    .iter()
    .find_map(|k| args.get(k).and_then(Value::as_str))
    .unwrap_or(&urls);
    let one_line = main.lines().next().unwrap_or("");
    let mut b: String = one_line.chars().take(100).collect();
    if b.len() < main.len() {
        b.push('…');
    }
    b
}

fn head_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

fn tail_chars(s: &str, n: usize) -> &str {
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    match s.char_indices().nth(count - n) {
        Some((i, _)) => &s[i..],
        None => s,
    }
}

fn looks_like_error(line: &str) -> bool {
    let l = line.to_lowercase();
    [
        "error",
        "warning",
        "fail",
        "panicked",
        "exception",
        "traceback",
        "fatal",
    ]
    .iter()
    .any(|k| l.contains(k))
}

/// One-line replacement for a cleared tool output.
pub fn stub_tool_output(name: &str, args: &Value, content: &str, index: usize) -> String {
    let first = content.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    let first: String = first.chars().take(120).collect();
    let brief = call_brief(args);
    let what = if brief.is_empty() {
        name.to_string()
    } else {
        format!("{name} {brief}")
    };
    format!(
        "[{what}: output cleared from context to save space (it began: \"{first}\"). Full output: History(message={index})]"
    )
}

/// Shortened version of an old tool output, chosen by tool. `None` = keep as is.
/// `superseded` marks a Read of a file that was read again later.
pub fn compress_tool_output(
    name: &str,
    args: &Value,
    content: &str,
    index: usize,
    superseded: bool,
) -> Option<String> {
    let total = content.chars().count();
    let full = format!("Full output: History(message={index})");
    match name {
        "Read" => {
            if total <= TRIMMED_TOOL_CHARS && !(superseded && total > 300) {
                return None;
            }
            let path = args.get("file_path").and_then(Value::as_str).unwrap_or("?");
            let lines = content.lines().filter(|l| l.contains('\t')).count();
            let why = if superseded {
                "it was read again later"
            } else {
                "old file contents are cleared to save space"
            };
            Some(format!(
                "[Read {path}: {lines} lines, cleared from context ({why}). Read the file again if you need it; it may have changed since. {full}]"
            ))
        }
        "Bash" | "TaskOutput" | "TaskInput" => {
            if total <= TRIMMED_TOOL_CHARS {
                return None;
            }
            let head = head_chars(content, 300);
            let tail = tail_chars(content, 900);
            let middle_start = head.len();
            let middle_end = content.len() - tail.len();
            let mut errs: Vec<String> = Vec::new();
            if middle_end > middle_start {
                for l in content[middle_start..middle_end].lines() {
                    if errs.len() >= 20 {
                        break;
                    }
                    if looks_like_error(l) {
                        let l: String = l.trim_end().chars().take(200).collect();
                        if !errs.contains(&l) {
                            errs.push(l);
                        }
                    }
                }
            }
            let mut s = format!("{head}\n[... output shortened to save context; {full}]\n");
            if !errs.is_empty() {
                s.push_str("[lines in the omitted part that look like errors or warnings:]\n");
                s.push_str(&errs.join("\n"));
                s.push_str("\n[...]\n");
            }
            s.push_str(tail);
            Some(s)
        }
        "Grep" | "Glob" | "LS" => {
            let lines: Vec<&str> = content.lines().collect();
            if lines.len() <= 40 && total <= TRIMMED_TOOL_CHARS * 2 {
                return None;
            }
            let shown: Vec<String> = lines
                .iter()
                .take(40)
                .map(|l| l.chars().take(200).collect())
                .collect();
            Some(format!(
                "{}\n[... {} more lines omitted to save context; {full}]",
                shown.join("\n"),
                lines.len().saturating_sub(40)
            ))
        }
        _ => {
            if total <= TRIMMED_TOOL_CHARS {
                return None;
            }
            Some(format!(
                "{}\n[... older output shortened to save context; {} more characters omitted. {full}]",
                head_chars(content, TRIMMED_TOOL_CHARS),
                total - TRIMMED_TOOL_CHARS
            ))
        }
    }
}

/// Messages to send to the model (without the system prompt): everything from
/// the compaction point on, with old tool outputs cleared or shortened as `view`
/// says. The compaction summary, if any, opens the first user turn (a user turn
/// is inserted when the kept part doesn't start with one, so chat templates
/// always see a user first).
pub fn build_context(messages: &[ChatMessage], view: &View) -> Vec<ChatMessage> {
    let start = view.start().min(messages.len());
    let mut out: Vec<ChatMessage> = messages[start..].to_vec();
    let calls = calls_by_id(messages);
    let tool_idx: Vec<usize> = out
        .iter()
        .enumerate()
        .filter(|(_, m)| m.role == "tool")
        .map(|(i, _)| i)
        .collect();
    let keep_from = recent_start(&out, &tool_idx).unwrap_or(0);
    // Read arguments of each tool message, to spot files read again later.
    let read_key = |m: &ChatMessage| -> Option<String> {
        let (name, args) = calls.get(m.tool_call_id.as_deref()?)?;
        (*name == "Read").then(|| {
            format!(
                "{}|{}|{}",
                args.get("file_path").and_then(Value::as_str).unwrap_or(""),
                args.get("offset")
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                args.get("limit").map(|v| v.to_string()).unwrap_or_default()
            )
        })
    };
    let keys: Vec<Option<String>> = tool_idx.iter().map(|&i| read_key(&out[i])).collect();
    for (n, &i) in tool_idx.iter().enumerate() {
        let index = start + i;
        let (name, args) = out[i]
            .tool_call_id
            .as_deref()
            .and_then(|id| calls.get(id))
            .map(|(n, a)| (*n, a.clone()))
            .unwrap_or(("tool", Value::Null));
        let content = out[i].content.clone().unwrap_or_default();
        let cleared = index < view.clear_before;
        let superseded =
            view.trim && keys[n].is_some() && keys[n + 1..].iter().any(|k| k == &keys[n]);
        let replacement = if cleared {
            Some(stub_tool_output(name, &args, &content, index))
        } else if view.trim && (n < keep_from || superseded) {
            compress_tool_output(name, &args, &content, index, superseded)
        } else {
            None
        };
        if (cleared || (view.trim && n < keep_from)) && !out[i].images.is_empty() {
            out[i].images.clear();
            if replacement.is_none() {
                out[i].content = Some(format!(
                    "{content}\n[image removed from context to save space; Read it again to look at it]"
                ));
            }
        }
        if let Some(r) = replacement {
            out[i].content = Some(r);
        }
    }
    // Old thinking is most of what a long run sends (this model's template resends
    // all of it), and the steps themselves, the summary and the ledger say what
    // was done. It goes where the prompt changes anyway, so the cache isn't
    // invalidated any earlier: at a compaction (the messages kept verbatim) and
    // where old tool outputs are cleared.
    // The task's plan thoughts stay, though (see `plan_thoughts`).
    let thinking_before = view
        .clear_before
        .max(view.compaction.map_or(0, |c| c.thinking_before));
    let plan: std::collections::HashMap<usize, usize> = if thinking_before > start && view.plan_chars > 0 {
        plan_thoughts(messages, thinking_before, view.plan_chars).into_iter().collect()
    } else {
        Default::default()
    };
    for (i, m) in out.iter_mut().enumerate() {
        if start + i >= thinking_before {
            continue;
        }
        match plan.get(&(start + i)) {
            Some(&keep) if keep >= m.thinking_chars() => {}
            Some(&keep) => {
                m.reasoning_content = m.reasoning_content.as_deref().map(|r| thought_end(r, keep));
            }
            None => m.drop_thinking(),
        }
    }
    // A reply cut off at the end of the window is shown in the transcript but
    // never sent again: it was discarded (the note after it tells the model).
    out.retain(|m| !m.is_cut_off());
    if view.trim {
        // Reasoning from older turns is not needed to continue.
        let last_user = out.iter().rposition(|m| m.role == "user").unwrap_or(0);
        for m in out.iter_mut().take(last_user) {
            m.drop_thinking();
        }
    }
    match (view.compaction, out.first_mut()) {
        (Some(c), Some(first)) if first.role == "user" => {
            let text = first.content.take().unwrap_or_default();
            first.content = Some(format!("{}\n\n---\n\n{text}", summary_preamble(c)));
        }
        (Some(c), _) => out.insert(
            0,
            ChatMessage::user(format!(
                "{}\n\nContinue the task from where it left off.",
                summary_preamble(c)
            )),
        ),
        (None, Some(first)) if first.role != "user" => out.insert(
            0,
            ChatMessage::user("(Continuing the task from the summary above.)"),
        ),
        (None, _) => {}
    }
    out
}

/// The whole request: system prompt (with the summary note) and the context.
pub fn request_messages(system: &str, messages: &[ChatMessage], view: &View) -> Vec<ChatMessage> {
    let mut all = vec![ChatMessage::system(system_with_summary(
        system,
        view.compaction,
    ))];
    all.extend(build_context(messages, view));
    all
}

/// Characters of a request, plus `overhead` (the tool definitions).
pub fn request_chars(all: &[ChatMessage], overhead: usize) -> usize {
    messages_chars(all) + overhead
}

/// Estimated tokens per part of a request built by [`request_messages`].
pub fn context_info(all: &[ChatMessage], overhead: usize, ratio: f64, view: &View) -> ContextInfo {
    let system = all
        .first()
        .filter(|m| m.role == "system")
        .map_or(0, message_chars)
        + overhead;
    let memory = view.compaction.map_or(0, |c| summary_preamble(c).len());
    let tools: usize = all
        .iter()
        .filter(|m| m.role == "tool")
        .map(message_chars)
        .sum();
    let rest = messages_chars(all) + overhead - system - tools;
    ContextInfo {
        system: tokens_at(system, ratio),
        memory: tokens_at(memory, ratio),
        conversation: tokens_at(rest.saturating_sub(memory), ratio),
        tool_outputs: tokens_at(tools, ratio),
        trimmed: view.trim,
        cleared: view.clear_before > view.start(),
    }
}

/// Where tool outputs would be cleared from to keep only the newest few (see
/// [`recent_start`]): the index of the oldest kept tool message. `None` if that
/// wouldn't clear more.
pub fn next_clear_point(messages: &[ChatMessage], view: &View) -> Option<usize> {
    let tools: Vec<usize> = (view.start()..messages.len())
        .filter(|&i| messages[i].role == "tool")
        .collect();
    let at = tools[recent_start(messages, &tools)?];
    (at > view.clear_before && tools.iter().any(|&i| i >= view.clear_before && i < at))
        .then_some(at)
}

/// Where the verbatim tail should start after compacting: the earliest turn
/// boundary after `start` whose tail fits in `keep_chars`. Prefers user-message
/// boundaries; falls back to the start of a later assistant step inside a long
/// turn. Returns `None` if nothing older than the latest step can be dropped.
pub fn split_point(messages: &[ChatMessage], start: usize, keep_chars: usize) -> Option<usize> {
    let n = messages.len();
    // Measured without thinking: the kept messages lose theirs, except the newest
    // steps', which have a budget of their own (`thinking_kept_from`).
    let suffix = |i: usize| {
        messages[i..]
            .iter()
            .map(|m| message_chars(m) - m.thinking_chars())
            .sum::<usize>()
    };
    let users: Vec<usize> = (start + 1..n)
        .filter(|&i| messages[i].role == "user")
        .collect();
    if let Some(&i) = users.iter().find(|&&i| suffix(i) <= keep_chars) {
        return Some(i);
    }
    let assistants: Vec<usize> = (start + 1..n)
        .filter(|&i| messages[i].role == "assistant")
        .collect();
    if let Some(&i) = assistants.iter().find(|&&i| suffix(i) <= keep_chars) {
        return Some(i);
    }
    // The latest step alone is too big; keep just it (trimming handles the rest).
    assistants
        .last()
        .copied()
        .or(users.last().copied())
        .filter(|&i| i > start)
}

/// The [`Compaction::thinking_before`] of a compaction at `at`: the newest steps of
/// the kept part keep their thinking, as many whole ones as fit in `budget_chars`,
/// so the next step still has the reasoning it was in the middle of. An older one
/// doesn't take the place of a newer one that didn't fit.
pub fn thinking_kept_from(messages: &[ChatMessage], at: usize, budget_chars: usize) -> usize {
    let mut used = 0;
    let mut from = messages.len();
    for i in (at..messages.len()).rev() {
        let m = &messages[i];
        // A cut-off reply is never sent.
        let t = if m.is_cut_off() { 0 } else { m.thinking_chars() };
        if used + t > budget_chars {
            break;
        }
        used += t;
        from = i;
    }
    from
}

/// Share of the window that the plan thoughts kept from before a clearing point or
/// a compaction may take ([`plan_thoughts`]): 26k tokens of a 256k window.
const PLAN_SHARE: f64 = 0.10;
/// A plan thought is at least this long...
const PLAN_MIN_CHARS: usize = 4000;
/// ...and this many times the task's median thought.
const PLAN_OUTLIER: usize = 4;
/// At most this many plan thoughts are kept per task.
const PLAN_THOUGHTS: usize = 2;

/// Characters of plan thoughts kept in a window of `n_ctx` tokens. At a fixed
/// rate, not the calibrated one: a budget that moved with every request could
/// change which thoughts are sent, far back in the prompt.
pub fn plan_budget(n_ctx: u64) -> usize {
    (n_ctx as f64 * PLAN_SHARE * CHARS_PER_TOKEN) as usize
}

/// The thoughts sent from before `before`, where thinking otherwise stops being sent
/// (a clearing point or a compaction's `thinking_before`). Qwen4 often starts the
/// work on a task with one thought many times longer than the rest, where it works
/// out what to build; the steps after it are short and follow it. So the task in
/// progress at `before` (from the last user message before it; notes from the app
/// don't start one) keeps its thoughts that stand out like that, largest first,
/// within `budget` characters; the largest keeps its end when it doesn't fit whole
/// (where it reached its plan). Only the messages before `before` decide it, so it
/// doesn't change as the conversation grows (the prompt prefix stays cached).
/// Message index → characters kept, in order.
pub fn plan_thoughts(messages: &[ChatMessage], before: usize, budget: usize) -> Vec<(usize, usize)> {
    let before = before.min(messages.len());
    let task = messages[..before]
        .iter()
        .rposition(|m| m.role == "user" && m.kind.is_none())
        .map_or(0, |u| u + 1);
    let mut steps: Vec<(usize, usize)> = (task..before)
        .filter(|&i| messages[i].role == "assistant" && !messages[i].is_cut_off())
        .map(|i| (i, messages[i].thinking_chars()))
        .collect();
    if steps.len() < 2 {
        return Vec::new();
    }
    let mut sizes: Vec<usize> = steps.iter().map(|s| s.1).collect();
    sizes.sort_unstable();
    let least = PLAN_MIN_CHARS.max(sizes[(sizes.len() - 1) / 2] * PLAN_OUTLIER);
    steps.retain(|s| s.1 >= least);
    // Largest first; of equal ones the earlier.
    steps.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut left = budget;
    let mut kept = Vec::new();
    for (i, size) in steps.into_iter().take(PLAN_THOUGHTS) {
        let take = if size <= left {
            size
        } else if kept.is_empty() && left >= PLAN_MIN_CHARS && messages[i].reasoning_details.is_none() {
            // Its end. (OpenRouter's reasoning details go back whole or not at all.)
            left
        } else {
            break;
        };
        kept.push((i, take));
        left -= take;
    }
    kept.sort_unstable();
    kept
}

/// The last `keep` characters of a thought, saying that its start is left out.
pub fn thought_end(thought: &str, keep: usize) -> String {
    let t = thought.trim();
    let total = t.chars().count();
    if total <= keep {
        return t.to_string();
    }
    format!(
        "[... the first {} characters of this thought are left out to save space]\n{}",
        total - keep,
        tail_chars(t, keep)
    )
}

/// Placeholder summary of the reserved size, for planning a compaction.
pub fn reserve_summary() -> String {
    "x".repeat((SUMMARY_RESERVE_TOKENS as f64 * CHARS_PER_TOKEN) as usize)
}

/// Share of the summarizer's transcript that the assistant's thinking may take.
const TRANSCRIPT_THINKING_SHARE: usize = 4;
/// Shorter pieces of a cut thought are left out of the transcript.
const MIN_THOUGHT_CHARS: usize = 200;

/// Characters of each message's thinking for the summarizer's transcript: at most
/// `cap` each, newest first, until `total` is spent.
fn thinking_allowances(messages: &[ChatMessage], cap: usize, total: usize) -> Vec<usize> {
    let mut left = total;
    let mut out = vec![0; messages.len()];
    for (i, m) in messages.iter().enumerate().rev() {
        if m.role != "assistant" || m.is_cut_off() {
            continue;
        }
        let len = m.reasoning_content.as_deref().map_or(0, |r| r.trim().chars().count());
        let take = len.min(cap).min(left);
        if take < len && take < MIN_THOUGHT_CHARS {
            continue;
        }
        out[i] = take;
        left -= take;
    }
    out
}

/// Plain-text transcript for the summarizer, fitted to `max_chars`. The thinking of
/// assistant steps is in it (the agent doesn't see its old thinking again, so what
/// it worked out there has to reach the summary): newest first, at most a
/// [`TRANSCRIPT_THINKING_SHARE`]th of the transcript, each thought's end kept
/// (where it reached its conclusion and plan). How much of each thought is a share
/// of the transcript too, so a large window keeps whole thoughts.
pub fn transcript(messages: &[ChatMessage], previous: Option<&str>, max_chars: usize) -> String {
    let render = |tool_limit: usize, arg_limit: usize, think_share: usize| {
        let think = thinking_allowances(
            messages,
            (max_chars / think_share).max(MIN_THOUGHT_CHARS),
            max_chars / TRANSCRIPT_THINKING_SHARE,
        );
        let mut s = String::new();
        if let Some(p) = previous {
            s.push_str("## Summary of the conversation before this part\n");
            s.push_str(p);
            s.push_str("\n\n## Conversation since then\n");
        }
        // A cut-off reply was discarded; the note after it says so.
        for (i, m) in messages.iter().enumerate().filter(|(_, m)| !m.is_cut_off()) {
            match m.role.as_str() {
                "user" => s.push_str(&format!("\nUSER: {}\n", m.content.as_deref().unwrap_or(""))),
                "assistant" => {
                    if let Some(r) = m.reasoning_content.as_deref().map(str::trim).filter(|_| think[i] > 0) {
                        let left_out = r.chars().count() - think[i];
                        let kept = tail_chars(r, think[i]);
                        if left_out > 0 {
                            s.push_str(&format!(
                                "\nASSISTANT (thinking): [... {left_out} earlier characters of this thought left out] {kept}\n"
                            ));
                        } else {
                            s.push_str(&format!("\nASSISTANT (thinking): {kept}\n"));
                        }
                    }
                    if let Some(c) = m.content.as_deref().filter(|c| !c.trim().is_empty()) {
                        s.push_str(&format!("\nASSISTANT: {c}\n"));
                    }
                    for t in m.tool_calls.iter().flatten() {
                        let args: String = t.function.arguments.chars().take(arg_limit).collect();
                        s.push_str(&format!("ASSISTANT called {}({args})\n", t.function.name));
                    }
                }
                "tool" => {
                    let c = m.content.as_deref().unwrap_or("");
                    let short: String = c.chars().take(tool_limit).collect();
                    let more = c.chars().count().saturating_sub(tool_limit);
                    s.push_str(&format!(
                        "RESULT: {short}{}\n",
                        if more > 0 {
                            format!(" [... {more} more chars not shown in this transcript; the assistant saw the full output]")
                        } else {
                            String::new()
                        }
                    ));
                }
                _ => {}
            }
        }
        s
    };
    // Each thought: a 20th of the transcript (7k characters in a 64k window), then less.
    for (tool_limit, arg_limit, think_share) in [
        (20_000, 2000, 20),
        (4000, 1000, 40),
        (1500, 600, 80),
        (600, 300, 160),
        (200, 150, 320),
        (60, 80, 640),
    ] {
        let s = render(tool_limit, arg_limit, think_share);
        if s.len() <= max_chars {
            return s;
        }
    }
    // Still too long: keep the start (the original request) and the most recent part.
    let s = render(60, 80, 640);
    let head: String = s.chars().take(max_chars / 4).collect();
    let tail: String = {
        let v: Vec<char> = s.chars().collect();
        v[v.len().saturating_sub(max_chars * 3 / 4)..]
            .iter()
            .collect()
    };
    format!("{head}\n\n[... middle of the conversation omitted ...]\n\n{tail}")
}

const SUMMARY_SYSTEM: &str = "You write handoff summaries of coding sessions between a user and an AI coding agent. \
The summary replaces the conversation in the agent's context, so it must contain everything needed to continue the work without re-reading the conversation. Be specific and factual; never invent anything.";

/// Section headings the summary must use (checked loosely by [`valid_summary`]).
const SUMMARY_SECTIONS: &[&str] = &[
    "goal",
    "key facts",
    "files",
    "errors",
    "failed attempts",
    "open questions",
    "current state",
    "next steps",
];

const SUMMARY_INSTRUCTIONS: &str = "Write the summary with these sections (markdown headings):
1. **Goal** – what the user asked for, including their exact requirements, constraints and any later changes.
2. **Key facts** – confirmed technical details: project layout, commands that work, APIs, decisions made and why.
3. **Files** – what matters about each file read, created or edited (include short code snippets for important changes).
4. **Errors and fixes** – problems hit and how they were resolved.
5. **Failed attempts** – approaches that were tried and did not work, and why, so they are not tried again.
6. **Open questions** – assumptions not yet verified and questions still open. Keep these apart from confirmed facts.
7. **Current state** – what is done and verified, what is in progress right now.
8. **Next steps** – the remaining work, in order, starting with what the agent was doing at the end, following the plan it had worked out.
Rules:
- Lines marked ASSISTANT (thinking) are the assistant's own reasoning, which it will not see again once this summary replaces the conversation. Keep what it worked out there: its plan and design for work not done yet, decisions and their reasons, and what it found out about the code. Leave out ideas it dropped.
- The app separately records the user's messages word for word, the files changed and the commands run, so you don't need to list those; spend the words on what was learned, decided and why.
- Tool outputs may be shortened in this transcript, but the assistant saw them in full. Treat results the assistant stated (values, findings, conclusions) as established facts; never claim something was not seen just because it is shortened here.
- Include every concrete value, number, name, path and result found so far — anything left out is lost for good.
- Write it as a finished document: state conclusions, without thinking aloud or correcting yourself mid-sentence.
Keep it under about 1000 words. Output only the summary.";

/// Does this look like a summary in the requested format, of an acceptable size?
pub fn valid_summary(summary: &str, max_chars: usize) -> Result<(), String> {
    if summary.len() < 40 {
        return Err("the model returned an empty summary".into());
    }
    if summary.len() > max_chars {
        return Err(format!(
            "the summary is too long ({} characters, at most {max_chars})",
            summary.len()
        ));
    }
    let lower = summary.to_lowercase();
    let found = SUMMARY_SECTIONS
        .iter()
        .filter(|s| lower.contains(*s))
        .count();
    if found < 3 {
        return Err("the summary doesn't follow the requested sections".into());
    }
    Ok(())
}

/// Drop thinking the server didn't split off.
fn strip_thinking(text: &str) -> &str {
    match text.rfind("</think>") {
        Some(i) => &text[i + "</think>".len()..],
        None => text,
    }
}

/// Sizes for a summary request at `ratio` tokens per character (calibrated on the
/// server's own counts when known).
#[derive(Debug, PartialEq)]
pub struct SummaryLimits {
    /// Characters of transcript to send.
    pub transcript_chars: usize,
    /// Longest acceptable summary, in characters.
    pub summary_chars: usize,
    /// Cap on generated tokens (thinking included), so a repetition loop can't
    /// run until the context is full.
    pub max_tokens: u32,
}

pub fn summary_limits(n_ctx: u64, ratio: f64) -> SummaryLimits {
    let ratio = ratio.clamp(0.05, 1.0);
    // Leave room for the instructions and the summary itself.
    let budget_tokens = (n_ctx as f64 * 0.75) as u64 - 2_500.min(n_ctx / 4);
    SummaryLimits {
        transcript_chars: ((budget_tokens as f64 / ratio) as usize).max(2_000),
        summary_chars: ((n_ctx as f64 * 0.15 / ratio) as usize).max(3_000),
        max_tokens: (n_ctx / 4).clamp(1_024, 8_192) as u32,
    }
}

/// Ask the model for a summary of `messages` (optionally building on a previous
/// one). A summary that is malformed or too long is asked for once more. Also
/// returns what the requests cost (OpenRouter).
#[allow(clippy::too_many_arguments)]
pub async fn summarize(
    endpoint: &crate::llama::client::Endpoint,
    messages: &[ChatMessage],
    previous: Option<&str>,
    n_ctx: u64,
    ratio: f64,
    focus: Option<&str>,
    thinking: crate::llama::client::Thinking,
    cancel: &CancellationToken,
) -> Result<(String, f64)> {
    let limits = summary_limits(n_ctx, ratio);
    let mut cost = 0.0;
    let text = transcript(messages, previous, limits.transcript_chars);
    let max_summary = limits.summary_chars;
    let mut instructions = SUMMARY_INSTRUCTIONS.to_string();
    if let Some(f) = focus.map(str::trim).filter(|f| !f.is_empty()) {
        instructions.push_str(&format!(
            "\nThe user asked the summary to focus on: {f}\nKeep everything about that in full detail; other topics can be shorter."
        ));
    }
    let mut last_err = String::new();
    for attempt in 0..2 {
        let mut ins = instructions.clone();
        if attempt > 0 {
            ins.push_str(&format!(
                "\nYour previous answer was rejected because {last_err}. Use exactly the 8 headings above and stay short."
            ));
        }
        let req = vec![
            ChatMessage::system(SUMMARY_SYSTEM),
            ChatMessage::user(format!("<conversation>\n{text}\n</conversation>\n\n{ins}")),
        ];
        let (msg, usage, _) = client::stream_chat(
            endpoint,
            ChatRequest {
                messages: &req,
                tools: &[],
                sampling: &crate::config::Sampling {
                    temperature: Some(0.3),
                    max_tokens: Some(limits.max_tokens),
                    ..Default::default()
                },
                thinking: thinking.clone(),
                // Thinking may use half of the cap; the rest is for the summary.
                reasoning_budget: Some(limits.max_tokens / 2),
            },
            cancel,
            |_| {},
        )
        .await?;
        cost += usage.and_then(|u| u.cost).unwrap_or(0.0);
        let summary = strip_thinking(msg.content.as_deref().unwrap_or(""))
            .trim()
            .to_string();
        match valid_summary(&summary, max_summary) {
            Ok(()) => return Ok((summary, cost)),
            Err(e) => last_err = e,
        }
    }
    bail!("{last_err}")
}

/// Is this server error a context-overflow error?
pub fn is_context_error(err: &str) -> bool {
    let e = err.to_lowercase();
    e.contains("context size")
        || e.contains("exceeds the available context")
        || e.contains("context length")
        || e.contains("too many tokens")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::client::{FunctionCall, ToolCall};

    fn call(id: &str, name: &str, args: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![ToolCall {
                id: id.into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: name.into(),
                    arguments: args.into(),
                },
            }]),
            ..Default::default()
        }
    }

    fn assistant_call(id: &str) -> ChatMessage {
        call(id, "Read", r#"{"file_path":"a.rs"}"#)
    }

    fn convo() -> Vec<ChatMessage> {
        vec![
            ChatMessage::user("first task"),          // 0
            assistant_call("a"),                      // 1
            ChatMessage::tool("a", "x".repeat(5000)), // 2
            ChatMessage {
                role: "assistant".into(),
                content: Some("done 1".into()),
                ..Default::default()
            }, // 3
            ChatMessage::user("second task"),         // 4
            assistant_call("b"),                      // 5
            ChatMessage::tool("b", "y".repeat(3000)), // 6
            assistant_call("c"),                      // 7
            ChatMessage::tool("c", "z".repeat(200)),  // 8
        ]
    }

    fn compaction(at: usize, summary: &str) -> Compaction {
        Compaction {
            at,
            summary: summary.into(),
            tokens_before: 0,
            tokens_after: 0,
            manual: false,
            ledger: String::new(),
            restored: Vec::new(),
            focus: None,
            thinking_before: 0,
            plan: None,
            cost: 0.0,
        }
    }

    #[test]
    fn thinking_is_dropped_before_compaction_and_clear_points() {
        let m: Vec<ChatMessage> = (0..8)
            .map(|i| ChatMessage {
                role: if i % 2 == 0 { "user" } else { "assistant" }.into(),
                content: Some(format!("m{i}")),
                reasoning_content: Some(format!("THINK{i}")),
                ..Default::default()
            })
            .collect();
        let thinking = |ctx: &[ChatMessage]| -> Vec<String> {
            ctx.iter().filter_map(|m| m.reasoning_content.clone()).collect()
        };
        let mut c = compaction(2, "S");
        c.thinking_before = 5;
        let view = View { compaction: Some(&c), ..Default::default() };
        assert_eq!(thinking(&build_context(&m, &view)), ["THINK5", "THINK6", "THINK7"]);
        // A later clearing point moves it on.
        let view = View { compaction: Some(&c), clear_before: 7, ..Default::default() };
        assert_eq!(thinking(&build_context(&m, &view)), ["THINK7"]);
        // Sessions from before the field: nothing dropped.
        let old = compaction(2, "S");
        let view = View { compaction: Some(&old), ..Default::default() };
        assert_eq!(thinking(&build_context(&m, &view)).len(), 6);
    }

    fn thought(t: usize) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            reasoning_content: Some("r".repeat(t)),
            ..Default::default()
        }
    }

    #[test]
    fn newest_steps_keep_their_thinking_as_far_as_it_fits() {
        let m = vec![
            ChatMessage::user("task"),     // 0
            thought(300),                  // 1
            ChatMessage::tool("a", "out"), // 2
            thought(500),                  // 3
            ChatMessage::tool("b", "out"), // 4
            thought(200),                  // 5
            ChatMessage::tool("c", "out"), // 6
        ];
        assert_eq!(thinking_kept_from(&m, 1, 10_000), 1, "all of it fits");
        assert_eq!(thinking_kept_from(&m, 2, 10_000), 2, "nothing before the split");
        assert_eq!(thinking_kept_from(&m, 1, 700), 2, "the newest two");
        assert_eq!(
            thinking_kept_from(&m, 1, 600),
            4,
            "an older thought doesn't stand in for a newer one that didn't fit"
        );
        assert_eq!(thinking_kept_from(&m, 1, 100), 6, "none fits");
        // A cut-off reply is never sent, so its thinking takes nothing.
        let mut cut = m.clone();
        cut[5].kind = Some(client::CUT_OFF.into());
        assert_eq!(thinking_kept_from(&cut, 1, 600), 2);
    }

    fn tagged(tag: &str, t: usize) -> ChatMessage {
        ChatMessage {
            reasoning_content: Some(format!("{tag}{}END-{tag}", "r".repeat(t))),
            ..thought(0)
        }
    }

    /// A task that starts with a short look around, then one long thought (the
    /// plan), then short steps; before it, an earlier task with a long thought.
    fn task_with_plan() -> Vec<ChatMessage> {
        vec![
            ChatMessage::user("old task"),                     // 0
            tagged("OLD", 50_000),                             // 1
            tagged("o", 300),                                  // 2
            ChatMessage::user("build it"),                     // 3
            tagged("a", 500),                                  // 4
            ChatMessage::tool("x", "out"),                     // 5
            tagged("PLAN", 20_000),                            // 6: 20,012 characters
            ChatMessage::tool("y", "out"),                     // 7
            ChatMessage::note("a note", "not a new task"),     // 8
            tagged("b", 400),                                  // 9
            ChatMessage::tool("z", "out"),                     // 10
            tagged("c", 600),                                  // 11
            ChatMessage::tool("w", "out"),                     // 12
        ]
    }

    #[test]
    fn the_tasks_plan_thought_is_the_one_that_stands_out() {
        let m = task_with_plan();
        assert_eq!(plan_thoughts(&m, 13, 100_000), [(6, 20_012)], "not the earlier task's");
        assert_eq!(plan_thoughts(&m, 13, 8000), [(6, 8000)], "its end, when it doesn't fit");
        assert_eq!(plan_thoughts(&m, 13, 3000), [], "too little room for a useful part");
        assert_eq!(plan_thoughts(&m, 7, 100_000), [(6, 20_012)]);
        assert_eq!(plan_thoughts(&m, 3, 100_000), [(1, 50_010)], "the task in progress at that point");
        assert_eq!(plan_thoughts(&m, 0, 100_000), []);
        // Thoughts of about the same size: none stands out.
        let even: Vec<ChatMessage> = std::iter::once(ChatMessage::user("t"))
            .chain((0..4).map(|_| thought(9000)))
            .collect();
        assert_eq!(plan_thoughts(&even, 5, 100_000), []);
        // A second one that stands out comes along only whole.
        let mut two = m.clone();
        two[11] = tagged("PLAN2", 10_000);
        assert_eq!(plan_thoughts(&two, 13, 100_000), [(6, 20_012), (11, 10_014)]);
        assert_eq!(plan_thoughts(&two, 13, 25_000), [(6, 20_012)]);
        assert_eq!(plan_thoughts(&two, 13, 15_000), [(6, 15_000)]);
    }

    #[test]
    fn the_plan_thought_is_still_sent_past_the_clearing_point() {
        let m = task_with_plan();
        let view = View { clear_before: 11, plan_chars: 8000, ..Default::default() };
        let ctx = build_context(&m, &view);
        let r = |i: usize| ctx[i].reasoning_content.clone().unwrap_or_default();
        assert!(r(6).starts_with("[... the first 12012 characters of this thought are left out to save space]\nrrr"), "{}", &r(6)[..120]);
        assert!(r(6).ends_with("END-PLAN"));
        assert_eq!(r(6).chars().count() - r(6).lines().next().unwrap().chars().count() - 1, 8000);
        assert!(r(1).is_empty() && r(4).is_empty() && r(9).is_empty(), "other old thinking dropped");
        assert_eq!(r(11), m[11].reasoning_content.clone().unwrap(), "after the point: all of it");
        // Without a budget (or before any point) nothing changes.
        let none = build_context(&m, &View { clear_before: 11, ..Default::default() });
        assert!(none[6].reasoning_content.is_none());
        // A compaction carries its plan text after the summary.
        let mut c = compaction(3, "SUMMARY");
        c.plan = Some("PLAN-TEXT".into());
        let p = summary_preamble(&c);
        assert!(p.contains("<your-thinking>") && p.contains("PLAN-TEXT"), "{p}");
        assert!(!summary_preamble(&compaction(3, "SUMMARY")).contains("<your-thinking>"));
    }

    #[test]
    fn transcript_has_the_thinking_newest_first_with_each_thoughts_end() {
        let step = |i: usize| ChatMessage {
            content: Some(format!("did {i}")),
            reasoning_content: Some(format!("{}PLAN{i}", "r".repeat(3000))),
            ..thought(0)
        };
        let mut m = vec![ChatMessage::user("task")];
        m.extend((0..8).map(step));
        let t = transcript(&m, None, 200_000);
        assert!(t.contains("ASSISTANT (thinking): rrr"), "{t}");
        assert!(t.contains("PLAN0") && t.contains("PLAN7") && !t.contains("left out"));
        // Thinking may take a quarter (16,000 characters), each thought a 20th
        // (3,200, all of these 3,005): the five newest whole, the end of the one
        // before, none of the oldest.
        let t = transcript(&m, None, 64_000);
        assert!((3..8).all(|i| t.contains(&format!("rrrPLAN{i}"))), "{t}");
        assert!(t.contains("[... 2030 earlier characters of this thought left out] rrr"), "{t}");
        assert!(t.contains("rrrPLAN2"), "{t}");
        assert!(!t.contains("PLAN1") && !t.contains("PLAN0"), "{t}");
        assert!(t.contains("did 0"), "the steps themselves stay");
        // A smaller transcript keeps less of each thought: the end.
        let t = transcript(&m, None, 20_000);
        assert!(t.contains("[... 2005 earlier characters of this thought left out] rrr"), "{t}");
        assert!(t.contains("rrrPLAN7"), "{t}");
        // A cut-off reply's thinking isn't in it.
        let mut cut = m.clone();
        cut[8].kind = Some(client::CUT_OFF.into());
        assert!(!transcript(&cut, None, 200_000).contains("PLAN7"));
    }

    #[test]
    fn split_ignores_thinking_the_kept_part_loses() {
        let mut m = vec![ChatMessage::user("go")];
        for i in 0..6 {
            m.push(ChatMessage {
                role: "assistant".into(),
                content: Some(format!("step {i}")),
                reasoning_content: Some("r".repeat(5000)),
                ..Default::default()
            });
            m.push(ChatMessage::tool(format!("t{i}"), "o".repeat(300)));
        }
        // Without their thinking, the last three steps take ~1k characters.
        assert_eq!(split_point(&m, 0, 1200), Some(7));
    }

    #[test]
    fn split_prefers_user_boundary() {
        let m = convo();
        assert_eq!(split_point(&m, 0, 4000), Some(4));
    }

    #[test]
    fn split_inside_long_turn() {
        let m = convo();
        // Tail from the second user message is ~3.3k chars; only the last step fits in 1000.
        assert_eq!(split_point(&m, 0, 1000), Some(7));
        // Nothing left to drop after the last step.
        assert_eq!(split_point(&m, 7, 1000), None);
    }

    #[test]
    fn context_starts_with_user_and_trims_old_tools() {
        let mut m = convo();
        for i in 0..8 {
            m.push(call(&format!("t{i}"), "Bash", r#"{"command":"make"}"#));
            m.push(ChatMessage::tool(format!("t{i}"), "w".repeat(3000)));
        }
        let c = compaction(5, "S");
        let ctx = build_context(
            &m,
            &View {
                compaction: Some(&c),
                trim: true,
                ..Default::default()
            },
        );
        assert_eq!(ctx[0].role, "user", "synthetic user turn inserted");
        let tools: Vec<&ChatMessage> = ctx.iter().filter(|m| m.role == "tool").collect();
        let shortened = tools
            .iter()
            .filter(|t| t.content.as_ref().unwrap().contains("History(message="))
            .count();
        // 10 tool results; the 3 newest are kept, of the 7 older ones 6 are long.
        assert_eq!(tools.len(), 10);
        assert_eq!(shortened, 6);
        assert!(
            tools.last().unwrap().content.as_ref().unwrap().len() == 3000,
            "recent results untouched"
        );
        // Without trimming nothing changes.
        assert_eq!(build_context(&m, &View::default()), m);
    }

    #[test]
    fn summary_opens_the_first_user_turn() {
        let m = convo();
        // Kept part starts with a user message: the summary is merged into it.
        let user_at = m.iter().rposition(|x| x.role == "user").unwrap();
        let mut c = compaction(user_at, "Code word is PELICAN-42.");
        c.ledger = "## User messages\n- LEDGER-LINE".into();
        let view = View {
            compaction: Some(&c),
            ..Default::default()
        };
        let ctx = build_context(&m, &view);
        assert_eq!(ctx.len(), m.len() - user_at, "no extra turn");
        let first = ctx[0].content.as_deref().unwrap();
        assert!(first.contains("PELICAN-42") && first.contains("LEDGER-LINE"));
        assert!(first.contains("History tool"));
        assert!(first.ends_with(m[user_at].content.as_deref().unwrap()));
        // Kept part starts mid-task: a user turn carrying the summary is inserted.
        let c = compaction(user_at + 1, "Code word is PELICAN-42.");
        let ctx = build_context(
            &m,
            &View {
                compaction: Some(&c),
                ..Default::default()
            },
        );
        assert_eq!(ctx[0].role, "user");
        assert!(ctx[0].content.as_deref().unwrap().contains("PELICAN-42"));
        assert_eq!(ctx.len(), m.len() - user_at);
    }

    #[test]
    fn bash_output_keeps_command_end_and_error_lines() {
        let mut out = String::from("Compiling foo v0.1\n");
        for i in 0..200 {
            out.push_str(&format!("   compiling dep{i}\n"));
            if i == 100 {
                out.push_str("error[E0308]: mismatched types in src/lib.rs:42\n");
            }
        }
        out.push_str("test result: FAILED. 3 passed; 1 failed\n");
        let args = serde_json::json!({"command": "cargo test"});
        let s = compress_tool_output("Bash", &args, &out, 17, false).unwrap();
        assert!(s.starts_with("Compiling foo"));
        assert!(s.contains("error[E0308]: mismatched types"), "{s}");
        assert!(s.trim_end().ends_with("1 failed"));
        assert!(s.contains("History(message=17)"));
        assert!(s.len() < 2000);
        assert_eq!(compress_tool_output("Bash", &args, "ok", 1, false), None);
    }

    #[test]
    fn old_reads_are_cleared_and_repeated_reads_superseded() {
        let args = serde_json::json!({"file_path": "src/a.rs"});
        let body: String = (1..300).map(|i| format!("{i}\tline {i}\n")).collect();
        let s = compress_tool_output("Read", &args, &body, 3, false).unwrap();
        assert!(
            s.contains("src/a.rs") && s.contains("299 lines") && s.contains("Read the file again")
        );
        // A small file read twice: the older read is cleared only when superseded.
        let small: String = (1..30).map(|i| format!("{i}\tline {i}\n")).collect();
        assert_eq!(compress_tool_output("Read", &args, &small, 3, false), None);
        assert!(
            compress_tool_output("Read", &args, &small, 3, true)
                .unwrap()
                .contains("read again later")
        );

        let m = vec![
            ChatMessage::user("look"),
            call("r1", "Read", r#"{"file_path":"src/a.rs"}"#),
            ChatMessage::tool("r1", small.clone()),
            call("r2", "Read", r#"{"file_path":"src/a.rs"}"#),
            ChatMessage::tool("r2", small.clone()),
        ];
        let trimmed = View {
            trim: true,
            ..Default::default()
        };
        let ctx = build_context(&m, &trimmed);
        assert!(
            ctx[2]
                .content
                .as_deref()
                .unwrap()
                .contains("read again later")
        );
        assert_eq!(ctx[4].content, Some(small.clone()), "latest read kept");
        // Untrimmed: duplicates stay (the prompt only changes once trimming starts).
        assert_eq!(build_context(&m, &View::default())[2].content, Some(small));
    }

    #[test]
    fn listings_keep_first_lines() {
        let out: String = (0..120).map(|i| format!("src/file{i}.rs\n")).collect();
        let s = compress_tool_output(
            "Glob",
            &serde_json::json!({"pattern":"**/*.rs"}),
            &out,
            9,
            false,
        )
        .unwrap();
        assert!(s.contains("src/file39.rs") && !s.contains("src/file40.rs"));
        assert!(s.contains("80 more lines"));
    }

    #[test]
    fn cleared_outputs_become_stubs() {
        let mut m = vec![ChatMessage::user("go")];
        for i in 0..6 {
            m.push(call(
                &format!("t{i}"),
                "Bash",
                &format!(r#"{{"command":"step {i}"}}"#),
            ));
            m.push(ChatMessage::tool(
                format!("t{i}"),
                format!("RESULT-{i}\n{}", "o".repeat(1500)),
            ));
        }
        let view = View::default();
        let at = next_clear_point(&m, &view).unwrap();
        assert_eq!(at, 8, "the 3 newest tool results stay");
        let cleared = View {
            clear_before: at,
            ..Default::default()
        };
        let ctx = build_context(&m, &cleared);
        let c2 = ctx[2].content.as_deref().unwrap();
        assert!(
            c2.contains("Bash step 0")
                && c2.contains("RESULT-0")
                && c2.contains("History(message=2)")
        );
        assert!(c2.len() < 300);
        assert!(ctx[8].content.as_deref().unwrap().len() > 1500);
        // Nothing more to clear once only the newest remain.
        assert_eq!(next_clear_point(&m, &cleared), None);
    }

    #[test]
    fn short_results_do_not_push_out_a_recent_read() {
        // The tetris session: Read a section, then a task list update, an edit
        // confirmation and two failed edits. The Read must stay in context.
        let body: String = (1..120).map(|i| format!("{i}\tline {i} of the game\n")).collect();
        let mut m = vec![
            ChatMessage::user("fix it"),
            call("r0", "Read", r#"{"file_path":"old.py"}"#),
            ChatMessage::tool("r0", body.clone()), // 2
            call("b0", "Bash", r#"{"command":"pytest"}"#),
            ChatMessage::tool("b0", "F".repeat(3000)), // 4
            call("r1", "Read", r#"{"file_path":"game.py","offset":544}"#),
            ChatMessage::tool("r1", body.clone()), // 6
        ];
        for (id, out) in [
            ("t", "Task list updated."),
            ("e1", "Edited game.py (1 replacement)"),
            ("e2", "old_string not found in game.py."),
            ("e3", "old_string not found in game.py."),
        ] {
            m.push(call(id, "Edit", r#"{"file_path":"game.py"}"#));
            m.push(ChatMessage::tool(id, out));
        }
        // Clearing keeps the three newest big outputs (2, 4, 6) and everything after.
        assert_eq!(next_clear_point(&m, &View::default()), None);
        m.push(call("b1", "Bash", r#"{"command":"pytest -x"}"#));
        m.push(ChatMessage::tool("b1", "E".repeat(3000)));
        let at = next_clear_point(&m, &View::default()).unwrap();
        assert_eq!(at, 4, "only the oldest big output is cleared");
        // Trimming keeps the same ones whole.
        let ctx = build_context(&m, &View { trim: true, ..Default::default() });
        assert!(ctx[2].content.as_deref().unwrap().contains("cleared from context"));
        assert_eq!(ctx[6].content.as_deref(), Some(body.as_str()), "recent Read kept");
        assert!(ctx[4].content.as_deref().unwrap().len() >= 3000);
    }

    #[test]
    fn summary_limits_follow_the_calibrated_ratio() {
        let n_ctx = 32_768;
        let budget = (n_ctx as f64 * 0.75) as u64 - 2_500;
        // Dense text (0.5 tokens per char, e.g. code or CJK) gets half the characters
        // that the 3.2 chars/token default would send, so the request still fits.
        let dense = summary_limits(n_ctx, 0.5);
        assert_eq!(dense.transcript_chars, (budget as f64 / 0.5) as usize);
        assert!(tokens_at(dense.transcript_chars, 0.5) <= budget);
        let default = summary_limits(n_ctx, default_ratio());
        assert!(dense.transcript_chars < default.transcript_chars);
        assert!(dense.summary_chars < default.summary_chars);
        // Generation is capped.
        assert_eq!(dense.max_tokens, 8_192);
        assert_eq!(summary_limits(8_192, 0.3).max_tokens, 2_048);
        assert_eq!(summary_limits(2_048, 0.3).max_tokens, 1_024);
    }

    #[test]
    fn calibration_is_clamped_and_needs_a_real_request() {
        assert_eq!(calibrate(100, 500), None);
        assert!((calibrate(2500, 10_000).unwrap() - 0.25).abs() < 1e-9);
        assert_eq!(calibrate(100_000, 10_000), Some(0.65));
    }

    #[test]
    fn trimming_decision_does_not_flip_flop() {
        // The decision is made on the untrimmed size, which doesn't shrink when
        // trimming makes the request smaller.
        let mut m = vec![ChatMessage::user("go")];
        for i in 0..10 {
            m.push(call(&format!("t{i}"), "Bash", r#"{"command":"make"}"#));
            m.push(ChatMessage::tool(format!("t{i}"), "q".repeat(3000)));
        }
        let size = |trim| {
            request_chars(
                &request_messages(
                    "SYS",
                    &m,
                    &View {
                        trim,
                        ..Default::default()
                    },
                ),
                0,
            )
        };
        let untrimmed = size(false);
        let trimmed = size(true);
        assert!(trimmed < untrimmed * 3 / 4);
        let n_ctx = (untrimmed as f64 * default_ratio() / 0.9) as u64; // 90% full
        let est = tokens_at(untrimmed, default_ratio());
        assert!(est as f64 > compact_at() * n_ctx as f64);
        // After a trimmed request the next decision still uses the untrimmed size.
        assert_eq!(tokens_at(size(false), default_ratio()), est);
    }

    #[test]
    fn summary_validation() {
        let good = "## Goal\nDo it.\n## Key facts\nx\n## Current state\ny\n## Next steps\nz";
        assert!(valid_summary(good, 10_000).is_ok());
        assert!(valid_summary("ok", 10_000).is_err());
        assert!(
            valid_summary(&"word ".repeat(100), 10_000).is_err(),
            "no sections"
        );
        assert!(valid_summary(good, 30).is_err(), "too long");
        assert_eq!(strip_thinking("<think>hmm</think>\n## Goal"), "\n## Goal");
    }

    #[test]
    fn context_info_splits_parts() {
        let m = convo();
        let c = compaction(4, "SUMMARY");
        let view = View {
            compaction: Some(&c),
            ..Default::default()
        };
        let all = request_messages("SYSTEM PROMPT", &m, &view);
        let info = context_info(&all, 1000, default_ratio(), &view);
        assert!(info.system > 300 && info.memory > 0 && info.tool_outputs > 900);
        let total = info.system + info.memory + info.conversation + info.tool_outputs;
        let real = tokens_at(request_chars(&all, 1000), default_ratio());
        assert!(total.abs_diff(real) <= 4, "{total} vs {real}");
    }

    #[test]
    fn transcript_fits_budget() {
        let mut m = convo();
        for i in 0..50 {
            m.push(assistant_call(&format!("t{i}")));
            m.push(ChatMessage::tool(format!("t{i}"), "w".repeat(4000)));
        }
        let t = transcript(&m, Some("earlier summary"), 20_000);
        assert!(t.len() <= 20_000 + 200, "len {}", t.len());
        assert!(t.contains("first task") && t.contains("earlier summary"));
    }

    #[test]
    fn detects_context_errors() {
        assert!(is_context_error(
            "llama-server returned 400: the request exceeds the available context size, try increasing it"
        ));
        assert!(!is_context_error("connection refused"));
    }

    #[test]
    fn rough_token_guess_follows_the_kind_of_text() {
        let english = "The parser reads one line at a time and keeps going. ".repeat(566);
        let hex = "0xce, 0x8f, 0x29, 0x9d, 0x11, ".repeat(1000);
        let japanese = "美少女万華鏡呪われし伝説の少女".repeat(2000);
        let per_char = |t: &str| rough_tokens(t) as f64 / t.chars().count() as f64;
        assert!((0.2..0.3).contains(&per_char(&english)), "{}", per_char(&english));
        assert!((0.35..0.5).contains(&per_char(&hex)), "{}", per_char(&hex));
        assert!(per_char(&japanese) >= 1.0);
        assert_eq!(chars_in_budget(1000, 500, 600), 1000, "fits: all kept");
        assert_eq!(chars_in_budget(1000, 2000, 500), 225);
        assert_eq!(output_budget(65536), 10922);
        assert_eq!(output_budget(2048), 1024, "a floor for tiny windows");
    }
}
