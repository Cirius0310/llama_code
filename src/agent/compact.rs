//! Context compaction: when a conversation nears the model's context window,
//! older turns are replaced by a model-written summary and the latest turns are
//! kept verbatim. The full history stays in the session for display; only what is
//! sent to the model changes.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::llama::client::{self, ChatMessage, ChatRequest};

/// Compact when the next request is estimated above this share of the window.
pub const COMPACT_AT: f64 = 0.80;
/// Shorten old tool outputs in the request above this share of the window.
pub const TRIM_AT: f64 = 0.60;
/// Tool results that are never shortened (the most recent ones).
const KEEP_RECENT_TOOL_RESULTS: usize = 3;
/// Old tool outputs are cut to this many characters when trimming.
const TRIMMED_TOOL_CHARS: usize = 1200;
/// Rough characters-per-token used for estimates (conservative for code).
pub const CHARS_PER_TOKEN: f64 = 3.2;

/// One compaction: messages before `at` are represented by `summary`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Compaction {
    pub at: usize,
    pub summary: String,
    /// Estimated context tokens before and after compacting.
    pub tokens_before: u64,
    pub tokens_after: u64,
    #[serde(default)]
    pub manual: bool,
}

pub fn estimate_tokens(chars: usize) -> u64 {
    (chars as f64 / CHARS_PER_TOKEN).ceil() as u64
}

/// Rough context cost of one image, in characters of text (about 1200 tokens).
const IMAGE_CHARS: usize = 3840;

fn message_chars(m: &ChatMessage) -> usize {
    m.images.len() * IMAGE_CHARS
        + m.content.as_ref().map_or(0, |c| c.len())
        + m.reasoning_content.as_ref().map_or(0, |c| c.len())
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

/// The system prompt, extended with the latest summary if there is one.
pub fn system_with_summary(system: &str, compaction: Option<&Compaction>) -> String {
    match compaction {
        Some(_) => format!(
            "{system}\n\n# Earlier conversation\nThe conversation grew too long for the context window, so its earlier part was replaced by a summary at the start of the conversation. That summary is your memory of it: rely on it, and continue the work from where it left off without repeating finished steps.\n"
        ),
        None => system.to_string(),
    }
}

/// The summary as the model sees it, at the top of the first user turn. Small
/// models pay far more attention to the conversation than to the system prompt.
fn summary_preamble(summary: &str) -> String {
    format!(
        "This session continues an earlier conversation that grew too long for the context window. \
Here is a summary of everything before this point; treat it as your own memory of the conversation, \
including anything the user told you.\n\n<summary>\n{}\n</summary>",
        summary.trim()
    )
}

/// Messages to send to the model (without the system prompt): everything from
/// `start` on, with old tool outputs shortened when `trim` is set. The compaction
/// summary, if any, opens the first user turn (a user turn is inserted when the
/// kept part doesn't start with one, so chat templates always see a user first).
pub fn build_context(
    messages: &[ChatMessage],
    start: usize,
    trim: bool,
    summary: Option<&str>,
) -> Vec<ChatMessage> {
    let start = start.min(messages.len());
    let mut out: Vec<ChatMessage> = messages[start..].to_vec();
    match (summary, out.first_mut()) {
        (Some(s), Some(first)) if first.role == "user" => {
            let text = first.content.take().unwrap_or_default();
            first.content = Some(format!(
                "{}\n\n---\n\n{text}",
                summary_preamble(s)
            ));
        }
        (Some(s), _) => out.insert(
            0,
            ChatMessage::user(format!(
                "{}\n\nContinue the task from where it left off.",
                summary_preamble(s)
            )),
        ),
        (None, Some(first)) if first.role != "user" => out.insert(
            0,
            ChatMessage::user("(Continuing the task from the summary above.)"),
        ),
        (None, _) => {}
    }
    if trim {
        let tool_idx: Vec<usize> = out
            .iter()
            .enumerate()
            .filter(|(_, m)| m.role == "tool")
            .map(|(i, _)| i)
            .collect();
        let keep_from = tool_idx.len().saturating_sub(KEEP_RECENT_TOOL_RESULTS);
        for &i in &tool_idx[..keep_from] {
            if !out[i].images.is_empty() {
                out[i].images.clear();
                if let Some(c) = out[i].content.as_mut() {
                    c.push_str("\n[image removed from context to save space; Read it again to look at it]");
                }
            }
            if let Some(c) = out[i].content.as_mut()
                && c.chars().count() > TRIMMED_TOOL_CHARS
            {
                let total = c.chars().count();
                let head: String = c.chars().take(TRIMMED_TOOL_CHARS).collect();
                *c = format!(
                    "{head}\n[... older output shortened to save context; {} more characters omitted]",
                    total - TRIMMED_TOOL_CHARS
                );
            }
        }
        // Reasoning from older turns is not needed to continue.
        let last_user = out.iter().rposition(|m| m.role == "user").unwrap_or(0);
        for m in out.iter_mut().take(last_user) {
            m.reasoning_content = None;
        }
    }
    out
}

/// Where the verbatim tail should start after compacting: the earliest turn
/// boundary after `start` whose tail fits in `keep_chars`. Prefers user-message
/// boundaries; falls back to the start of a later assistant step inside a long
/// turn. Returns `None` if nothing older than the latest step can be dropped.
pub fn split_point(messages: &[ChatMessage], start: usize, keep_chars: usize) -> Option<usize> {
    let n = messages.len();
    let suffix = |i: usize| messages_chars(&messages[i..]);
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

/// Plain-text transcript for the summarizer, fitted to `max_chars`.
pub fn transcript(messages: &[ChatMessage], previous: Option<&str>, max_chars: usize) -> String {
    let render = |tool_limit: usize, arg_limit: usize| {
        let mut s = String::new();
        if let Some(p) = previous {
            s.push_str("## Summary of the conversation before this part\n");
            s.push_str(p);
            s.push_str("\n\n## Conversation since then\n");
        }
        for m in messages {
            match m.role.as_str() {
                "user" => s.push_str(&format!("\nUSER: {}\n", m.content.as_deref().unwrap_or(""))),
                "assistant" => {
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
    for (tool_limit, arg_limit) in [
        (20_000, 2000),
        (4000, 1000),
        (1500, 600),
        (600, 300),
        (200, 150),
        (60, 80),
    ] {
        let s = render(tool_limit, arg_limit);
        if s.len() <= max_chars {
            return s;
        }
    }
    // Still too long: keep the start (the original request) and the most recent part.
    let s = render(60, 80);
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

const SUMMARY_INSTRUCTIONS: &str = "Write the summary with these sections (markdown headings):
1. **Goal** – what the user asked for, including their exact requirements and any later changes.
2. **User messages** – every user message, quoted or closely paraphrased, in order.
3. **Key facts** – technical details learned: project layout, commands that work, APIs, constraints, decisions made.
4. **Files** – each file read, created or edited, with its path and what matters about it (include short code snippets for important changes).
5. **Errors and fixes** – problems hit and how they were resolved.
6. **Current state** – what is done and verified, what is in progress right now.
7. **Next steps** – the remaining work, in order, starting with what the agent was doing at the end.
Rules:
- Tool outputs may be shortened in this transcript, but the assistant saw them in full. Treat results the assistant stated (values, findings, conclusions) as established facts; never claim something was not seen just because it is shortened here.
- Include every concrete value, number, name, path and result found so far — anything left out is lost for good.
Keep it under about 1200 words. Output only the summary.";

/// Ask the model for a summary of `messages` (optionally building on a previous one).
pub async fn summarize(
    base_url: &str,
    messages: &[ChatMessage],
    previous: Option<&str>,
    n_ctx: u64,
    template_kwargs: Option<serde_json::Value>,
    cancel: &CancellationToken,
) -> Result<String> {
    // Leave room for the instructions and a ~2k-token summary.
    let budget_tokens = (n_ctx as f64 * 0.75) as u64 - 2_500.min(n_ctx / 4);
    let max_chars = (budget_tokens as f64 * CHARS_PER_TOKEN) as usize;
    let text = transcript(messages, previous, max_chars.max(2_000));
    let req = vec![
        ChatMessage::system(SUMMARY_SYSTEM),
        ChatMessage::user(format!(
            "<conversation>\n{text}\n</conversation>\n\n{SUMMARY_INSTRUCTIONS}"
        )),
    ];
    let (msg, _, _) = client::stream_chat(
        base_url,
        ChatRequest {
            messages: &req,
            tools: &[],
            sampling: &crate::config::Sampling {
                temperature: Some(0.3),
                ..Default::default()
            },
            template_kwargs,
        },
        cancel,
        |_| {},
    )
    .await?;
    let summary = msg.content.unwrap_or_default().trim().to_string();
    if summary.len() < 40 {
        bail!("the model returned an empty summary");
    }
    Ok(summary)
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

    fn assistant_call(id: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![ToolCall {
                id: id.into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "Read".into(),
                    arguments: r#"{"file_path":"a.rs"}"#.into(),
                },
            }]),
            ..Default::default()
        }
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
            m.push(assistant_call(&format!("t{i}")));
            m.push(ChatMessage::tool(format!("t{i}"), "w".repeat(3000)));
        }
        let ctx = build_context(&m, 5, true, None);
        assert_eq!(ctx[0].role, "user", "synthetic user turn inserted");
        let tools: Vec<&ChatMessage> = ctx.iter().filter(|m| m.role == "tool").collect();
        let shortened = tools
            .iter()
            .filter(|t| t.content.as_ref().unwrap().contains("shortened"))
            .count();
        // 10 tool results; the 3 newest are kept, of the 7 older ones 6 are long.
        assert_eq!(tools.len(), 10);
        assert_eq!(shortened, 6);
        assert!(
            tools.last().unwrap().content.as_ref().unwrap().len() == 3000,
            "recent results untouched"
        );
        // Without trimming nothing changes.
        assert_eq!(build_context(&m, 0, false, None), m);
    }

    #[test]
    fn summary_opens_the_first_user_turn() {
        let m = convo();
        // Kept part starts with a user message: the summary is merged into it.
        let user_at = m.iter().rposition(|x| x.role == "user").unwrap();
        let ctx = build_context(&m, user_at, false, Some("Code word is PELICAN-42."));
        assert_eq!(ctx.len(), m.len() - user_at, "no extra turn");
        let first = ctx[0].content.as_deref().unwrap();
        assert!(first.contains("PELICAN-42"));
        assert!(first.ends_with(m[user_at].content.as_deref().unwrap()));
        // Kept part starts mid-task: a user turn carrying the summary is inserted.
        let ctx = build_context(&m, user_at + 1, false, Some("Code word is PELICAN-42."));
        assert_eq!(ctx[0].role, "user");
        assert!(ctx[0].content.as_deref().unwrap().contains("PELICAN-42"));
        assert_eq!(ctx.len(), m.len() - user_at);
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
}
