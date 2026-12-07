//! The History tool: search and read the session's full conversation, including
//! messages that were summarized, tool outputs that were shortened or cleared to
//! save context, and the model's thinking, which isn't sent again after a
//! compaction or a clearing point. It runs inside the agent loop, which owns the
//! messages.

use serde_json::Value;

use crate::llama::client::ChatMessage;
use crate::tools::ToolOutput;

const MAX_HITS: usize = 15;
const PAGE_CHARS: usize = 8000;
const SNIPPET_CHARS: usize = 200;

const THINKING_START: &str = "[your thinking]\n";
const THINKING_END: &str = "\n[end of your thinking]";

/// Searchable text of a message, and a label like `tool result (Bash)`. An
/// assistant message's thinking comes first, between [`THINKING_START`] and
/// [`THINKING_END`].
fn text_of(messages: &[ChatMessage], m: &ChatMessage) -> (String, String) {
    match m.role.as_str() {
        "assistant" => {
            let mut t = String::new();
            if let Some(r) = m.reasoning_content.as_deref().map(str::trim).filter(|r| !r.is_empty()) {
                t = format!("{THINKING_START}{r}{THINKING_END}");
            }
            if let Some(c) = m.content.as_deref().filter(|c| !c.trim().is_empty()) {
                if !t.is_empty() {
                    t.push('\n');
                }
                t.push_str(c);
            }
            for c in m.tool_calls.iter().flatten() {
                if !t.is_empty() {
                    t.push('\n');
                }
                t.push_str(&format!(
                    "[called {}({})]",
                    c.function.name, c.function.arguments
                ));
            }
            (t, "assistant".into())
        }
        "tool" => {
            let name = m
                .tool_call_id
                .as_deref()
                .and_then(|id| {
                    messages
                        .iter()
                        .flat_map(|x| x.tool_calls.iter().flatten())
                        .find(|c| c.id == id)
                })
                .map(|c| c.function.name.clone())
                .unwrap_or_else(|| "tool".into());
            (
                m.content.clone().unwrap_or_default(),
                format!("tool result ({name})"),
            )
        }
        role => (m.content.clone().unwrap_or_default(), role.to_string()),
    }
}

/// A one-line snippet of `text` around byte offset `at`.
fn snippet(text: &str, at: usize, len: usize) -> String {
    let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
    let line_end = text[at..].find('\n').map_or(text.len(), |i| at + i);
    let line = &text[line_start..line_end];
    let pos = at - line_start;
    let before: String = {
        let v: Vec<char> = line[..pos].chars().collect();
        v[v.len().saturating_sub(SNIPPET_CHARS / 3)..]
            .iter()
            .collect()
    };
    let rest: String = line[pos..]
        .chars()
        .take((SNIPPET_CHARS * 2 / 3).max(len))
        .collect();
    format!("{before}{rest}").trim().to_string()
}

fn search(messages: &[ChatMessage], query: &str) -> ToolOutput {
    // Literal match first, then the query as a regex. Both match the original text, so the
    // offsets are valid there (lowercasing can change byte lengths, e.g. `ẞ` → `ß`).
    let literal = regex::Regex::new(&format!("(?i){}", regex::escape(query))).ok();
    let re = regex::RegexBuilder::new(query)
        .case_insensitive(true)
        .build()
        .ok();
    let mut hits = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let (text, label) = text_of(messages, m);
        let found = [&literal, &re]
            .into_iter()
            .flatten()
            .find_map(|r| r.find(&text))
            .map(|f| (f.start(), f.len()));
        if let Some((at, len)) = found {
            let in_thinking = text.starts_with(THINKING_START)
                && text.find(THINKING_END).is_some_and(|end| at < end);
            let label = if in_thinking { format!("{label}, thinking") } else { label };
            hits.push(format!(
                "message {i} ({label}): {}",
                snippet(&text, at, len)
            ));
        }
    }
    if hits.is_empty() {
        return ToolOutput::ok(format!("No messages match \"{query}\"."));
    }
    let total = hits.len();
    let shown = &hits[total.saturating_sub(MAX_HITS)..];
    let mut out = format!(
        "{total} message(s) match \"{query}\"{}:\n",
        if total > MAX_HITS {
            format!(" (showing the latest {MAX_HITS})")
        } else {
            String::new()
        }
    );
    out.push_str(&shown.join("\n"));
    out.push_str("\nRead one in full with History(message=N).");
    ToolOutput::ok(out)
}

fn read(messages: &[ChatMessage], index: usize, offset: usize, limit: usize) -> ToolOutput {
    let Some(m) = messages.get(index) else {
        return ToolOutput::err(format!(
            "There is no message {index}; the conversation has messages 0 to {}.",
            messages.len().saturating_sub(1)
        ));
    };
    let (text, label) = text_of(messages, m);
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    if offset >= total && total > 0 {
        return ToolOutput::err(format!(
            "offset {offset} is past the end ({total} characters)"
        ));
    }
    let end = offset.saturating_add(limit).min(total);
    let page: String = chars[offset.min(total)..end].iter().collect();
    let mut out =
        format!("Message {index} ({label}), characters {offset}-{end} of {total}:\n{page}");
    if end < total {
        out.push_str(&format!(
            "\n[... more; continue with History(message={index}, offset={end})]"
        ));
    }
    ToolOutput::ok(out)
}

/// Run the History tool on the session's messages.
pub fn run(messages: &[ChatMessage], args: &Value) -> ToolOutput {
    let num = |k: &str| {
        args.get(k).and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
        })
    };
    if let Some(i) = num("message") {
        let offset = num("offset").unwrap_or(0) as usize;
        let limit = (num("limit").unwrap_or(PAGE_CHARS as u64) as usize).clamp(200, PAGE_CHARS);
        return read(messages, i as usize, offset, limit);
    }
    match args.get("query").and_then(Value::as_str).map(str::trim) {
        Some(q) if !q.is_empty() => search(messages, q),
        _ => ToolOutput::err(
            "Pass `query` to search the conversation, or `message` to read one message.",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::client::{FunctionCall, ToolCall};
    use serde_json::json;

    fn convo() -> Vec<ChatMessage> {
        vec![
            ChatMessage::user("Fix the build"),
            ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![ToolCall {
                    id: "b".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "Bash".into(),
                        arguments: r#"{"command":"cargo build"}"#.into(),
                    },
                }]),
                ..Default::default()
            },
            ChatMessage::tool(
                "b",
                format!(
                    "{}\nerror[E0425]: cannot find value `PELICAN` in this scope\n{}",
                    "a".repeat(9000),
                    "b".repeat(3000)
                ),
            ),
        ]
    }

    #[test]
    fn finds_text_in_old_tool_output() {
        let out = run(&convo(), &json!({"query": "cannot find VALUE"}));
        assert!(!out.is_error);
        assert!(
            out.content.contains("message 2 (tool result (Bash))"),
            "{}",
            out.content
        );
        assert!(out.content.contains("PELICAN"));
        assert!(out.content.len() < 600);
        // Regex fallback.
        let out = run(&convo(), &json!({"query": "E04\\d+"}));
        assert!(out.content.contains("message 2"));
        assert!(
            run(&convo(), &json!({"query": "nothing-like-this"}))
                .content
                .contains("No messages")
        );
    }

    #[test]
    fn search_survives_case_changes_that_change_byte_length() {
        // `ẞ` (3 bytes) lowercases to `ß` (2), `Ⱥ` (2) to `ⱥ` (3): same total length, but the
        // match offset in the lowercased text falls inside the second `ẞ` of the original.
        let m = vec![ChatMessage::user("ẞ Ⱥ ẞẞNeedle here ȺȺ")];
        let out = run(&m, &json!({"query": "needle"}));
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("ẞẞNeedle here"), "{}", out.content);
    }

    #[test]
    fn shows_and_finds_old_thinking() {
        let mut m = convo();
        m[1].reasoning_content = Some("The FALCON layout keeps the parser apart.".into());
        let out = run(&m, &json!({"query": "falcon"}));
        assert!(out.content.contains("message 1 (assistant, thinking)"), "{}", out.content);
        let out = run(&m, &json!({"query": "cargo build"}));
        assert!(out.content.contains("message 1 (assistant):"), "{}", out.content);
        let out = run(&m, &json!({"message": 1}));
        assert!(
            out.content.contains("[your thinking]\nThe FALCON layout keeps the parser apart.\n[end of your thinking]\n[called Bash"),
            "{}",
            out.content
        );
    }

    #[test]
    fn huge_offset_and_limit_do_not_overflow() {
        let m = convo();
        let out = read(&m, 2, 5, usize::MAX);
        assert!(!out.is_error);
        assert!(out.content.contains("PELICAN"));
    }

    #[test]
    fn reads_a_message_in_pages() {
        let m = convo();
        let p1 = run(&m, &json!({"message": 2}));
        assert!(p1.content.contains("characters 0-8000 of"));
        assert!(p1.content.contains("History(message=2, offset=8000)"));
        let p2 = run(&m, &json!({"message": "2", "offset": 8000}));
        assert!(p2.content.contains("PELICAN"));
        assert!(!p2.content.contains("continue with"));
        assert!(
            run(&m, &json!({"message": 1}))
                .content
                .contains("cargo build")
        );
        assert!(run(&m, &json!({"message": 9})).is_error);
        assert!(run(&m, &json!({})).is_error);
    }
}
