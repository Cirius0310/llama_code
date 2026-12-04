//! Short conversation titles written by the model.

use std::time::Duration;

use anyhow::{Result, bail};
use tokio_util::sync::CancellationToken;

use crate::llama::client::{self, ChatMessage, ChatRequest};

/// Give up on a title after this many model calls (trivial greetings don't count).
pub const MAX_ATTEMPTS: u8 = 3;

/// Longest title kept (in characters).
const MAX_CHARS: usize = 60;

const SYSTEM: &str = "You write short titles for conversations between a user and a coding assistant.";

const INSTRUCTIONS: &str = "Write a title for the conversation above.\n\
Rules:\n\
- 2 to 6 words that name the user's task or question, e.g. Fix login redirect bug or Explain Rust lifetimes\n\
- Plain text in sentence case: no quotes, no markdown, no period at the end\n\
- If the user has only said hello or made small talk, so there is no topic yet, reply with exactly NONE\n\
Reply with the title only.";

/// Words a message can consist of and still be just a greeting.
const SMALL_TALK: &[&str] = &[
    "hi", "hello", "hey", "heya", "hiya", "yo", "howdy", "sup", "hola", "greetings", "there",
    "thanks", "thank", "you", "thx", "ty", "ok", "okay", "cool", "nice", "great", "good",
    "morning", "afternoon", "evening", "how", "are", "r", "u", "doing", "is", "it", "going",
    "what's", "whats", "up", "test", "testing", "ping", "again", "everyone", "friend", "buddy",
];

/// Is this message only a greeting or small talk (nothing to name the conversation after)?
pub fn is_small_talk(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    words.len() <= 6 && words.iter().all(|w| SMALL_TALK.contains(&w.as_str()))
}

/// The conversation as plain text for the title prompt, or `None` while the user
/// has written nothing worth naming it after.
pub fn title_input(messages: &[ChatMessage]) -> Option<String> {
    let user_texts: Vec<&str> = messages
        .iter()
        .filter(|m| m.role == "user" && m.kind.is_none())
        .map(|m| m.content.as_deref().unwrap_or(""))
        .collect();
    let has_images = messages
        .iter()
        .any(|m| m.role == "user" && !m.images.is_empty());
    if !has_images && user_texts.iter().all(|t| is_small_talk(t)) {
        return None;
    }
    let mut out = String::new();
    for m in messages.iter().filter(|m| m.kind.is_none()) {
        let (who, limit) = match m.role.as_str() {
            "user" => ("User", 800),
            "assistant" => ("Assistant", 400),
            _ => continue,
        };
        let mut text = m.content.as_deref().unwrap_or("").trim().to_string();
        if m.role == "user" && !m.images.is_empty() {
            text = format!("[{} image(s)] {text}", m.images.len());
        }
        if text.is_empty() {
            continue;
        }
        let cut: String = text.chars().take(limit).collect();
        let ellipsis = if cut.len() < text.len() { "…" } else { "" };
        out.push_str(&format!("{who}: {cut}{ellipsis}\n\n"));
        if out.len() > 3_000 {
            break;
        }
    }
    Some(out.trim_end().to_string())
}

/// Turn the model's reply into a title; `None` if it declined (NONE) or gave nothing usable.
pub fn clean_title(reply: &str) -> Option<String> {
    // Thinking the server didn't split off.
    let mut text = reply.to_string();
    while let (Some(a), Some(b)) = (text.find("<think>"), text.find("</think>")) {
        if b < a {
            break;
        }
        text.replace_range(a..b + "</think>".len(), "");
    }
    if let Some(b) = text.find("</think>") {
        text.replace_range(..b + "</think>".len(), "");
    }
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut t = line.trim_start_matches(['#', '>', '-', '*', ' ']).to_string();
    // "Title: …" / "**Title:** …"
    let lower = t.to_lowercase();
    for prefix in ["title:", "**title:**", "**title**:", "conversation title:"] {
        if lower.starts_with(prefix) {
            t = t.get(prefix.len()..).unwrap_or("").to_string();
            break;
        }
    }
    let wrap: &[char] = &[
        '"', '\'', '`', '*', '_', '“', '”', '‘', '’', '«', '»', ' ', '.', '!', '?', ':', ';', ',',
    ];
    let t = t.trim_matches(wrap);
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.is_empty() || t.trim_matches('.').eq_ignore_ascii_case("none") {
        return None;
    }
    let mut out = String::new();
    for w in t.split(' ') {
        if out.chars().count() + w.chars().count() + 1 > MAX_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(w);
    }
    if out.is_empty() {
        out = t.chars().take(MAX_CHARS).collect();
    }
    let out = out.trim_end_matches([',', ':', ';', '-', ' ']);
    let mut chars = out.chars();
    let first = chars.next()?;
    Some(first.to_uppercase().chain(chars).collect())
}

/// Ask the model for a title, and what that cost (OpenRouter). No title = not
/// enough to go on yet (try again later).
pub async fn generate(
    endpoint: &client::Endpoint,
    messages: &[ChatMessage],
    cancel: &CancellationToken,
) -> Result<(Option<String>, f64)> {
    let Some(text) = title_input(messages) else {
        return Ok((None, 0.0));
    };
    let req = vec![
        ChatMessage::system(SYSTEM),
        ChatMessage::user(format!(
            "<conversation>\n{text}\n</conversation>\n\n{INSTRUCTIONS}"
        )),
    ];
    // An OpenRouter model that always thinks (its least effort isn't "none")
    // spends part of the cap on that. (A local template's least is "off" or "none".)
    let thinks_anyway = endpoint.least_effort.as_deref().is_some_and(|e| e != "none" && e != "off");
    let sampling = crate::config::Sampling {
        temperature: Some(0.3),
        max_tokens: Some(if thinks_anyway { 2048 } else { 256 }),
        ..Default::default()
    };
    let call = client::stream_chat(
        endpoint,
        ChatRequest {
            messages: &req,
            tools: &[],
            sampling: &sampling,
            thinking: client::Thinking::Least,
            // A template that thinks anyway stops in time to leave room for the
            // title in the token cap.
            reasoning_budget: Some(128),
        },
        cancel,
        |_| {},
    );
    let (msg, usage, _) = match tokio::time::timeout(Duration::from_secs(90), call).await {
        Ok(r) => r?,
        Err(_) => bail!("timed out"),
    };
    let cost = usage.and_then(|u| u.cost).unwrap_or(0.0);
    Ok((clean_title(msg.content.as_deref().unwrap_or("")), cost))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_model_replies() {
        let c = |s: &str| clean_title(s);
        assert_eq!(c("Fix login redirect bug").as_deref(), Some("Fix login redirect bug"));
        assert_eq!(c("\"Python prime checker.\"").as_deref(), Some("Python prime checker"));
        assert_eq!(c("**Title:** Rust lifetimes explained").as_deref(), Some("Rust lifetimes explained"));
        assert_eq!(c("Title: “Parse CSV files”\nThis title…").as_deref(), Some("Parse CSV files"));
        assert_eq!(c("# setup   docker  compose").as_deref(), Some("Setup docker compose"));
        assert_eq!(c("<think>hmm</think>\n\nSort a list in Go").as_deref(), Some("Sort a list in Go"));
        assert_eq!(c("long thought</think>Add dark mode").as_deref(), Some("Add dark mode"));
        assert_eq!(c("NONE"), None);
        assert_eq!(c("None."), None);
        assert_eq!(c("  \n "), None);
        let long = c("Write a very long title that goes on and on about many different things in the code").unwrap();
        assert!(long.chars().count() <= MAX_CHARS, "{long}");
        assert!(long.starts_with("Write a very long title"));
        assert!(!long.ends_with(' '));
    }

    #[test]
    fn small_talk_is_skipped() {
        for t in ["Hello!", "hi there", "Hey, how are you?", "thanks :)", "good morning", "ok"] {
            assert!(is_small_talk(t), "{t}");
        }
        for t in ["Hello, fix the tests", "Why does calc.py subtract?", "hi, write a prime checker"] {
            assert!(!is_small_talk(t), "{t}");
        }
    }

    #[test]
    fn input_waits_for_a_topic() {
        let mut msgs = vec![ChatMessage::user("Hello!"), assistant("Hi! How can I help?")];
        assert_eq!(title_input(&msgs), None);
        msgs.push(ChatMessage::task_notice("t1", "task finished"));
        assert_eq!(title_input(&msgs), None, "app notices aren't the user's topic");
        msgs.push(ChatMessage::user("Write a prime number checker in Python"));
        let text = title_input(&msgs).unwrap();
        assert!(text.starts_with("User: Hello!\n\nAssistant: Hi!"), "{text}");
        assert!(text.ends_with("User: Write a prime number checker in Python"), "{text}");
        assert!(!text.contains("task finished"));

        let mut img = ChatMessage::user("");
        img.images.push("data:image/png;base64,AAAA".into());
        assert_eq!(title_input(&[img]).as_deref(), Some("User: [1 image(s)]"));
    }

    fn assistant(text: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            content: Some(text.into()),
            ..Default::default()
        }
    }
}
