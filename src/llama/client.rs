//! Streaming client for llama-server's OpenAI-compatible chat completions endpoint.

use anyhow::{Result, anyhow, bail};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn function_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Attached images as `data:` URLs (user messages only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
    /// When the message was written (shown in the app; never sent to the model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<chrono::DateTime<chrono::Local>>,
    /// Set on messages the app wrote rather than the user: `task:<id>` for a
    /// background task notification, [`NOTE`] for a note from the app. On an
    /// assistant message, [`CUT_OFF`]: a reply that ran out of room, kept for the
    /// transcript but never sent to the model again. The field itself is not sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
}

/// `kind` of a note the app wrote to the model (e.g. after a cut-off reply).
pub const NOTE: &str = "note";
/// `kind` of the note that tells the model plan mode is on.
pub const PLAN_ON: &str = "note:plan-on";
/// `kind` of the note that tells the model plan mode is off.
pub const PLAN_OFF: &str = "note:plan-off";
/// `kind` of an assistant reply that was cut off at the end of the context window.
pub const CUT_OFF: &str = "cut-off";

impl ChatMessage {
    /// OpenAI wire format; messages with images use content parts.
    pub fn to_api(&self) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Some(obj) = v.as_object_mut() {
            obj.remove("images");
            obj.remove("time");
            obj.remove("kind");
            if !self.images.is_empty() {
                let mut parts: Vec<Value> = self
                    .images
                    .iter()
                    .map(|url| json!({"type": "image_url", "image_url": {"url": url}}))
                    .collect();
                if let Some(t) = self.content.as_deref().filter(|t| !t.is_empty()) {
                    parts.push(json!({"type": "text", "text": t}));
                }
                obj.insert("content".into(), Value::Array(parts));
            }
        }
        v
    }
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(text.into()),
            ..Default::default()
        }
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(text.into()),
            time: Some(chrono::Local::now()),
            ..Default::default()
        }
    }
    /// A background task ended (sent as a user turn so any chat template accepts it).
    pub fn task_notice(task_id: &str, text: impl Into<String>) -> Self {
        Self {
            kind: Some(format!("task:{task_id}")),
            ..Self::user(text)
        }
    }
    /// The task id if this is a background task notification.
    pub fn notice_task(&self) -> Option<&str> {
        self.kind.as_deref()?.strip_prefix("task:")
    }
    /// A note from the app to the model, sent as a user turn. `summary` is the
    /// line the transcript shows; `text` is what the model is told.
    pub fn note(summary: &str, text: &str) -> Self {
        Self::note_of(NOTE, summary, text)
    }
    /// A note of a particular kind (`note:…`, e.g. [`PLAN_ON`]).
    pub fn note_of(kind: &str, summary: &str, text: &str) -> Self {
        Self {
            kind: Some(kind.into()),
            ..Self::user(format!(
                "<app-note>\n<summary>{summary}</summary>\n{text}\n</app-note>"
            ))
        }
    }
    pub fn is_note(&self) -> bool {
        self.kind
            .as_deref()
            .is_some_and(|k| k == NOTE || k.starts_with("note:"))
    }
    /// A reply that was cut off: shown, but never sent to the model again.
    pub fn is_cut_off(&self) -> bool {
        self.kind.as_deref() == Some(CUT_OFF)
    }
    pub fn tool(id: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(text.into()),
            tool_call_id: Some(id.into()),
            time: Some(chrono::Local::now()),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Generation speed llama-server measured for this response (tokens/s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gen_tps: Option<f64>,
    /// Speculative decoding: tokens drafted and how many of them the model accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<(u64, u64)>,
}

impl Usage {
    pub fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            ..Default::default()
        }
    }

    /// This usage, with the speed figures of `prev` when this response had none
    /// (too short to measure, or not a generation at all).
    pub fn keep_speed(mut self, prev: Option<Usage>) -> Self {
        if self.gen_tps.is_none()
            && let Some(p) = prev
        {
            self.gen_tps = p.gen_tps;
            self.draft = self.draft.or(p.draft);
        }
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Content(String),
    Reasoning(String),
    /// A tool call started streaming (index, name).
    ToolCallStarted(usize, String),
}

/// Accumulates SSE chunks into a complete assistant message.
#[derive(Debug, Default)]
pub struct Accumulator {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

impl Accumulator {
    /// Apply one decoded `data:` chunk; returns events for the UI.
    pub fn apply(&mut self, chunk: &Value) -> Result<Vec<StreamEvent>> {
        if let Some(err) = chunk.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| err.to_string());
            bail!("server error: {msg}");
        }
        let mut events = Vec::new();
        if let Some(u) = chunk.get("usage").filter(|u| !u.is_null()) {
            let n = |k: &str| u.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
            let usage = self.usage.get_or_insert_default();
            usage.prompt_tokens = n("prompt_tokens");
            usage.completion_tokens = n("completion_tokens");
        }
        // llama-server's own measurements (sent with the last chunk).
        if let Some(t) = chunk.get("timings").filter(|t| t.is_object()) {
            let usage = self.usage.get_or_insert_default();
            // Too few tokens for a meaningful rate (e.g. a bare tool call).
            usage.gen_tps = t
                .get("predicted_per_second")
                .and_then(|x| x.as_f64())
                .filter(|_| t.get("predicted_n").and_then(|x| x.as_u64()).unwrap_or(0) >= 16);
            usage.draft = match (
                t.get("draft_n").and_then(|x| x.as_u64()),
                t.get("draft_n_accepted").and_then(|x| x.as_u64()),
            ) {
                (Some(d), Some(a)) if d > 0 => Some((d, a)),
                _ => None,
            };
        }
        let Some(choices) = chunk.get("choices").and_then(|c| c.as_array()) else {
            return Ok(events);
        };
        for choice in choices {
            if let Some(fr) = choice.get("finish_reason").and_then(|f| f.as_str()) {
                self.finish_reason = Some(fr.to_string());
            }
            let Some(delta) = choice.get("delta") else {
                continue;
            };
            if let Some(t) = delta.get("reasoning_content").and_then(|t| t.as_str())
                && !t.is_empty()
            {
                self.reasoning.push_str(t);
                events.push(StreamEvent::Reasoning(t.to_string()));
            }
            if let Some(t) = delta.get("content").and_then(|t| t.as_str())
                && !t.is_empty()
            {
                self.content.push_str(t);
                events.push(StreamEvent::Content(t.to_string()));
            }
            if let Some(calls) = delta.get("tool_calls").and_then(|t| t.as_array()) {
                for call in calls {
                    let index = match call.get("index").and_then(|i| i.as_u64()) {
                        Some(i) => i as usize,
                        // No index: a delta that starts a call (a new id, or a name
                        // when the last call has one) is a new call; others continue
                        // the last one.
                        None => {
                            let last = self.tool_calls.last();
                            let id = call.get("id").and_then(|x| x.as_str()).unwrap_or("");
                            let named = call
                                .pointer("/function/name")
                                .and_then(|x| x.as_str())
                                .is_some_and(|n| !n.is_empty());
                            let starts = match last {
                                None => true,
                                Some(l) => {
                                    (!id.is_empty() && !l.id.is_empty() && id != l.id)
                                        || (named && !l.function.name.is_empty())
                                }
                            };
                            if starts {
                                self.tool_calls.len()
                            } else {
                                self.tool_calls.len() - 1
                            }
                        }
                    };
                    while self.tool_calls.len() <= index {
                        self.tool_calls.push(ToolCall {
                            id: String::new(),
                            kind: "function".into(),
                            function: FunctionCall {
                                name: String::new(),
                                arguments: String::new(),
                            },
                        });
                    }
                    let tc = &mut self.tool_calls[index];
                    if let Some(id) = call.get("id").and_then(|x| x.as_str())
                        && !id.is_empty()
                    {
                        tc.id = id.to_string();
                    }
                    if let Some(f) = call.get("function") {
                        if let Some(name) = f.get("name").and_then(|x| x.as_str())
                            && !name.is_empty()
                        {
                            // Names come whole; a repeated one isn't appended again.
                            if tc.function.name.is_empty() {
                                tc.function.name = name.to_string();
                                events.push(StreamEvent::ToolCallStarted(index, name.to_string()));
                            }
                        }
                        if let Some(args) = f.get("arguments").and_then(|x| x.as_str()) {
                            tc.function.arguments.push_str(args);
                        }
                    }
                }
            }
        }
        Ok(events)
    }

    pub fn into_message(mut self) -> (ChatMessage, Option<Usage>, Option<String>) {
        for (i, tc) in self.tool_calls.iter_mut().enumerate() {
            if tc.id.is_empty() {
                tc.id = format!("call_{}_{i}", uuid::Uuid::new_v4().simple());
            }
            if tc.function.arguments.trim().is_empty() {
                tc.function.arguments = "{}".into();
            }
        }
        let tool_calls: Vec<ToolCall> = self
            .tool_calls
            .into_iter()
            .filter(|t| !t.function.name.is_empty())
            .collect();
        let msg = ChatMessage {
            role: "assistant".into(),
            content: (!self.content.is_empty()).then_some(self.content),
            reasoning_content: (!self.reasoning.is_empty()).then_some(self.reasoning),
            tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            tool_call_id: None,
            images: Vec::new(),
            time: Some(chrono::Local::now()),
            kind: None,
        };
        (msg, self.usage, self.finish_reason)
    }
}

/// The stream was cancelled; holds what the model had written so far.
#[derive(Debug)]
pub struct Interrupted(pub ChatMessage);

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Interrupted {}

/// Split an SSE byte buffer into complete `data:` payloads, leaving any partial line in `buf`.
/// Works on bytes so a multi-byte UTF-8 character split across network chunks is only decoded
/// once its line is complete; the consumed prefix is removed in one pass.
pub fn drain_sse_lines(buf: &mut Vec<u8>) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    while let Some(rel) = buf[start..].iter().position(|&b| b == b'\n') {
        let end = start + rel;
        let line = String::from_utf8_lossy(&buf[start..end]);
        let line = line.trim_end_matches('\r');
        if let Some(data) = line.strip_prefix("data:") {
            out.push(data.trim_start().to_string());
        } else if line.starts_with("error:") {
            out.push(line.to_string());
        }
        start = end + 1;
    }
    buf.drain(..start);
    out
}

pub struct ChatRequest<'a> {
    pub messages: &'a [ChatMessage],
    pub tools: &'a [Value],
    pub sampling: &'a crate::config::Sampling,
    /// Extra variables for the chat template (e.g. `reasoning_effort`).
    pub template_kwargs: Option<Value>,
    /// Most tokens the model may think before llama-server ends its thinking
    /// (with [`BUDGET_MESSAGE`]); `None` leaves thinking unlimited.
    pub reasoning_budget: Option<u32>,
}

/// What the model "says" when llama-server closes its thinking at the budget, so
/// the answer that follows starts from a decision to act.
pub const BUDGET_MESSAGE: &str = "\n\nI have thought about this long enough. Now I act: I take the next concrete step with a tool call, and write each file as soon as I know its content instead of drafting it here.\n";

/// Request body for llama-server's /v1/chat/completions.
pub fn request_body(req: &ChatRequest<'_>) -> Value {
    let mut body = json!({
        "model": "local",
        "messages": req.messages.iter().map(ChatMessage::to_api).collect::<Vec<_>>(),
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if !req.tools.is_empty() {
        body["tools"] = Value::Array(req.tools.to_vec());
        body["tool_choice"] = json!("auto");
        body["parallel_tool_calls"] = json!(true);
    }
    let s = req.sampling;
    let mut set = |k: &str, v: Option<Value>| {
        if let Some(v) = v {
            body[k] = v;
        }
    };
    set("temperature", s.temperature.map(|x| json!(x)));
    set("top_p", s.top_p.map(|x| json!(x)));
    set("top_k", s.top_k.map(|x| json!(x)));
    set("min_p", s.min_p.map(|x| json!(x)));
    set("repeat_penalty", s.repeat_penalty.map(|x| json!(x)));
    set("presence_penalty", s.presence_penalty.map(|x| json!(x)));
    set("max_tokens", s.max_tokens.map(|x| json!(x)));
    set("chat_template_kwargs", req.template_kwargs.clone());
    if let Some(b) = req.reasoning_budget {
        body["reasoning_budget_tokens"] = json!(b);
        body["reasoning_budget_message"] = json!(BUDGET_MESSAGE);
    }
    body
}

/// How many tokens `text` is for the loaded model, counted by llama-server
/// (`/tokenize`, which doesn't need the slot, so it answers while idle or busy).
pub async fn count_tokens(base_url: &str, text: &str) -> Result<usize> {
    let resp = reqwest::Client::new()
        .post(format!("{base_url}/tokenize"))
        .json(&json!({ "content": text }))
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .await?
        .error_for_status()?;
    let v: Value = resp.json().await?;
    v.get("tokens")
        .and_then(Value::as_array)
        .map(Vec::len)
        .ok_or_else(|| anyhow!("no tokens in llama-server's /tokenize reply"))
}

/// Stream one completion. `on_event` receives deltas; returns the full assistant message.
pub async fn stream_chat(
    base_url: &str,
    req: ChatRequest<'_>,
    cancel: &CancellationToken,
    on_event: impl FnMut(StreamEvent),
) -> Result<(ChatMessage, Option<Usage>, Option<String>)> {
    let body = request_body(&req);

    let client = reqwest::Client::new();
    let resp = tokio::select! {
        r = client.post(format!("{base_url}/v1/chat/completions")).json(&body).send() => r?,
        _ = cancel.cancelled() => bail!("cancelled"),
    };
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v.pointer("/error/message")
                    .and_then(|m| m.as_str())
                    .map(String::from)
            })
            .unwrap_or(text);
        bail!("llama-server returned {status}: {msg}");
    }

    read_sse(resp.bytes_stream(), cancel, on_event).await
}

/// Read an SSE body into the assistant message. A body that ends without `[DONE]` or a
/// `finish_reason` is an error: the reply (and any tool-call arguments) may be cut off.
async fn read_sse<S, B, E>(
    mut stream: S,
    cancel: &CancellationToken,
    mut on_event: impl FnMut(StreamEvent),
) -> Result<(ChatMessage, Option<Usage>, Option<String>)>
where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut buf: Vec<u8> = Vec::new();
    let mut acc = Accumulator::default();
    let mut done = false;
    while !done {
        let chunk = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => {
                return Err(anyhow::Error::new(Interrupted(acc.into_message().0)));
            }
        };
        let Some(chunk) = chunk else { break };
        let chunk = chunk.map_err(|e| anyhow!("stream error: {e}"))?;
        buf.extend_from_slice(chunk.as_ref());
        for data in drain_sse_lines(&mut buf) {
            if data == "[DONE]" {
                done = true;
                break;
            }
            if let Some(err) = data.strip_prefix("error:") {
                bail!("server error: {}", err.trim());
            }
            let v: Value = match serde_json::from_str(&data) {
                Ok(v) => v,
                Err(_) => continue,
            };
            for ev in acc.apply(&v)? {
                on_event(ev);
            }
        }
    }
    if !done && acc.finish_reason.is_none() {
        bail!("llama-server closed the stream before the reply finished");
    }
    Ok(acc.into_message())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_lines_handle_partial_chunks() {
        let mut buf = b"data: {\"a\":1}\n\ndata: {\"b\"".to_vec();
        let lines = drain_sse_lines(&mut buf);
        assert_eq!(lines, vec!["{\"a\":1}".to_string()]);
        assert_eq!(buf, b"data: {\"b\"");
        buf.extend_from_slice(b":2}\r\n");
        assert_eq!(drain_sse_lines(&mut buf), vec!["{\"b\":2}".to_string()]);
        assert!(buf.is_empty());
    }

    fn chunks(parts: Vec<Vec<u8>>) -> impl futures::Stream<Item = Result<Vec<u8>, String>> + Unpin {
        futures::stream::iter(parts.into_iter().map(Ok))
    }

    #[tokio::test]
    async fn multibyte_char_split_across_chunks_survives() {
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"olá ✓\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let bytes = body.as_bytes();
        // Split inside the 3-byte check mark.
        let cut = body.find('✓').unwrap() + 1;
        let parts = vec![bytes[..cut].to_vec(), bytes[cut..].to_vec()];
        let cancel = CancellationToken::new();
        let (msg, _, finish) = read_sse(chunks(parts), &cancel, |_| {}).await.unwrap();
        assert_eq!(msg.content.as_deref(), Some("olá ✓"));
        assert_eq!(finish.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn stream_that_ends_early_is_an_error() {
        let body = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"Bash\",\"arguments\":\"{\\\"command\\\": \\\"rm -rf bu\"}}]}}]}\n\n";
        let cancel = CancellationToken::new();
        let err = read_sse(chunks(vec![body.as_bytes().to_vec()]), &cancel, |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains("before the reply finished"), "{err}");

        // A finish_reason without [DONE] is still a complete reply.
        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n";
        let (msg, _, _) = read_sse(chunks(vec![body.as_bytes().to_vec()]), &cancel, |_| {})
            .await
            .unwrap();
        assert_eq!(msg.content.as_deref(), Some("hi"));
    }

    #[test]
    fn accumulates_content_reasoning_and_tool_calls() {
        let chunks = [
            json!({"choices":[{"delta":{"reasoning_content":"think"}}]}),
            json!({"choices":[{"delta":{"content":"Hel"}}]}),
            json!({"choices":[{"delta":{"content":"lo"}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"Read","arguments":"{\"file_"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"path\":\"a.rs\"}"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"LS","arguments":""}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5},
                "timings":{"predicted_n":40,"predicted_per_second":95.5,"draft_n":30,"draft_n_accepted":24}}),
        ];
        let mut acc = Accumulator::default();
        let mut events = Vec::new();
        for c in &chunks {
            events.extend(acc.apply(c).unwrap());
        }
        assert!(events.contains(&StreamEvent::ToolCallStarted(0, "Read".into())));
        let (msg, usage, finish) = acc.into_message();
        assert_eq!(msg.content.as_deref(), Some("Hello"));
        assert_eq!(msg.reasoning_content.as_deref(), Some("think"));
        let calls = msg.tool_calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.arguments, "{\"file_path\":\"a.rs\"}");
        assert_eq!(calls[1].function.arguments, "{}");
        let usage = usage.unwrap();
        assert_eq!(usage.prompt_tokens, 10);
        assert_eq!(usage.gen_tps, Some(95.5));
        assert_eq!(usage.draft, Some((30, 24)));
        assert_eq!(finish.as_deref(), Some("tool_calls"));
    }

    #[test]
    fn request_body_has_sampling_effort_and_images() {
        let sampling = crate::config::Sampling {
            temperature: Some(1.0),
            top_k: Some(0),
            ..Default::default()
        };
        let mut user = ChatMessage::user("what is this?");
        user.images.push("data:image/png;base64,AAAA".into());
        let msgs = [ChatMessage::system("s"), user];
        let body = request_body(&ChatRequest {
            messages: &msgs,
            tools: &[],
            sampling: &sampling,
            template_kwargs: Some(json!({"reasoning_effort": "low"})),
            reasoning_budget: None,
        });
        assert_eq!(body["temperature"], 1.0);
        assert_eq!(body["top_k"], 0);
        assert!(
            body.get("top_p").is_none() && body.get("max_tokens").is_none(),
            "unset = model default, no cap"
        );
        assert_eq!(body["chat_template_kwargs"]["reasoning_effort"], "low");
        assert_eq!(body["messages"][0]["content"], "s");
        let parts = body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts[0]["type"], "image_url");
        assert_eq!(parts[0]["image_url"]["url"], "data:image/png;base64,AAAA");
        assert_eq!(parts[1]["text"], "what is this?");
        assert!(body["messages"][1].get("images").is_none());
        assert!(body["messages"][1].get("time").is_none(), "timestamps stay local");
        assert!(body.get("reasoning_budget_tokens").is_none(), "no budget: unlimited");
    }

    #[test]
    fn reasoning_budget_goes_with_its_message() {
        let msgs = [ChatMessage::user("hi")];
        let body = request_body(&ChatRequest {
            messages: &msgs,
            tools: &[],
            sampling: &Default::default(),
            template_kwargs: None,
            reasoning_budget: Some(4096),
        });
        assert_eq!(body["reasoning_budget_tokens"], 4096);
        assert_eq!(body["reasoning_budget_message"], BUDGET_MESSAGE);
    }

    #[test]
    fn notes_and_cut_off_replies_are_marked() {
        let n = ChatMessage::note("Short line", "Long text for the model.");
        assert!(n.is_note() && n.role == "user" && n.notice_task().is_none());
        let c = n.content.as_deref().unwrap();
        assert!(c.contains("<summary>Short line</summary>") && c.contains("Long text for the model."));
        assert!(n.to_api().get("kind").is_none(), "the kind stays local");
        let p = ChatMessage::note_of(PLAN_ON, "Plan mode on", "Plan first.");
        assert!(p.is_note() && p.kind.as_deref() == Some(PLAN_ON));
        assert!(!ChatMessage::task_notice("t1", "done").is_note());
        let mut r = ChatMessage::default();
        assert!(!r.is_cut_off());
        r.kind = Some(CUT_OFF.into());
        assert!(r.is_cut_off());
    }

    #[test]
    fn error_chunk_fails() {
        let mut acc = Accumulator::default();
        assert!(acc.apply(&json!({"error":{"message":"ctx full"}})).is_err());
    }

    #[test]
    fn tool_calls_without_index_stay_apart() {
        let mut acc = Accumulator::default();
        let delta = |calls: serde_json::Value| serde_json::json!({"choices":[{"delta":{"tool_calls":calls}}]});
        acc.apply(&delta(serde_json::json!([{"id":"a","function":{"name":"Read","arguments":"{\"file_"}}]))).unwrap();
        acc.apply(&delta(serde_json::json!([{"function":{"arguments":"path\":\"x\"}"}}]))).unwrap();
        acc.apply(&delta(serde_json::json!([{"id":"b","function":{"name":"Read","arguments":"{}"}}]))).unwrap();
        // A server that repeats the name in a later delta.
        acc.apply(&delta(serde_json::json!([{"index":1,"function":{"name":"Read","arguments":""}}]))).unwrap();
        let (msg, _, _) = acc.into_message();
        let calls = msg.tool_calls.unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "Read");
        assert_eq!(calls[0].function.arguments, "{\"file_path\":\"x\"}");
        assert_eq!(calls[1].function.name, "Read");
        assert_eq!(calls[1].id, "b");
    }

    #[tokio::test]
    async fn cancelling_keeps_the_text_so_far() {
        let cancel = CancellationToken::new();
        let first = b"data: {\"choices\":[{\"delta\":{\"content\":\"Half an\"}}]}\n\n".to_vec();
        let c2 = cancel.clone();
        let stream = futures::stream::iter(vec![Ok::<_, String>(first)])
            .chain(futures::stream::once(async move {
                c2.cancel();
                std::future::pending::<Result<Vec<u8>, String>>().await
            }));
        let err = read_sse(Box::pin(stream), &cancel, |_| {}).await.unwrap_err();
        let Some(Interrupted(m)) = err.downcast_ref::<Interrupted>() else {
            panic!("{err}");
        };
        assert_eq!(m.content.as_deref(), Some("Half an"));
    }
}
