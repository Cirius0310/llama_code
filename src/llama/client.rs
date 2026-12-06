//! Streaming client for OpenAI-style chat completions: the app's own llama-server,
//! or OpenRouter ([`Api`]). The two differ in the request's extra fields and in how
//! thinking comes and goes back; the agent loop doesn't see the difference.

use anyhow::{Result, anyhow, bail};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

/// Which kind of server a request goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Api {
    /// llama-server, started by the app (or `LLAMA_CODE_SERVER_URL`).
    #[default]
    Llama,
    /// OpenRouter's chat completions API (`crate::openrouter`).
    OpenRouter,
    /// The app's Strata server (`crate::strata::server`): llama-server's API, with
    /// effort and thinking budget as Strata names them.
    Strata,
}

/// Where requests go, and as which model.
#[derive(Clone, PartialEq, Default)]
pub struct Endpoint {
    pub api: Api,
    /// llama-server: `http://127.0.0.1:<port>`; OpenRouter: `https://openrouter.ai/api/v1`.
    pub base_url: String,
    /// Model id sent with each request (llama-server serves one model: "local").
    pub model: String,
    /// Bearer token (OpenRouter's API key).
    pub key: Option<String>,
    /// The effort that thinks least ([`Thinking::Least`]). OpenRouter: the level to
    /// send, `None` when the model doesn't think (send none). llama-server: the
    /// template's own "thinking off" level (Qwen4's `off`), sent like a chosen effort
    /// ([`effort_kwargs`]: `off` is `enable_thinking: false` alone), since such a
    /// template refuses `enable_thinking: false` beside another effort, and
    /// `reasoning_effort: "off"` beside the `enable_thinking: true` llama-server passes
    /// by default; `None` sends both `enable_thinking: false` and
    /// `reasoning_effort: "low"`.
    pub least_effort: Option<String>,
}

impl std::fmt::Debug for Endpoint {
    // Without the key, which must not end up in logs.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Endpoint")
            .field("api", &self.api)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("key", &self.key.as_ref().map(|_| "…"))
            .field("least_effort", &self.least_effort)
            .finish()
    }
}

impl Endpoint {
    /// The app's llama-server at `base_url`.
    pub fn llama(base_url: impl Into<String>) -> Self {
        Self {
            api: Api::Llama,
            base_url: base_url.into(),
            model: "local".into(),
            ..Default::default()
        }
    }

    /// The app's Strata server at `base_url`, serving the installed model `id`.
    pub fn strata(base_url: impl Into<String>, id: impl Into<String>) -> Self {
        Self {
            api: Api::Strata,
            base_url: base_url.into(),
            model: id.into(),
            ..Default::default()
        }
    }

    fn chat_url(&self) -> String {
        match self.api {
            Api::Llama | Api::Strata => format!("{}/v1/chat/completions", self.base_url),
            Api::OpenRouter => format!("{}/chat/completions", self.base_url),
        }
    }

    /// The server's name in error messages.
    pub fn server_name(&self) -> &'static str {
        match self.api {
            Api::Llama => "llama-server",
            Api::OpenRouter => "OpenRouter",
            Api::Strata => "Strata",
        }
    }

    fn post(&self, client: &reqwest::Client, url: String) -> reqwest::RequestBuilder {
        let req = client.post(url);
        match &self.key {
            Some(k) => req.bearer_auth(k),
            None => req,
        }
    }
}

/// Where a run sends its requests, and what is known about the model there.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub endpoint: Endpoint,
    /// Context window in tokens (`None`: llama-server didn't say).
    pub n_ctx: Option<u64>,
    /// The model accepts images.
    pub vision: bool,
    /// The model's name for the UI and the system prompt.
    pub name: String,
}

/// How much the model should think in a request.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Thinking {
    /// The model's own default.
    #[default]
    Default,
    /// An effort level offered for the model (e.g. "low", "high"; "on"/"off" for
    /// templates that only switch thinking).
    Effort(String),
    /// As little as the model allows (session titles).
    Least,
}

impl Thinking {
    /// The chosen level, or the model's default when none was chosen.
    pub fn of(effort: Option<&str>) -> Self {
        effort.map_or(Thinking::Default, |e| Thinking::Effort(e.to_string()))
    }
}

/// Chat-template arguments for an effort level: `on`/`off` drive Qwen-style
/// `enable_thinking`, anything else is passed as `reasoning_effort`.
pub fn effort_kwargs(effort: Option<&str>) -> Option<Value> {
    effort.map(|e| match e {
        "on" => json!({ "enable_thinking": true }),
        "off" => json!({ "enable_thinking": false }),
        e => json!({ "reasoning_effort": e }),
    })
}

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
    /// OpenRouter's structured thinking (text, summaries, encrypted blocks with
    /// signatures), sent back unchanged so the model keeps its thinking across
    /// tool calls. Only OpenRouter replies have it; `reasoning_content` holds the
    /// readable part for the transcript.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_details: Option<Vec<Value>>,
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
    /// OpenAI wire format for `api`; messages with images use content parts.
    /// Thinking goes back only to the kind of server that wrote it: llama-server
    /// gets `reasoning_content` of its own replies, OpenRouter the
    /// `reasoning_details` of its own.
    pub fn to_api(&self, api: Api) -> Value {
        let mut v = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Some(obj) = v.as_object_mut() {
            obj.remove("images");
            obj.remove("time");
            obj.remove("kind");
            let from_openrouter = self.reasoning_details.is_some();
            match api {
                Api::Llama | Api::Strata => {
                    obj.remove("reasoning_details");
                    if from_openrouter {
                        obj.remove("reasoning_content");
                    }
                }
                Api::OpenRouter => {
                    obj.remove("reasoning_content");
                }
            }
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
    /// Leave the thinking out (old turns, see `compact::request_messages`).
    pub fn drop_thinking(&mut self) {
        self.reasoning_content = None;
        self.reasoning_details = None;
    }
    /// Characters of thinking sent with this message (see [`to_api`](Self::to_api)).
    pub fn thinking_chars(&self) -> usize {
        match &self.reasoning_details {
            Some(d) => d.iter().map(|d| d.to_string().len()).sum(),
            None => self.reasoning_content.as_ref().map_or(0, |r| r.len()),
        }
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
    /// What the request cost in OpenRouter credits (US dollars).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// Prompt tokens the provider read from its cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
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
    /// OpenRouter's `reasoning_details`, put back together from their pieces.
    pub reasoning_details: Vec<Value>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

/// The readable text of one `reasoning_details` entry (or piece of one).
fn detail_text(d: &Value) -> Option<String> {
    let field = match d.get("type").and_then(Value::as_str)? {
        "reasoning.text" => "text",
        "reasoning.summary" => "summary",
        _ => return None,
    };
    d.get(field).and_then(Value::as_str).map(String::from)
}

/// Add a streamed piece of a `reasoning_details` entry: pieces of one entry share
/// its `index` (and type); their text, summary or encrypted data is joined, and
/// other fields (signature, id, format) are taken as they come.
fn merge_detail(list: &mut Vec<Value>, piece: &Value) {
    let Some(p) = piece.as_object() else { return };
    let kind = p.get("type").and_then(Value::as_str);
    let same = |e: &Value| {
        e.get("index") == p.get("index")
            && kind.is_none_or(|k| e.get("type").and_then(Value::as_str) == Some(k))
    };
    let at = match p.get("index") {
        Some(_) => list.iter().position(same),
        // No index: a piece of the last entry if it is of the same kind.
        None => list.last().filter(|e| same(e)).map(|_| list.len() - 1),
    };
    let Some(entry) = at.and_then(|i| list[i].as_object_mut()) else {
        list.push(piece.clone());
        return;
    };
    for (k, v) in p {
        match (entry.get_mut(k), v) {
            (Some(Value::String(old)), Value::String(more))
                if matches!(k.as_str(), "text" | "summary" | "data") =>
            {
                old.push_str(more)
            }
            (_, Value::Null) => {}
            _ => {
                entry.insert(k.clone(), v.clone());
            }
        }
    }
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
            // OpenRouter's accounting.
            usage.cost = u.get("cost").and_then(Value::as_f64);
            usage.cached_tokens = u
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64);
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
            // llama-server: `reasoning_content`; OpenRouter: `reasoning`, and the
            // structured `reasoning_details` (the readable part shown from them
            // when no plain text came with it).
            let plain = ["reasoning_content", "reasoning"]
                .into_iter()
                .find_map(|k| delta.get(k).and_then(Value::as_str));
            let details = delta.get("reasoning_details").and_then(Value::as_array);
            let shown = match (plain, details) {
                (Some(t), _) => t.to_string(),
                (None, Some(d)) => d.iter().filter_map(detail_text).collect(),
                (None, None) => String::new(),
            };
            for d in details.into_iter().flatten() {
                merge_detail(&mut self.reasoning_details, d);
            }
            if !shown.is_empty() {
                self.reasoning.push_str(&shown);
                events.push(StreamEvent::Reasoning(shown));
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
            reasoning_details: (!self.reasoning_details.is_empty()).then_some(self.reasoning_details),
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
    pub thinking: Thinking,
    /// Most tokens the model may think before llama-server ends its thinking
    /// (with [`BUDGET_MESSAGE`]); `None` leaves thinking unlimited. llama-server
    /// only: OpenRouter's models have their own limits per effort.
    pub reasoning_budget: Option<u32>,
}

/// What the model "says" when llama-server closes its thinking at the budget, so
/// the answer that follows starts from a decision to act.
pub const BUDGET_MESSAGE: &str = "\n\nI have thought about this long enough. Now I act: I take the next concrete step with a tool call, and write each file as soon as I know its content instead of drafting it here.\n";

/// Request body for the chat completions endpoint of `to`.
pub fn request_body(to: &Endpoint, req: &ChatRequest<'_>) -> Value {
    let mut body = json!({
        "model": to.model,
        "messages": req.messages.iter().map(|m| m.to_api(to.api)).collect::<Vec<_>>(),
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
    set("presence_penalty", s.presence_penalty.map(|x| json!(x)));
    set("max_tokens", s.max_tokens.map(|x| json!(x)));
    match to.api {
        Api::Llama => {
            set("repeat_penalty", s.repeat_penalty.map(|x| json!(x)));
            set(
                "chat_template_kwargs",
                match &req.thinking {
                    Thinking::Default => None,
                    Thinking::Effort(e) => effort_kwargs(Some(e)),
                    Thinking::Least => match &to.least_effort {
                        Some(e) => effort_kwargs(Some(e)),
                        // Qwen-style templates read `enable_thinking`, gpt-oss-style
                        // ones `reasoning_effort`; each ignores the other.
                        None => Some(json!({
                            "enable_thinking": false,
                            "reasoning_effort": "low",
                        })),
                    },
                },
            );
            if let Some(b) = req.reasoning_budget {
                body["reasoning_budget_tokens"] = json!(b);
                body["reasoning_budget_message"] = json!(BUDGET_MESSAGE);
            }
        }
        Api::Strata => {
            set("repeat_penalty", s.repeat_penalty.map(|x| json!(x)));
            // Strata's names for the levels (none, low, medium, high; Inkling-2-Mini
            // has minimal, xhigh and max too), at the top of the request.
            set(
                "reasoning_effort",
                match &req.thinking {
                    Thinking::Default => None,
                    Thinking::Effort(e) => Some(json!(e)),
                    Thinking::Least => Some(json!("none")),
                },
            );
            // Strata ends the thinking with its own short wrap-up line.
            if let Some(b) = req.reasoning_budget {
                body["reasoning_budget_tokens"] = json!(b);
            }
        }
        Api::OpenRouter => {
            set("repetition_penalty", s.repeat_penalty.map(|x| json!(x)));
            set(
                "reasoning",
                match &req.thinking {
                    Thinking::Default => None,
                    Thinking::Effort(e) => Some(match e.as_str() {
                        "on" => json!({ "enabled": true }),
                        "off" => json!({ "effort": "none" }),
                        e => json!({ "effort": e }),
                    }),
                    Thinking::Least => to.least_effort.as_ref().map(|e| json!({ "effort": e })),
                },
            );
            // Anthropic's models cache only when asked: the conversation so far is
            // read again at a tenth of the price on the next step.
            if to.model.starts_with("anthropic/") {
                body["cache_control"] = json!({ "type": "ephemeral" });
            }
        }
    }
    body
}

/// How many tokens `text` is for the loaded model, counted by llama-server
/// (`/tokenize`, which doesn't need the slot, so it answers while idle or busy).
/// Other servers don't count: the caller guesses instead.
pub async fn count_tokens(to: &Endpoint, text: &str) -> Result<usize> {
    if to.api != Api::Llama {
        bail!("{} doesn't count tokens", to.server_name());
    }
    let resp = reqwest::Client::new()
        .post(format!("{}/tokenize", to.base_url))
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

/// Requests to a model on this computer (llama-server, Strata) being answered now.
static LOCAL_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a model on this computer is answering one of our requests: it is
/// using the GPU, so the window draws less meanwhile (`ui::frameclock`).
pub fn local_model_busy() -> bool {
    LOCAL_IN_FLIGHT.load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Counts a local request in [`LOCAL_IN_FLIGHT`] while it lives.
struct InFlight(bool);

impl InFlight {
    fn start(api: Api) -> Self {
        let local = api != Api::OpenRouter;
        if local {
            LOCAL_IN_FLIGHT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        InFlight(local)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        if self.0 {
            LOCAL_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Stream one completion. `on_event` receives deltas; returns the full assistant message.
pub async fn stream_chat(
    to: &Endpoint,
    req: ChatRequest<'_>,
    cancel: &CancellationToken,
    on_event: impl FnMut(StreamEvent),
) -> Result<(ChatMessage, Option<Usage>, Option<String>)> {
    let body = request_body(to, &req);
    let _busy = InFlight::start(to.api);

    let client = reqwest::Client::new();
    let resp = tokio::select! {
        r = to.post(&client, to.chat_url()).json(&body).send() => r?,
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
        bail!("{} returned {status}: {msg}", to.server_name());
    }

    read_sse(resp.bytes_stream(), cancel, on_event)
        .await
        .map_err(|e| match e.downcast_ref::<EndedEarly>() {
            Some(_) => anyhow!("{} closed the stream before the reply finished", to.server_name()),
            None => e,
        })
}

/// The body ended without `[DONE]` or a `finish_reason`.
#[derive(Debug)]
struct EndedEarly;

impl std::fmt::Display for EndedEarly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the server closed the stream before the reply finished")
    }
}

impl std::error::Error for EndedEarly {}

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
        return Err(anyhow::Error::new(EndedEarly));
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
        let body = request_body(&Endpoint::llama("http://x"), &ChatRequest {
            messages: &msgs,
            tools: &[],
            sampling: &sampling,
            thinking: Thinking::Effort("low".into()),
            reasoning_budget: None,
        });
        assert_eq!(body["model"], "local");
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
        let body = request_body(&Endpoint::llama("http://x"), &ChatRequest {
            messages: &msgs,
            tools: &[],
            sampling: &Default::default(),
            thinking: Thinking::Default,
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
        assert!(n.to_api(Api::Llama).get("kind").is_none(), "the kind stays local");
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

    #[test]
    fn strata_requests_name_effort_and_budget_its_way() {
        let to = Endpoint::strata("http://127.0.0.1:9", "inkling-2-mini-sq-15");
        assert_eq!(to.chat_url(), "http://127.0.0.1:9/v1/chat/completions");
        let msgs = [ChatMessage::user("hi")];
        let sampling = crate::config::Sampling { repeat_penalty: Some(1.5), ..Default::default() };
        let req = |thinking| ChatRequest { messages: &msgs, tools: &[], sampling: &sampling, thinking, reasoning_budget: Some(4096) };
        let body = request_body(&to, &req(Thinking::Effort("minimal".into())));
        assert_eq!(body["model"], "inkling-2-mini-sq-15");
        assert_eq!(body["reasoning_effort"], "minimal");
        assert_eq!(body["reasoning_budget_tokens"], 4096);
        assert_eq!(body["repeat_penalty"], 1.5);
        for k in ["chat_template_kwargs", "reasoning_budget_message", "reasoning", "repetition_penalty", "cache_control"] {
            assert!(body.get(k).is_none(), "{k} isn't Strata's");
        }
        assert_eq!(request_body(&to, &req(Thinking::Least))["reasoning_effort"], "none");
        assert!(request_body(&to, &req(Thinking::Default)).get("reasoning_effort").is_none(), "the model's default");
        // Its own thinking goes back to it, like llama-server's.
        let own = ChatMessage {
            role: "assistant".into(),
            content: Some("a".into()),
            reasoning_content: Some("why".into()),
            ..Default::default()
        };
        assert_eq!(own.to_api(Api::Strata)["reasoning_content"], "why");
    }

    fn openrouter(model: &str) -> Endpoint {
        Endpoint {
            api: Api::OpenRouter,
            base_url: "http://x/api/v1".into(),
            model: model.into(),
            key: Some("sk-or-secret".into()),
            least_effort: Some("minimal".into()),
        }
    }

    #[test]
    fn openrouter_requests_carry_its_own_fields() {
        let sampling = crate::config::Sampling {
            temperature: Some(0.6),
            top_k: Some(20),
            repeat_penalty: Some(1.5),
            ..Default::default()
        };
        let msgs = [ChatMessage::user("hi")];
        let req = |thinking| ChatRequest {
            messages: &msgs,
            tools: &[],
            sampling: &sampling,
            thinking,
            reasoning_budget: Some(4096),
        };
        let to = openrouter("qwen/qwen3-coder");
        let body = request_body(&to, &req(Thinking::Effort("high".into())));
        assert_eq!(body["model"], "qwen/qwen3-coder");
        assert_eq!(body["reasoning"], json!({"effort": "high"}));
        assert_eq!(body["repetition_penalty"], 1.5, "OpenRouter's name for it");
        assert_eq!(body["top_k"], 20);
        for k in ["repeat_penalty", "chat_template_kwargs", "reasoning_budget_tokens", "reasoning_budget_message", "cache_control"] {
            assert!(body.get(k).is_none(), "{k} is llama-server's (or Anthropic's)");
        }
        assert!(request_body(&to, &req(Thinking::Default)).get("reasoning").is_none());
        assert_eq!(request_body(&to, &req(Thinking::Least))["reasoning"], json!({"effort": "minimal"}));
        assert_eq!(request_body(&to, &req(Thinking::Effort("off".into())))["reasoning"], json!({"effort": "none"}));
        let plain = Endpoint { least_effort: None, ..to.clone() };
        assert!(request_body(&plain, &req(Thinking::Least)).get("reasoning").is_none(), "a model that doesn't think");
        // Anthropic caches only when asked.
        let claude = request_body(&openrouter("anthropic/claude-sonnet-4.5"), &req(Thinking::Default));
        assert_eq!(claude["cache_control"], json!({"type": "ephemeral"}));

        // The same request to llama-server.
        let body = request_body(&Endpoint::llama("http://x"), &req(Thinking::Least));
        assert_eq!(body["chat_template_kwargs"], json!({"enable_thinking": false, "reasoning_effort": "low"}));
        assert_eq!(body["repeat_penalty"], 1.5);
        assert!(body.get("reasoning").is_none() && body.get("repetition_penalty").is_none());
        // Qwen4's template has its own "off": it refuses enable_thinking=false beside
        // "low", and "off" beside the enable_thinking=true llama-server passes by default.
        let qwen4 = Endpoint { least_effort: Some("off".into()), ..Endpoint::llama("http://x") };
        let body = request_body(&qwen4, &req(Thinking::Least));
        assert_eq!(body["chat_template_kwargs"], json!({"enable_thinking": false}));
        let body = request_body(&qwen4, &req(Thinking::Effort("off".into())));
        assert_eq!(body["chat_template_kwargs"], json!({"enable_thinking": false}));
    }

    #[test]
    fn the_key_goes_in_the_header_and_never_in_debug_output() {
        let to = openrouter("m");
        let req = to.post(&reqwest::Client::new(), to.chat_url()).build().unwrap();
        assert_eq!(req.url().as_str(), "http://x/api/v1/chat/completions");
        assert_eq!(req.headers()["authorization"], "Bearer sk-or-secret");
        assert!(!format!("{to:?}").contains("secret"));
        let local = Endpoint::llama("http://127.0.0.1:8080");
        let req = local.post(&reqwest::Client::new(), local.chat_url()).build().unwrap();
        assert_eq!(req.url().as_str(), "http://127.0.0.1:8080/v1/chat/completions");
        assert!(req.headers().get("authorization").is_none());
    }

    #[test]
    fn openrouter_thinking_is_put_back_together_and_sent_back() {
        let chunks = [
            json!({"choices":[{"delta":{"role":"assistant","reasoning":"Let me ","reasoning_details":[{"type":"reasoning.text","text":"Let me ","format":"anthropic-claude-v1","index":0}]}}]}),
            json!({"choices":[{"delta":{"reasoning":"look.","reasoning_details":[{"type":"reasoning.text","text":"look.","format":"anthropic-claude-v1","index":0}]}}]}),
            json!({"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.text","signature":"SIG","format":"anthropic-claude-v1","index":0}]}}]}),
            // Only structured: the readable part is shown from it.
            json!({"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.summary","summary":"Summed up.","format":"openai-responses-v1","index":1}]}}]}),
            json!({"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"AAA","id":"rs_1","index":2}]}}]}),
            json!({"choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"BBB","index":2}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"t1","type":"function","function":{"name":"LS","arguments":"{}"}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":900,"completion_tokens":40,"cost":0.0123,"prompt_tokens_details":{"cached_tokens":800}}}),
        ];
        let mut acc = Accumulator::default();
        let mut shown = String::new();
        for c in &chunks {
            for e in acc.apply(c).unwrap() {
                if let StreamEvent::Reasoning(t) = e {
                    shown.push_str(&t);
                }
            }
        }
        assert_eq!(shown, "Let me look.Summed up.");
        let (msg, usage, _) = acc.into_message();
        assert_eq!(msg.reasoning_content.as_deref(), Some("Let me look.Summed up."));
        let details = msg.reasoning_details.clone().unwrap();
        assert_eq!(details.len(), 3);
        assert_eq!(details[0]["text"], "Let me look.");
        assert_eq!(details[0]["signature"], "SIG");
        assert_eq!(details[1]["summary"], "Summed up.");
        assert_eq!(details[2]["data"], "AAABBB");
        assert_eq!(details[2]["id"], "rs_1");
        let usage = usage.unwrap();
        assert_eq!(usage.cost, Some(0.0123));
        assert_eq!(usage.cached_tokens, Some(800));

        // Back to OpenRouter: the details, unchanged; the readable copy stays home.
        let sent = msg.to_api(Api::OpenRouter);
        assert_eq!(sent["reasoning_details"], json!(details));
        assert!(sent.get("reasoning_content").is_none());
        // To llama-server: none of another model's thinking.
        let sent = msg.to_api(Api::Llama);
        assert!(sent.get("reasoning_details").is_none() && sent.get("reasoning_content").is_none());
        // llama-server's own thinking goes back to it, and not to OpenRouter.
        let mut own = ChatMessage { role: "assistant".into(), ..Default::default() };
        own.reasoning_content = Some("local".into());
        assert_eq!(own.to_api(Api::Llama)["reasoning_content"], "local");
        assert!(own.to_api(Api::OpenRouter).get("reasoning_content").is_none());

        let mut m = msg;
        assert!(m.thinking_chars() > "AAABBB".len());
        m.drop_thinking();
        assert!(m.reasoning_content.is_none() && m.reasoning_details.is_none());
        assert_eq!(m.thinking_chars(), 0);
    }

    /// A one-request stand-in for OpenRouter: returns the request's head and body,
    /// answers with `sse`.
    async fn one_request(sse: String) -> (String, tokio::task::JoinHandle<(String, Value)>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/api/v1", l.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 65536];
            let start = loop {
                let n = s.read(&mut tmp).await.unwrap();
                buf.extend_from_slice(&tmp[..n]);
                if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
            };
            let head = String::from_utf8_lossy(&buf[..start]).to_string();
            let len: usize = head
                .to_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
                .unwrap();
            while buf.len() < start + len {
                let n = s.read(&mut tmp).await.unwrap();
                buf.extend_from_slice(&tmp[..n]);
            }
            let body = serde_json::from_slice(&buf[start..start + len]).unwrap();
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}");
            s.write_all(resp.as_bytes()).await.unwrap();
            s.shutdown().await.unwrap();
            (head, body)
        });
        (url, task)
    }

    #[tokio::test]
    async fn streams_from_openrouter() {
        let sse = [
            ": OPENROUTER PROCESSING\n\n".to_string(),
            format!("data: {}\n\n", json!({"choices":[{"delta":{"content":"Hi"}}]})),
            ": OPENROUTER PROCESSING\n\n".to_string(),
            format!("data: {}\n\n", json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"cost":0.00001}})),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat();
        let (url, server) = one_request(sse).await;
        let to = Endpoint { base_url: url, ..openrouter("qwen/qwen3-coder") };
        let msgs = [ChatMessage::user("hello")];
        let (msg, usage, finish) = stream_chat(
            &to,
            ChatRequest {
                messages: &msgs,
                tools: &[],
                sampling: &Default::default(),
                thinking: Thinking::Default,
                reasoning_budget: None,
            },
            &CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(msg.content.as_deref(), Some("Hi"));
        assert_eq!(finish.as_deref(), Some("stop"));
        assert_eq!(usage.unwrap().cost, Some(0.00001));
        let (head, body) = server.await.unwrap();
        assert!(head.starts_with("POST /api/v1/chat/completions "), "{head}");
        assert!(head.to_lowercase().contains("authorization: bearer sk-or-secret"), "{head}");
        assert_eq!(body["model"], "qwen/qwen3-coder");
    }

    #[tokio::test]
    async fn errors_name_the_server() {
        let (url, _server) = one_request(format!("data: {}\n\n", json!({"choices":[{"delta":{"content":"Hal"}}]}))).await;
        let to = Endpoint { base_url: url, ..openrouter("m") };
        let msgs = [ChatMessage::user("hello")];
        let err = stream_chat(
            &to,
            ChatRequest { messages: &msgs, tools: &[], sampling: &Default::default(), thinking: Thinking::Default, reasoning_budget: None },
            &CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap_err();
        assert_eq!(err.to_string(), "OpenRouter closed the stream before the reply finished");
        // A mid-stream error (HTTP 200, then an error chunk).
        let mut acc = Accumulator::default();
        let chunk = json!({"error":{"code":502,"message":"Provider returned error"},"choices":[{"delta":{},"finish_reason":"error"}]});
        assert!(acc.apply(&chunk).unwrap_err().to_string().contains("Provider returned error"));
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

    #[test]
    fn local_requests_count_as_a_busy_model() {
        // Other tests may stream meanwhile, so check only what holding one guarantees.
        let llama = InFlight::start(Api::Llama);
        assert!(local_model_busy());
        let strata = InFlight::start(Api::Strata);
        drop(llama);
        assert!(local_model_busy());
        drop(strata);
        let remote = InFlight::start(Api::OpenRouter);
        assert!(!remote.0, "OpenRouter answers elsewhere: not counted");
    }
}
