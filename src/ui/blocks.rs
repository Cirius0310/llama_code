//! Turns a session's message list into display blocks (Claude Code style):
//! user bubbles, assistant text, thinking, and grouped runs of tool calls.

use chrono::{DateTime, Local};
use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::agent::compact::Compaction;
use crate::llama::client::{ChatMessage, ToolCall};
use crate::tools::{self, Display, ToolOutput};

#[derive(Debug, Clone, PartialEq)]
pub enum StepState {
    Done,
    Error,
    Running,
    Waiting,
    Queued,
    Interrupted,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub call: ToolCall,
    pub args: Value,
    pub result: Option<ToolOutput>,
    pub state: StepState,
    /// Images the tool returned (e.g. Read of a png).
    pub images: Vec<ViewImage>,
    /// The model's reasoning just before this call (kept inside the group, so
    /// thinking between tool calls doesn't split a run).
    pub thought: Option<String>,
}

/// An image shown in the conversation, addressable by the image viewer.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewImage {
    /// Stable id: message index and image index ("m3:0").
    pub key: String,
    pub name: String,
    pub url: String,
}

fn image_key(msg: usize, img: usize) -> String {
    format!("m{msg}:{img}")
}

/// Every image in the conversation, in order: user attachments, images returned
/// by tools, and (with `project`) local images the model put in its replies.
/// GenerateImage's image shows from its file when it wasn't sent to the model
/// (one without vision): `results` says where it is.
pub fn conversation_images(
    messages: &[ChatMessage],
    results: &HashMap<String, ToolOutput>,
    project: Option<&std::path::Path>,
) -> Vec<ViewImage> {
    let names = tool_image_names(messages);
    let mut out = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        if let (Some(project), "assistant", Some(text)) = (project, m.role.as_str(), &m.content) {
            for (j, (alt, url)) in super::markdown::image_urls(text, Some(project))
                .into_iter()
                .enumerate()
            {
                let name = if alt.trim().is_empty() {
                    super::localimg::path_from_url(&url)
                        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                        .unwrap_or_else(|| "Image".into())
                } else {
                    alt
                };
                out.push(ViewImage {
                    key: format!("m{i}:md{j}"),
                    name,
                    url,
                });
            }
        }
        if m.role == "tool"
            && m.images.is_empty()
            && let Some(path) = m.tool_call_id.as_ref().and_then(|id| generated_image(results.get(id)?))
        {
            out.push(ViewImage {
                key: image_key(i, 0),
                name: path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "Image".into()),
                url: super::localimg::url_for(&path),
            });
        }
        for (j, url) in m.images.iter().enumerate() {
            let name = match m.role.as_str() {
                "tool" => m
                    .tool_call_id
                    .as_ref()
                    .and_then(|id| names.get(id))
                    .cloned()
                    .unwrap_or_else(|| "Image".into()),
                _ => "Attached image".into(),
            };
            out.push(ViewImage {
                key: image_key(i, j),
                name,
                url: url.clone(),
            });
        }
    }
    out
}

/// The file GenerateImage saved, from its result.
fn generated_image(r: &ToolOutput) -> Option<std::path::PathBuf> {
    match &r.display {
        Some(Display::Image { path }) if !r.is_error && r.content.starts_with("Generated") => {
            Some(std::path::PathBuf::from(path))
        }
        _ => None,
    }
}

/// File name a tool call was about, per call id.
fn tool_image_names(messages: &[ChatMessage]) -> HashMap<String, String> {
    messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .map(|c| {
            let args = tools::parse_args(&c.function.arguments).unwrap_or(Value::Null);
            let p = args.get("file_path").and_then(|v| v.as_str()).unwrap_or("Image");
            (c.id.clone(), p.rsplit('/').next().unwrap_or(p).to_string())
        })
        .collect()
}

impl Step {
    pub fn name(&self) -> &str {
        &self.call.function.name
    }

    fn arg(&self, k: &str) -> &str {
        self.args.get(k).and_then(|v| v.as_str()).unwrap_or("")
    }

    /// The file a GenerateImage step saved.
    fn image_name(&self) -> Option<String> {
        let path = generated_image(self.result.as_ref()?)?;
        Some(path.file_name()?.to_string_lossy().to_string())
    }

    /// File name only (for compact summaries).
    pub fn file_name(&self) -> String {
        let p = self.arg("file_path");
        p.rsplit('/').next().unwrap_or(p).to_string()
    }

    /// Sites a WebFetch step reads, one entry per URL.
    pub fn web_hosts(&self) -> Vec<String> {
        tools::web::urls(&self.args)
            .iter()
            .map(|u| tools::web::host_of(u))
            .collect()
    }

    /// What a WebSearch step searches for.
    pub fn query(&self) -> String {
        tools::web_search::query(&self.args)
    }

    /// "docs.rs" for one page, "3 pages" for more.
    fn pages(&self) -> String {
        match self.web_hosts().as_slice() {
            [one] => one.clone(),
            many => format!("{} pages", many.len()),
        }
    }

    /// Title of the step when the group is expanded.
    pub fn title(&self) -> String {
        let done = matches!(self.state, StepState::Done | StepState::Error);
        if !done {
            match self.name() {
                "Read" => return format!("Read {}", self.file_name()),
                "Write" => return format!("Write {}", self.file_name()),
                "Edit" => return format!("Edit {}", self.file_name()),
                "WebFetch" => return format!("Fetching {}", self.pages()),
                "WebSearch" => return format!("Searching the web for {}", self.query()),
                tools::image::NAME => {
                    return match self.state {
                        StepState::Waiting => "Generate an image",
                        StepState::Interrupted => "Stopped generating an image",
                        _ => "Generating an image",
                    }
                    .into();
                }
                _ => {}
            }
        }
        match self.name() {
            "Bash" => {
                let d = self.arg("description");
                if d.is_empty() {
                    "Ran a command".into()
                } else {
                    d.to_string()
                }
            }
            "Read" => format!("Read {}", self.file_name()),
            "Write" => {
                let created = self
                    .result
                    .as_ref()
                    .is_some_and(|r| r.content.starts_with("Created"));
                format!(
                    "{} {}",
                    if created { "Created" } else { "Wrote" },
                    self.file_name()
                )
            }
            "Edit" => format!("Edited {}", self.file_name()),
            "Glob" => format!("Found files matching {}", self.arg("pattern")),
            "Grep" => format!("Searched for {}", self.arg("pattern")),
            "LS" => {
                let p = self.arg("path");
                if p.is_empty() {
                    "Listed the project".into()
                } else {
                    format!("Listed {p}")
                }
            }
            "TodoWrite" => "Updated tasks".into(),
            "WebFetch" => format!("Fetched {}", self.pages()),
            "WebSearch" => format!("Searched the web for {}", self.query()),
            "TaskOutput" => format!("Checked task {}", self.arg("task_id")),
            "TaskStop" => format!("Stopped task {}", self.arg("task_id")),
            "TaskInput" => {
                let typed = crate::tools::bash::input_summary(&self.args);
                if typed.is_empty() {
                    format!("Waited for task {}", self.arg("task_id"))
                } else {
                    format!("Typed {typed} into task {}", self.arg("task_id"))
                }
            }
            "History" => {
                let q = self.arg("query");
                if q.is_empty() {
                    "Read an earlier message".into()
                } else {
                    format!("Searched the conversation for {q}")
                }
            }
            tools::image::NAME => match self.image_name() {
                Some(name) if self.state == StepState::Done => format!("Generated {name}"),
                _ => "Couldn't generate an image".into(),
            },
            other => format!("Used {other}"),
        }
    }

    /// Diff stats (+added, -removed) for edits.
    pub fn diff_stats(&self) -> Option<(usize, usize, String)> {
        match self.result.as_ref()?.display.as_ref()? {
            Display::Diff { diff, path } => {
                let add = diff
                    .lines()
                    .filter(|l| l.starts_with('+') && !l.starts_with("+++"))
                    .count();
                let del = diff
                    .lines()
                    .filter(|l| l.starts_with('-') && !l.starts_with("---"))
                    .count();
                Some((add, del, path.clone()))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    /// A user message: its index in the conversation, text, images, time.
    User {
        idx: usize,
        text: String,
        images: Vec<ViewImage>,
        time: Option<DateTime<Local>>,
    },
    /// A background task ended and the model was told.
    Notice {
        task_id: String,
        summary: String,
        time: Option<DateTime<Local>>,
    },
    /// The app told the model something (e.g. that its reply was cut off).
    Note {
        summary: String,
        time: Option<DateTime<Local>>,
        /// The note says plan mode went on or off.
        plan: bool,
    },
    /// End of a finished reply: its last text (for Copy) and when it was written.
    Reply {
        text: String,
        time: Option<DateTime<Local>>,
    },
    Thinking(String),
    Text(String),
    Tools(Vec<Step>),
    /// The model asked the user questions (AskUserQuestion): shown on its own,
    /// not inside a group of tool calls.
    Question(Step),
    /// The model presented a plan for approval (ExitPlanMode), also on its own.
    Plan(Step),
    /// A subagent the model started (Agent), with what it did inside.
    Agent(Step),
    /// Earlier messages were summarized at this point.
    Compacted(Compaction),
}

pub struct RunView<'a> {
    pub running: bool,
    pub running_tools: &'a HashSet<String>,
    pub pending: Option<&'a str>,
}

#[cfg(test)]
pub fn build(
    messages: &[ChatMessage],
    results: &HashMap<String, ToolOutput>,
    compactions: &[Compaction],
    run: &RunView,
) -> Vec<Block> {
    build_keyed(messages, results, compactions, run)
        .into_iter()
        .map(|(_, b)| b)
        .collect()
}

/// Like `build`, with a stable key per block (from message indices and tool call
/// ids, not list positions), so a view's local state (an open group, an edit in
/// progress) stays with its block when blocks are inserted before it.
pub fn build_keyed(
    messages: &[ChatMessage],
    results: &HashMap<String, ToolOutput>,
    compactions: &[Compaction],
    run: &RunView,
) -> Vec<(String, Block)> {
    let mut blocks: Vec<(String, Block)> = Vec::new();
    // Images per message index ("m3:0" belongs to message 3).
    let mut images: HashMap<usize, Vec<ViewImage>> = HashMap::new();
    for v in conversation_images(messages, results, None) {
        let msg = v.key[1..]
            .split(':')
            .next()
            .and_then(|n| n.parse::<usize>().ok());
        if let Some(i) = msg {
            images.entry(i).or_default().push(v);
        }
    }
    let images_of = |i: usize| -> Vec<ViewImage> { images.get(&i).cloned().unwrap_or_default() };
    // Tool message index per call id (tool images live on those messages).
    let tool_msg: HashMap<&str, usize> = messages
        .iter()
        .enumerate()
        .filter_map(|(i, m)| m.tool_call_id.as_deref().map(|id| (id, i)))
        .collect();
    // The reply being built: its latest text and time.
    let mut turn: Option<(String, Option<DateTime<Local>>)> = None;
    for (i, m) in messages.iter().enumerate() {
        // A user message ends the reply before it; so does a task notice that
        // arrives after the agent had finished (it starts a new turn).
        let ends_turn = m.role == "user"
            && !m.is_note()
            && (m.notice_task().is_none()
                || i.checked_sub(1).is_some_and(|p| {
                    messages[p].role == "assistant" && messages[p].tool_calls.is_none()
                }));
        if ends_turn && let Some((text, time)) = turn.take() {
            blocks.push((format!("r{i}"), Block::Reply { text, time }));
        }
        for (j, c) in compactions.iter().enumerate().filter(|(_, c)| c.at == i) {
            blocks.push((format!("c{j}"), Block::Compacted(c.clone())));
        }
        match m.role.as_str() {
            "user" if m.notice_task().is_some() => blocks.push((
                format!("n{i}"),
                Block::Notice {
                    task_id: m.notice_task().unwrap_or_default().to_string(),
                    summary: notice_summary(m.content.as_deref().unwrap_or("")),
                    time: m.time,
                },
            )),
            "user" if m.is_note() => blocks.push((
                format!("n{i}"),
                Block::Note {
                    summary: tag_summary(m.content.as_deref().unwrap_or(""))
                        .unwrap_or_default(),
                    time: m.time,
                    plan: matches!(
                        m.kind.as_deref(),
                        Some(crate::llama::client::PLAN_ON | crate::llama::client::PLAN_OFF)
                    ),
                },
            )),
            "user" => blocks.push((
                format!("u{i}"),
                Block::User {
                    idx: i,
                    text: m.content.clone().unwrap_or_default(),
                    images: images_of(i),
                    time: m.time,
                },
            )),
            "assistant" => {
                let has_text = m.content.as_ref().is_some_and(|t| !t.trim().is_empty());
                let has_calls = m.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
                let reasoning = m
                    .reasoning_content
                    .as_ref()
                    .filter(|r| !r.trim().is_empty())
                    .cloned();
                // Reasoning that only leads to tool calls goes with the first call.
                let mut thought = (has_calls && !has_text).then(|| reasoning.clone()).flatten();
                // A cut-off reply's text was discarded: it isn't the turn's reply.
                let reply_text = m
                    .content
                    .as_ref()
                    .filter(|t| !t.trim().is_empty() && !m.is_cut_off());
                match (reply_text, turn.as_mut()) {
                    (Some(t), _) => turn = Some((t.clone(), m.time)),
                    (None, Some(cur)) => cur.1 = m.time.or(cur.1),
                    (None, None) => {}
                }
                if let Some(r) = reasoning.filter(|_| thought.is_none()) {
                    blocks.push((format!("th{i}"), Block::Thinking(r)));
                }
                if let Some(t) = m.content.as_ref().filter(|t| !t.trim().is_empty()) {
                    blocks.push((format!("t{i}"), Block::Text(t.clone())));
                }
                for (k, call) in m.tool_calls.iter().flatten().enumerate() {
                    let result = results.get(&call.id).cloned();
                    let state = match &result {
                        Some(r) if r.content.contains("interrupted by the user") => {
                            StepState::Interrupted
                        }
                        Some(r) if r.is_error => StepState::Error,
                        Some(_) => StepState::Done,
                        None if run.pending == Some(call.id.as_str()) => StepState::Waiting,
                        None if run.running_tools.contains(&call.id) => StepState::Running,
                        None if run.running => StepState::Queued,
                        None => StepState::Interrupted,
                    };
                    let mut step = Step {
                        args: tools::parse_args(&call.function.arguments).unwrap_or(Value::Null),
                        call: call.clone(),
                        result,
                        state,
                        images: tool_msg
                            .get(call.id.as_str())
                            .map(|&t| images_of(t))
                            .unwrap_or_default(),
                        thought: thought.take(),
                    };
                    let name = call.function.name.as_str();
                    if name == tools::ask::NAME || name == tools::plan::NAME || name == tools::subagent::NAME {
                        if let Some(t) = step.thought.take() {
                            blocks.push((format!("th{i}:{k}"), Block::Thinking(t)));
                        }
                        blocks.push(match name {
                            tools::plan::NAME => (format!("p{}", call.id), Block::Plan(step)),
                            tools::subagent::NAME => (format!("a{}", call.id), Block::Agent(step)),
                            _ => (format!("q{}", call.id), Block::Question(step)),
                        });
                        continue;
                    }
                    match blocks.last_mut() {
                        Some((_, Block::Tools(steps))) => steps.push(step),
                        _ => blocks.push((format!("g{i}:{k}"), Block::Tools(vec![step]))),
                    }
                }
            }
            _ => {}
        }
    }
    if !run.running
        && let Some((text, time)) = turn
    {
        blocks.push(("r-end".into(), Block::Reply { text, time }));
    }
    for (j, c) in compactions
        .iter()
        .enumerate()
        .filter(|(_, c)| c.at >= messages.len())
    {
        blocks.push((format!("c{j}"), Block::Compacted(c.clone())));
    }
    blocks
}

/// The `<summary>` line of a task notification.
pub fn notice_summary(text: &str) -> String {
    tag_summary(text).unwrap_or_else(|| "A background command ended.".into())
}

/// The text between `<summary>` and `</summary>`, if any.
fn tag_summary(text: &str) -> Option<String> {
    text.split("<summary>")
        .nth(1)
        .and_then(|r| r.split("</summary>").next())
        .map(str::to_string)
}

fn plural(n: usize, one: &str, many: &str) -> String {
    if n == 1 {
        one.to_string()
    } else {
        format!("{n} {many}")
    }
}

/// One-line summary of a finished group, e.g. "Read main.rs, edited 2 files, ran a command".
#[cfg(test)]
pub fn summarize(steps: &[Step]) -> String {
    summary_parts(steps).into_iter().map(|(t, _)| t).collect()
}

/// The summary as pieces of text; `true` marks names (files) shown brighter.
/// A group of one described command reads as that description.
pub fn summary_parts(steps: &[Step]) -> Vec<(String, bool)> {
    if let [only] = steps
        && only.name() == "Bash"
        && !only.arg("description").trim().is_empty()
    {
        return vec![(only.arg("description").trim().to_string(), false)];
    }
    let mut reads = Vec::new();
    let mut edits: Vec<String> = Vec::new();
    let mut created: Vec<String> = Vec::new();
    let (mut commands, mut searches, mut lists, mut todos, mut tasks, mut other) = (0, 0, 0, 0, 0, 0);
    let mut history = 0;
    let mut typed = 0;
    let mut images = 0;
    // Image generations that failed or were stopped.
    let mut images_tried = 0;
    // One host per page fetched.
    let mut pages: Vec<String> = Vec::new();
    // What was searched for on the web.
    let mut queries: Vec<String> = Vec::new();
    // Categories in the order they first happen.
    let mut order: Vec<&str> = Vec::new();
    for s in steps {
        let cat = match s.name() {
            "Write"
                if s.result
                    .as_ref()
                    .is_some_and(|r| r.content.starts_with("Created")) =>
            {
                "created"
            }
            "Read" => "read",
            "Edit" | "Write" => "edited",
            "Bash" => "ran",
            "Glob" | "Grep" => "searched",
            "LS" => "listed",
            "TodoWrite" => "todos",
            "TaskOutput" | "TaskStop" => "tasks",
            "TaskInput" => "typed",
            "History" => "history",
            "WebFetch" => "fetched",
            "WebSearch" => "web",
            tools::image::NAME => "image",
            _ => "other",
        };
        if !order.contains(&cat) {
            order.push(cat);
        }
        match s.name() {
            "Read" => {
                let f = s.file_name();
                if !reads.contains(&f) {
                    reads.push(f);
                }
            }
            "Write"
                if s.result
                    .as_ref()
                    .is_some_and(|r| r.content.starts_with("Created")) =>
            {
                let f = s.file_name();
                if !created.contains(&f) {
                    created.push(f);
                }
            }
            "Edit" | "Write" => {
                let f = s.file_name();
                if !edits.contains(&f) && !created.contains(&f) {
                    edits.push(f);
                }
            }
            "Bash" => commands += 1,
            "Glob" | "Grep" => searches += 1,
            "LS" => lists += 1,
            "TodoWrite" => todos += 1,
            "TaskOutput" | "TaskStop" => tasks += 1,
            "TaskInput" => typed += 1,
            "History" => history += 1,
            "WebFetch" => pages.extend(s.web_hosts()),
            "WebSearch" => queries.push(s.query()),
            tools::image::NAME if s.state == StepState::Done => images += 1,
            tools::image::NAME => images_tried += 1,
            _ => other += 1,
        }
    }
    let files = |verb: &str, names: &[String]| -> Vec<(String, bool)> {
        match names {
            [] => Vec::new(),
            [one] => vec![(format!("{verb} "), false), (one.clone(), true)],
            many => vec![(format!("{verb} {} files", many.len()), false)],
        }
    };
    let plain = |n: usize, t: String| if n > 0 { vec![(t, false)] } else { Vec::new() };
    let parts: Vec<Vec<(String, bool)>> = order
        .iter()
        .map(|cat| match *cat {
            "read" => files("read", &reads),
            "created" => files("created", &created),
            "edited" => files("edited", &edits),
            "ran" => plain(commands, format!("ran {}", plural(commands, "a command", "commands"))),
            "searched" => plain(searches, format!("searched {}", plural(searches, "once", "times"))),
            "listed" => plain(lists, format!("listed {}", plural(lists, "a directory", "directories"))),
            "todos" => plain(todos, "updated tasks".into()),
            "history" => plain(history, "looked back in the conversation".into()),
            "fetched" => match pages.as_slice() {
                [] => Vec::new(),
                [one] => vec![("fetched ".into(), false), (one.clone(), true)],
                many => vec![(format!("fetched {} pages", many.len()), false)],
            },
            "web" => match queries.as_slice() {
                [] => Vec::new(),
                [one] => vec![("searched the web for ".into(), false), (one.clone(), true)],
                many => vec![(format!("searched the web {} times", many.len()), false)],
            },
            "typed" => plain(typed, format!("answered {}", plural(typed, "a prompt", "prompts"))),
            "image" => {
                let mut p = plain(images, format!("generated {}", plural(images, "an image", "images")));
                if images_tried > 0 {
                    if !p.is_empty() {
                        p.push((", ".into(), false));
                    }
                    p.push((format!("tried to generate {}", plural(images_tried, "an image", "images")), false));
                }
                p
            }
            "tasks" => plain(
                tasks,
                format!("checked {}", plural(tasks, "a background task", "background tasks")),
            ),
            _ => plain(other, format!("used {}", plural(other, "a tool", "tools"))),
        })
        .filter(|p| !p.is_empty())
        .collect();
    let mut out: Vec<(String, bool)> = Vec::new();
    for (i, p) in parts.into_iter().enumerate() {
        if i > 0 {
            out.push((", ".into(), false));
        }
        out.extend(p);
    }
    // Capitalize the first word.
    if let Some((first, _)) = out.first_mut() {
        let mut c = first.chars();
        if let Some(f) = c.next() {
            *first = f.to_uppercase().collect::<String>() + c.as_str();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::client::FunctionCall;

    fn call(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: FunctionCall {
                name: name.into(),
                arguments: args.into(),
            },
        }
    }

    fn assistant(text: Option<&str>, calls: Vec<ToolCall>) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            content: text.map(String::from),
            tool_calls: (!calls.is_empty()).then_some(calls),
            ..Default::default()
        }
    }

    #[test]
    fn groups_consecutive_tool_calls_across_messages() {
        let msgs = vec![
            ChatMessage::user("fix it"),
            assistant(
                None,
                vec![call("a", "Read", r#"{"file_path":"src/calc.py"}"#)],
            ),
            ChatMessage::tool("a", "1\tx"),
            assistant(
                None,
                vec![call("b", "Edit", r#"{"file_path":"src/calc.py"}"#)],
            ),
            ChatMessage::tool("b", "ok"),
            assistant(
                Some("Now testing."),
                vec![call("c", "Bash", r#"{"command":"pytest"}"#)],
            ),
        ];
        let mut results = HashMap::new();
        results.insert("a".to_string(), ToolOutput::ok("1\tx"));
        results.insert("b".to_string(), ToolOutput::ok("Edited"));
        let running: HashSet<String> = ["c".to_string()].into();
        let comp = Compaction {
            at: 4,
            summary: "s".into(),
            tokens_before: 9,
            tokens_after: 1,
            manual: false,
            ledger: String::new(),
            restored: Vec::new(),
            focus: None,
            thinking_before: 0,
            plan: None,
            cost: 0.0,
        };
        let with_divider = build(
            &msgs,
            &results,
            std::slice::from_ref(&comp),
            &RunView {
                running: false,
                running_tools: &HashSet::new(),
                pending: None,
            },
        );
        assert!(
            matches!(&with_divider[2], Block::Compacted(c) if c.at == 4),
            "divider before message 4"
        );
        // Keys follow the messages, not list positions: inserting the divider
        // must not change the keys of the blocks around it.
        let idle = RunView {
            running: false,
            running_tools: &HashSet::new(),
            pending: None,
        };
        let keys = |c: &[Compaction]| -> Vec<String> {
            build_keyed(&msgs, &results, c, &idle)
                .into_iter()
                .map(|(k, _)| k)
                .collect()
        };
        let plain = keys(&[]);
        let mut divided = keys(std::slice::from_ref(&comp));
        divided.retain(|k| !k.starts_with('c'));
        assert_eq!(plain, divided);
        let mut unique = plain.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), plain.len(), "keys are unique: {plain:?}");
        let blocks = build(
            &msgs,
            &results,
            &[],
            &RunView {
                running: true,
                running_tools: &running,
                pending: None,
            },
        );
        assert_eq!(blocks.len(), 4);
        assert!(matches!(&blocks[1], Block::Tools(s) if s.len() == 2));
        assert!(matches!(&blocks[2], Block::Text(t) if t == "Now testing."));
        match &blocks[3] {
            Block::Tools(s) => assert_eq!(s[0].state, StepState::Running),
            b => panic!("unexpected {b:?}"),
        }
        if let Block::Tools(s) = &blocks[1] {
            assert_eq!(summarize(s), "Read calc.py, edited calc.py");
        }
    }

    #[test]
    fn finished_replies_end_with_a_reply_block() {
        let msgs = vec![
            ChatMessage::user("one"),
            assistant(Some("first answer"), vec![]),
            ChatMessage::user("two"),
            assistant(Some("checking"), vec![call("x", "LS", "{}")]),
            ChatMessage::tool("x", "a/"),
            assistant(Some("second answer"), vec![]),
        ];
        let idle = RunView {
            running: false,
            running_tools: &HashSet::new(),
            pending: None,
        };
        let b = build(&msgs, &HashMap::new(), &[], &idle);
        let kinds: Vec<String> = b
            .iter()
            .map(|b| match b {
                Block::User { idx, .. } => format!("user{idx}"),
                Block::Reply { text, .. } => format!("reply:{text}"),
                Block::Text(_) => "text".into(),
                Block::Tools(_) => "tools".into(),
                _ => "other".into(),
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "user0",
                "text",
                "reply:first answer",
                "user2",
                "text",
                "tools",
                "text",
                "reply:second answer"
            ]
        );
        // No reply actions while the reply is still being written.
        let busy = RunView {
            running: true,
            ..idle
        };
        let b = build(&msgs, &HashMap::new(), &[], &busy);
        assert!(!matches!(b.last(), Some(Block::Reply { .. })));
    }

    #[test]
    fn thinking_between_tool_calls_stays_in_the_group() {
        let thinking = |r: &str, text: Option<&str>, calls: Vec<ToolCall>| {
            let mut m = assistant(text, calls);
            m.reasoning_content = Some(r.into());
            m
        };
        let msgs = vec![
            ChatMessage::user("do it"),
            thinking("first I run it", None, vec![call("a", "Bash", r#"{"command":"echo hi"}"#)]),
            ChatMessage::tool("a", "hi"),
            thinking("now read", None, vec![call("b", "Read", r#"{"file_path":"notes.txt"}"#)]),
            ChatMessage::tool("b", "1\tx"),
            thinking("all good", Some("done"), vec![]),
        ];
        let idle = RunView {
            running: false,
            running_tools: &HashSet::new(),
            pending: None,
        };
        let b = build(&msgs, &HashMap::new(), &[], &idle);
        match &b[1] {
            Block::Tools(steps) => {
                assert_eq!(steps.len(), 2, "one group across both calls");
                assert_eq!(steps[0].thought.as_deref(), Some("first I run it"));
                assert_eq!(steps[1].thought.as_deref(), Some("now read"));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(&b[2], Block::Thinking(t) if t == "all good"), "reasoning before the reply stays");
        assert!(matches!(&b[3], Block::Text(t) if t == "done"));
    }

    #[test]
    fn questions_stand_apart_from_tool_groups() {
        let ask = r#"{"questions":[{"question":"Which database?","options":["PostgreSQL","SQLite"]}]}"#;
        let mut asking = assistant(None, vec![call("q", tools::ask::NAME, ask)]);
        asking.reasoning_content = Some("I should ask".into());
        let msgs = vec![
            ChatMessage::user("set up storage"),
            assistant(None, vec![call("a", "Bash", r#"{"command":"ls"}"#)]),
            ChatMessage::tool("a", "src"),
            asking,
            ChatMessage::tool("q", "answered"),
            assistant(None, vec![call("b", "Read", r#"{"file_path":"db.rs"}"#)]),
            ChatMessage::tool("b", "1\tx"),
        ];
        let waiting = RunView {
            running: true,
            running_tools: &HashSet::new(),
            pending: Some("q"),
        };
        let mut results = HashMap::new();
        results.insert("a".to_string(), ToolOutput::ok("src"));
        let b = build_keyed(&msgs, &results, &[], &waiting);
        let kinds: Vec<&str> = b
            .iter()
            .map(|(_, b)| match b {
                Block::User { .. } => "user",
                Block::Tools(_) => "tools",
                Block::Thinking(_) => "thinking",
                Block::Question(_) => "question",
                _ => "other",
            })
            .collect();
        assert_eq!(kinds, ["user", "tools", "thinking", "question", "tools"]);
        assert_eq!(b[3].0, "qq", "keyed by the call");
        match &b[3].1 {
            Block::Question(s) => {
                assert_eq!(s.state, StepState::Waiting);
                assert!(s.thought.is_none(), "its thinking is shown before it");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn subagents_stand_apart_from_tool_groups() {
        let agent = r#"{"description":"Find X","prompt":"Where is X?","subagent_type":"explore"}"#;
        let msgs = vec![
            ChatMessage::user("find X"),
            assistant(None, vec![call("r", "Read", r#"{"file_path":"a.rs"}"#)]),
            ChatMessage::tool("r", "1\tx"),
            assistant(None, vec![call("a", tools::subagent::NAME, agent), call("g", "Grep", r#"{"pattern":"X"}"#)]),
            ChatMessage::tool("a", "X is in b.rs"),
            ChatMessage::tool("g", "b.rs"),
        ];
        let running: HashSet<String> = ["g".to_string()].into_iter().collect();
        let live = RunView { running: true, running_tools: &running, pending: None };
        let mut results = HashMap::new();
        results.insert("r".to_string(), ToolOutput::ok("1\tx"));
        results.insert("a".to_string(), ToolOutput::ok("X is in b.rs"));
        let b = build(&msgs, &results, &[], &live);
        let kinds: Vec<String> = b
            .iter()
            .map(|b| match b {
                Block::User { .. } => "user".to_string(),
                Block::Tools(s) => format!("tools{}", s.len()),
                Block::Agent(s) => format!("agent:{:?}", s.state),
                _ => "other".to_string(),
            })
            .collect();
        assert_eq!(kinds, ["user", "tools1", "agent:Done", "tools1"]);
    }

    #[test]
    fn plans_stand_apart_and_plan_notes_dont_end_the_turn() {
        let plan = r###"{"plan":"## Plan\n1. Edit db.rs"}"###;
        let msgs = vec![
            ChatMessage::user("set up storage"),
            ChatMessage::note_of(crate::llama::client::PLAN_ON, crate::tools::plan::ON_SUMMARY, "Plan first."),
            assistant(None, vec![call("a", "Read", r#"{"file_path":"db.rs"}"#)]),
            ChatMessage::tool("a", "1\tx"),
            assistant(None, vec![call("p", tools::plan::NAME, plan)]),
            ChatMessage::tool("p", "approved"),
            assistant(None, vec![call("b", "Edit", r#"{"file_path":"db.rs"}"#)]),
            ChatMessage::tool("b", "ok"),
            assistant(Some("Done."), vec![]),
        ];
        let mut results = HashMap::new();
        results.insert("p".to_string(), crate::tools::plan::approved(crate::agent::permissions::PermissionMode::AcceptEdits));
        let idle = RunView { running: false, running_tools: &HashSet::new(), pending: None };
        let b = build_keyed(&msgs, &results, &[], &idle);
        let kinds: Vec<&str> = b
            .iter()
            .map(|(_, b)| match b {
                Block::User { .. } => "user",
                Block::Note { .. } => "note",
                Block::Tools(_) => "tools",
                Block::Plan(_) => "plan",
                Block::Text(_) => "text",
                Block::Reply { .. } => "reply",
                _ => "other",
            })
            .collect();
        assert_eq!(kinds, ["user", "note", "tools", "plan", "tools", "text", "reply"]);
        assert_eq!(b[3].0, "pp", "keyed by the call");
        match &b[3].1 {
            Block::Plan(s) => assert_eq!(s.state, StepState::Done),
            other => panic!("{other:?}"),
        }
        match &b[1].1 {
            Block::Note { summary, plan, .. } => {
                assert_eq!(summary, crate::tools::plan::ON_SUMMARY);
                assert!(plan);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn task_notices_render_as_notices() {
        let notice = |id: &str| {
            ChatMessage::task_notice(
                id,
                format!("<task-notification>\n<task-id>{id}</task-id>\n<summary>Background command \"Build\" completed (exit code 0) after 3 s.</summary>\n</task-notification>"),
            )
        };
        let msgs = vec![
            ChatMessage::user("build it"),
            assistant(Some("Started; waiting."), vec![]),
            notice("bg1"),
            assistant(Some("Build passed."), vec![]),
        ];
        let idle = RunView {
            running: false,
            running_tools: &HashSet::new(),
            pending: None,
        };
        let b = build(&msgs, &HashMap::new(), &[], &idle);
        assert!(matches!(&b[2], Block::Reply { text, .. } if text == "Started; waiting."));
        match &b[3] {
            Block::Notice { task_id, summary, .. } => {
                assert_eq!(task_id, "bg1");
                assert!(summary.starts_with("Background command \"Build\" completed"));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(b.last(), Some(Block::Reply { text, .. }) if text == "Build passed."));
        assert!(!b.iter().any(|x| matches!(x, Block::User { idx: 2, .. })));
    }

    #[test]
    fn cut_off_reply_shows_its_thinking_then_the_note() {
        let mut cut = assistant(Some("Half an answer"), vec![]);
        cut.reasoning_content = Some("Planning everything".into());
        cut.kind = Some(crate::llama::client::CUT_OFF.into());
        let msgs = vec![
            ChatMessage::user("build it"),
            cut,
            ChatMessage::note("Reply cut off after 51,234 tokens of thinking.", "Act now."),
            assistant(Some("Built it."), vec![]),
        ];
        let idle = RunView {
            running: false,
            running_tools: &HashSet::new(),
            pending: None,
        };
        let b = build(&msgs, &HashMap::new(), &[], &idle);
        let kinds: Vec<&str> = b
            .iter()
            .map(|x| match x {
                Block::User { .. } => "user",
                Block::Thinking(_) => "thinking",
                Block::Text(_) => "text",
                Block::Note { .. } => "note",
                Block::Reply { .. } => "reply",
                _ => "other",
            })
            .collect();
        // One turn: the note doesn't end it, and only the real answer is its reply.
        assert_eq!(kinds, ["user", "thinking", "text", "note", "text", "reply"]);
        assert!(matches!(&b[3], Block::Note { summary, .. } if summary == "Reply cut off after 51,234 tokens of thinking."));
        assert!(matches!(b.last(), Some(Block::Reply { text, .. }) if text == "Built it."));
    }

    #[test]
    fn images_are_listed_and_keyed() {
        let mut user = ChatMessage::user("look");
        user.images = vec!["data:image/png;base64,U".into()];
        let mut tool = ChatMessage::tool("r1", "Image shot.png");
        tool.images = vec!["data:image/png;base64,T".into()];
        let msgs = vec![
            user,
            assistant(None, vec![call("r1", "Read", r#"{"file_path":"/tmp/x/shot.png"}"#)]),
            tool,
        ];
        let all = conversation_images(&msgs, &HashMap::new(), None);
        assert_eq!(all.len(), 2);
        assert_eq!((all[0].key.as_str(), all[0].name.as_str()), ("m0:0", "Attached image"));
        assert_eq!((all[1].key.as_str(), all[1].name.as_str()), ("m2:0", "shot.png"));
        let run = RunView {
            running: false,
            running_tools: &HashSet::new(),
            pending: None,
        };
        let blocks = build(&msgs, &HashMap::new(), &[], &run);
        match &blocks[0] {
            Block::User { images, .. } => assert_eq!(images[0].key, "m0:0"),
            b => panic!("{b:?}"),
        }
        match &blocks[1] {
            Block::Tools(steps) => assert_eq!(steps[0].images[0].name, "shot.png"),
            b => panic!("{b:?}"),
        }
    }

    #[test]
    fn summary_counts() {
        let mk = |n: &str, a: &str| Step {
            call: call("x", n, a),
            args: tools::parse_args(a).unwrap(),
            result: None,
            state: StepState::Done,
            images: Vec::new(),
            thought: None,
        };
        let s = vec![
            mk("Read", r#"{"file_path":"a.rs"}"#),
            mk("Read", r#"{"file_path":"b.rs"}"#),
            mk("Bash", r#"{"command":"ls"}"#),
            mk("Bash", r#"{"command":"ls"}"#),
            mk("Grep", r#"{"pattern":"x"}"#),
        ];
        assert_eq!(summarize(&s), "Read 2 files, ran 2 commands, searched once");
        let mut w = mk("Write", r#"{"file_path":"new.txt"}"#);
        w.result = Some(ToolOutput::ok("Created new.txt (1 lines)"));
        let e = mk("Edit", r#"{"file_path":"new.txt"}"#);
        assert_eq!(summarize(&[w, e]), "Created new.txt");
        // Web pages: the site when there is one, else a count.
        let one = mk("WebFetch", r#"{"urls":["https://www.docs.rs/wreq/latest"]}"#);
        assert_eq!(one.title(), "Fetched docs.rs");
        assert_eq!(
            summary_parts(&[mk("Read", r#"{"file_path":"a.rs"}"#), one.clone()]),
            [
                ("Read ".to_string(), false),
                ("a.rs".into(), true),
                (", ".into(), false),
                ("fetched ".into(), false),
                ("docs.rs".into(), true)
            ]
        );
        let two = mk("WebFetch", r#"{"urls":["a.org","b.org/x"]}"#);
        assert_eq!(summarize(&[one, two.clone()]), "Fetched 3 pages");
        let running = Step {
            state: StepState::Running,
            ..two
        };
        assert_eq!(running.title(), "Fetching 2 pages");
        // Web searches: the query for one, a count for more.
        let search = mk("WebSearch", r#"{"query":"heron census 2026"}"#);
        assert_eq!(search.title(), "Searched the web for heron census 2026");
        assert_eq!(
            Step {
                state: StepState::Running,
                ..search.clone()
            }
            .title(),
            "Searching the web for heron census 2026"
        );
        assert_eq!(
            summary_parts(std::slice::from_ref(&search)),
            [("Searched the web for ".to_string(), false), ("heron census 2026".into(), true)]
        );
        let other = mk("WebSearch", r#"{"query":"wreq"}"#);
        let fetch = mk("WebFetch", r#"{"urls":["https://docs.rs/wreq"]}"#);
        assert_eq!(summarize(&[search, fetch, other]), "Searched the web 2 times, fetched docs.rs");
        // File names are marked for emphasis; a lone described command reads as its description.
        let mixed = vec![
            mk("Bash", r#"{"command":"make"}"#),
            mk("Read", r#"{"file_path":"shots/woken.png"}"#),
        ];
        assert_eq!(
            summary_parts(&mixed),
            [
                ("Ran a command".to_string(), false),
                (", ".into(), false),
                ("read ".into(), false),
                ("woken.png".into(), true)
            ]
        );
        assert_eq!(
            summarize(&[mk("Bash", r#"{"command":"cargo build","description":"Build the release binary"}"#)]),
            "Build the release binary"
        );
        assert_eq!(summarize(&[mk("Bash", r#"{"command":"ls"}"#)]), "Ran a command");
    }

    #[test]
    fn generated_images_are_named_by_their_state() {
        let step = |state: StepState, result: Option<ToolOutput>| Step {
            call: call("g", "GenerateImage", r#"{"prompt":"A red apple"}"#),
            args: serde_json::json!({"prompt": "A red apple"}),
            result,
            state,
            images: Vec::new(),
            thought: None,
        };
        let made = ToolOutput::ok("Generated a 1024×1024 image (seed 1) in 30 s and saved it to images/a-red-apple.png.")
            .with_display(Display::Image { path: "/tmp/s/images/a-red-apple.png".into() });
        let done = step(StepState::Done, Some(made.clone()));
        assert_eq!(done.title(), "Generated a-red-apple.png");
        assert_eq!(step(StepState::Running, None).title(), "Generating an image");
        assert_eq!(step(StepState::Waiting, None).title(), "Generate an image");
        let stopped = step(StepState::Interrupted, Some(ToolOutput::err("Tool call was interrupted by the user.")));
        assert_eq!(stopped.title(), "Stopped generating an image");
        let failed = step(StepState::Error, Some(ToolOutput::err("Image generation failed: CUDA out of memory")));
        assert_eq!(failed.title(), "Couldn't generate an image");
        assert_eq!(summarize(std::slice::from_ref(&done)), "Generated an image");
        assert_eq!(summarize(&[done.clone(), done.clone()]), "Generated 2 images");
        assert_eq!(summarize(std::slice::from_ref(&stopped)), "Tried to generate an image");
        assert_eq!(summarize(&[done, failed]), "Generated an image, tried to generate an image");
        // Shown from its file when the model can't see images (nothing on the message).
        let msgs = vec![
            assistant(None, vec![call("g", "GenerateImage", r#"{"prompt":"A red apple"}"#)]),
            ChatMessage::tool("g", &made.content),
        ];
        let results = HashMap::from([("g".to_string(), made)]);
        let all = conversation_images(&msgs, &results, None);
        assert_eq!(all.len(), 1);
        assert_eq!((all[0].key.as_str(), all[0].name.as_str()), ("m1:0", "a-red-apple.png"));
        assert!(all[0].url.starts_with("/localimg/"), "{}", all[0].url);
    }
}
