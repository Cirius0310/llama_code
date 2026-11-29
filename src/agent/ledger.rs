//! State the app records itself when compacting, instead of trusting the model's
//! summary with it: the user's messages word for word, the files changed, the
//! commands run, the task list and the background tasks still running. It is
//! rebuilt from the full history at every compaction, so it can't drift the way
//! a summary of a summary does.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use super::compact::RestoredFile;
use crate::llama::client::ChatMessage;
use crate::tools::{Todo, ToolContext, ToolOutput};

/// Longest user message kept whole (longer ones keep their start and end).
const USER_MESSAGE_CHARS: usize = 1500;
/// Longest final reply kept per turn.
const REPLY_CHARS: usize = 400;
/// Bash commands listed (the most recent ones).
const MAX_COMMANDS: usize = 25;
/// Longest command line listed, about.
const COMMAND_CHARS: usize = 150;
/// Longest command line listed after its description, about.
const DESCRIBED_COMMAND_CHARS: usize = 90;
/// Longest command description listed.
const DESCRIPTION_CHARS: usize = 100;
/// Files restored after compacting, at most.
const MAX_RESTORED: usize = 3;
/// Longest approved plan kept whole.
const PLAN_CHARS: usize = 6000;

fn shorten(text: &str, max: usize) -> String {
    let n = text.chars().count();
    if n <= max {
        return text.to_string();
    }
    let head: String = text.chars().take(max * 2 / 3).collect();
    let tail: String = text.chars().skip(n - max / 3).collect();
    format!("{head} […] {tail}")
}

fn quote(text: &str) -> String {
    text.trim()
        .lines()
        .map(|l| format!("> {l}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Tool calls in `messages` with their parsed arguments, oldest first.
fn calls(messages: &[ChatMessage]) -> Vec<(&str, &str, Value)> {
    messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .map(|t| {
            (
                t.id.as_str(),
                t.function.name.as_str(),
                crate::tools::parse_args(&t.function.arguments).unwrap_or(Value::Null),
            )
        })
        .collect()
}

/// The work done in `messages`: each tool call's name, arguments and whether it
/// succeeded (`None`: no result), oldest first. A subagent's calls (kept in its
/// Agent call's result) count where the Agent call is.
fn work(messages: &[ChatMessage], results: &HashMap<String, ToolOutput>) -> Vec<(String, Value, Option<bool>)> {
    let mut out = Vec::new();
    for (id, name, args) in calls(messages) {
        let result = results.get(id);
        if let Some(crate::tools::Display::Subagent(sub)) = result.and_then(|r| r.display.as_ref()) {
            out.extend(work(&sub.messages, &sub.tool_results));
            continue;
        }
        out.push((name.to_string(), args, result.map(|r| !r.is_error)));
    }
    out
}

/// Files written or edited successfully, in order of first change, with counts.
fn changed_files(
    messages: &[ChatMessage],
    results: &HashMap<String, ToolOutput>,
) -> Vec<(String, usize, usize)> {
    let mut files: Vec<(String, usize, usize)> = Vec::new();
    for (name, args, ok) in work(messages, results) {
        // A generated image counts as written where the model asked for it (one
        // left in the scratchpad by default is a temporary file).
        if !matches!(name.as_str(), "Write" | "Edit" | crate::tools::image::NAME) || ok != Some(true) {
            continue;
        }
        let Some(p) = args.get("file_path").and_then(Value::as_str) else {
            continue;
        };
        let i = match files.iter().position(|f| f.0 == p) {
            Some(i) => i,
            None => {
                files.push((p.to_string(), 0, 0));
                files.len() - 1
            }
        };
        if name != "Edit" {
            files[i].1 += 1;
        } else {
            files[i].2 += 1;
        }
    }
    files
}

/// One user message and how its turn ended, for the ledger.
struct Turn {
    user: String,
    /// The last text the assistant wrote in this turn.
    text: Option<String>,
    /// The turn's last assistant message called no tools (a final reply).
    ended: bool,
}

/// The ledger for `messages` (the part being compacted), as markdown.
/// `user_budget` caps the characters spent on user messages. `in_progress`: the
/// last turn goes on after `messages` (the compaction split it), so it has no
/// final reply yet.
pub fn build(
    messages: &[ChatMessage],
    results: &HashMap<String, ToolOutput>,
    todos: &[Todo],
    running: &[String],
    user_budget: usize,
    in_progress: bool,
) -> String {
    let mut out = String::new();

    // Each user message with the final reply of its turn.
    let mut turns: Vec<Turn> = Vec::new();
    for m in messages {
        match m.role.as_str() {
            "user" if m.kind.is_none() => {
                let mut t = shorten(
                    m.content.as_deref().unwrap_or("").trim(),
                    USER_MESSAGE_CHARS,
                );
                if !m.images.is_empty() {
                    t = format!("[{} image(s) attached] {t}", m.images.len());
                }
                if !t.is_empty() {
                    turns.push(Turn {
                        user: t,
                        text: None,
                        ended: false,
                    });
                }
            }
            // A cut-off reply is no final reply, and its text was discarded.
            "assistant" if m.is_cut_off() => {
                if let Some(turn) = turns.last_mut() {
                    turn.ended = false;
                }
            }
            "assistant" => {
                if let Some(turn) = turns.last_mut() {
                    turn.ended = m.tool_calls.as_ref().is_none_or(|c| c.is_empty());
                    if let Some(c) = m.content.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
                        turn.text = Some(shorten(c, REPLY_CHARS));
                    }
                }
            }
            _ => {}
        }
    }
    let last = turns.len().saturating_sub(1);
    let render = |(i, turn): (usize, &Turn)| {
        let mut t = quote(&turn.user);
        if i == last && in_progress {
            // Its latest note is stale by now; the kept messages show the work.
            t.push_str("\n\n(You were still working on this when the conversation was compacted; the work continues in the messages after this summary.)");
        } else if let Some(r) = &turn.text {
            if turn.ended {
                t.push_str(&format!("\n\nYour reply: {r}"));
            } else {
                t.push_str(&format!("\n\nYour last message (the turn was stopped before a final reply): {r}"));
            }
        }
        t
    };
    let turns: Vec<String> = turns.iter().enumerate().map(render).collect();
    if !turns.is_empty() {
        out.push_str(
            "### User messages, word for word, with your final reply to each (oldest first; instructions in them still apply)\n",
        );
        // Always the first message (usually the task); then as many of the
        // latest as fit.
        let mut used = turns[0].len();
        let mut tail: Vec<&String> = Vec::new();
        for u in turns[1..].iter().rev() {
            if used + u.len() > user_budget {
                break;
            }
            used += u.len();
            tail.push(u);
        }
        tail.reverse();
        let omitted = turns.len() - 1 - tail.len();
        out.push_str(&turns[0]);
        out.push_str("\n\n");
        if omitted > 0 {
            out.push_str(&format!(
                "[… {omitted} message(s) omitted here to save space; the History tool can find them]\n\n"
            ));
        }
        for u in tail {
            out.push_str(u);
            out.push_str("\n\n");
        }
    }

    // Answers to AskUserQuestion are the user's decisions too.
    let answers: Vec<String> = calls(messages)
        .into_iter()
        .filter(|(_, name, _)| *name == crate::tools::ask::NAME)
        .filter_map(|(id, _, _)| match results.get(id)?.display.as_ref()? {
            crate::tools::Display::Answers { answers } => Some(answers.clone()),
            _ => None,
        })
        .flatten()
        .map(|a| format!("- {} → {}", shorten(&a.question, REPLY_CHARS), shorten(&a.answer, USER_MESSAGE_CHARS)))
        .collect();
    if !answers.is_empty() {
        out.push_str("### Questions you asked and the user's answers (oldest first)\n");
        for a in answers {
            out.push_str(&a);
            out.push('\n');
        }
        out.push('\n');
    }

    // The plan the user approved last is what the work since then carries out.
    let plan = calls(messages)
        .into_iter()
        .rev()
        .filter(|(_, name, _)| *name == crate::tools::plan::NAME)
        .find(|(id, _, _)| {
            matches!(
                results.get(*id).and_then(|r| r.display.as_ref()),
                Some(crate::tools::Display::Plan { mode: Some(_), .. })
            )
        })
        .and_then(|(_, _, args)| crate::tools::plan::parse(&args).ok());
    if let Some(p) = plan {
        out.push_str("### The plan the user approved (carry it out; the work since then may have done parts of it)\n");
        out.push_str(&shorten(&p, PLAN_CHARS));
        out.push_str("\n\n");
    }

    let files = changed_files(messages, results);
    if !files.is_empty() {
        out.push_str("### Files changed\n");
        for (p, writes, edits) in files {
            let mut what = Vec::new();
            if writes > 0 {
                what.push(if writes == 1 {
                    "written".to_string()
                } else {
                    format!("written {writes} times")
                });
            }
            if edits > 0 {
                what.push(if edits == 1 {
                    "edited once".to_string()
                } else {
                    format!("edited {edits} times")
                });
            }
            out.push_str(&format!("- `{p}`: {}\n", what.join(", ")));
        }
        out.push('\n');
    }

    let commands: Vec<String> = work(messages, results)
        .into_iter()
        .filter(|(name, ..)| name == "Bash")
        .map(|(_, args, ok)| {
            let raw = args.get("command").and_then(Value::as_str).unwrap_or("");
            let mark = match ok {
                Some(true) => "✓",
                Some(false) => "✗",
                None => "?",
            };
            let bg = if args.get("run_in_background").and_then(Value::as_bool) == Some(true) {
                " (background)"
            } else {
                ""
            };
            // The model's own description says what a command was for, which a
            // script's first line doesn't; the command itself then gets less room.
            let description = args
                .get("description")
                .and_then(Value::as_str)
                .map(|d| d.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|d| !d.is_empty());
            match description {
                Some(d) => format!(
                    "- {mark} {}: `{}`{bg}",
                    shorten(&d, DESCRIPTION_CHARS),
                    command_line(raw, DESCRIBED_COMMAND_CHARS).replace('`', "'")
                ),
                None => format!("- {mark} `{}`{bg}", command_line(raw, COMMAND_CHARS).replace('`', "'")),
            }
        })
        .collect();
    if !commands.is_empty() {
        let skipped = commands.len().saturating_sub(MAX_COMMANDS);
        out.push_str("### Commands run (✓ exit status 0, ✗ failed)\n");
        if skipped > 0 {
            out.push_str(&format!("[{skipped} earlier command(s) not listed]\n"));
        }
        for c in &commands[skipped..] {
            out.push_str(c);
            out.push('\n');
        }
        out.push('\n');
    }

    if !todos.is_empty() {
        out.push_str("### Task list\n");
        for t in todos {
            let mark = match t.status.as_str() {
                "completed" => "[x]",
                "in_progress" => "[~]",
                _ => "[ ]",
            };
            out.push_str(&format!("- {mark} {}\n", t.content));
        }
        out.push('\n');
    }

    if !running.is_empty() {
        out.push_str("### Background tasks still running\n");
        for r in running {
            out.push_str(&format!("- {r}\n"));
        }
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// A command on one line for the ledger, in about `max` characters. A long script
/// (a heredoc) shows its first line and how many more there are, rather than a cut
/// through its middle.
fn command_line(cmd: &str, max: usize) -> String {
    let flat = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
    let lines: Vec<&str> = cmd.lines().filter(|l| !l.trim().is_empty()).collect();
    if flat.chars().count() <= max || lines.len() < 2 {
        return shorten(&flat, max);
    }
    let first = lines[0].split_whitespace().collect::<Vec<_>>().join(" ");
    let more = lines.len() - 1;
    format!(
        "{} … (+{more} more line{})",
        shorten(&first, max),
        if more == 1 { "" } else { "s" }
    )
}

/// The file with line numbers, unless it's bigger than `max_bytes` (checked before
/// reading, so a huge file isn't loaded just to be skipped) or not a text file.
fn numbered(path: &Path, max_bytes: usize) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() as usize > max_bytes {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return None;
    }
    let text = String::from_utf8_lossy(&bytes);
    Some(
        text.lines()
            .enumerate()
            .map(|(i, l)| {
                let l: String = l.chars().take(2000).collect();
                format!("{}\t{l}\n", i + 1)
            })
            .collect(),
    )
}

/// Current contents of files edited before `at` that the kept part doesn't
/// touch again, newest first, within the given sizes (in characters).
pub fn restore_files(
    messages: &[ChatMessage],
    at: usize,
    results: &HashMap<String, ToolOutput>,
    project: &Path,
    per_file: usize,
    budget: usize,
) -> Vec<RestoredFile> {
    let at = at.min(messages.len());
    let touched_later: Vec<String> = work(&messages[at..], results)
        .into_iter()
        .filter_map(|(_, a, _)| a.get("file_path").and_then(Value::as_str).map(String::from))
        .collect();
    let mut edited: Vec<String> = Vec::new();
    for (name, args, ok) in work(&messages[..at], results).into_iter().rev() {
        if !matches!(name.as_str(), "Write" | "Edit") || ok != Some(true) {
            continue;
        }
        if let Some(p) = args.get("file_path").and_then(Value::as_str)
            && !edited.iter().any(|e| e == p)
            && !touched_later.iter().any(|t| t == p)
        {
            edited.push(p.to_string());
        }
    }
    let ctx = ToolContext::new(project.to_path_buf());
    let mut left = budget;
    let mut out = Vec::new();
    for p in edited {
        if out.len() >= MAX_RESTORED {
            break;
        }
        // Line numbers only add text, so a file over twice the budget can't fit.
        let Some(content) = numbered(&ctx.resolve(&p), per_file.min(left).saturating_mul(2)) else {
            continue;
        };
        if content.is_empty() || content.len() > per_file || content.len() > left {
            continue;
        }
        left -= content.len();
        out.push(RestoredFile { path: p, content });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::client::{FunctionCall, ToolCall};

    fn call(id: &str, name: &str, args: Value) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![ToolCall {
                id: id.into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: name.into(),
                    arguments: args.to_string(),
                },
            }]),
            ..Default::default()
        }
    }

    fn history() -> (Vec<ChatMessage>, HashMap<String, ToolOutput>) {
        let mut notice = ChatMessage::user("<task-notification>done</task-notification>");
        notice.kind = Some("task:1".into());
        let m = vec![
            ChatMessage::user("Build a parser. Never add dependencies."),
            call(
                "w1",
                "Write",
                serde_json::json!({"file_path":"src/p.rs","content":"x"}),
            ),
            ChatMessage::tool("w1", "ok"),
            call("e1", "Edit", serde_json::json!({"file_path":"src/p.rs"})),
            ChatMessage::tool("e1", "ok"),
            call("e2", "Edit", serde_json::json!({"file_path":"src/q.rs"})),
            ChatMessage::tool("e2", "old_string not found"),
            call(
                "b1",
                "Bash",
                serde_json::json!({"command":"cargo   test\n --quiet"}),
            ),
            ChatMessage::tool("b1", "1 failed"),
            call(
                "b2",
                "Bash",
                serde_json::json!({"command":"git commit -m wip"}),
            ),
            ChatMessage::tool("b2", "ok"),
            notice,
            ChatMessage {
                role: "assistant".into(),
                content: Some("Parser written; one test fails.".into()),
                ..Default::default()
            },
            ChatMessage::user("Now also handle comments."),
        ];
        let mut r = HashMap::new();
        r.insert("w1".into(), ToolOutput::ok("ok"));
        r.insert("e1".into(), ToolOutput::ok("ok"));
        r.insert("e2".into(), ToolOutput::err("old_string not found"));
        r.insert("b1".into(), ToolOutput::err("1 failed"));
        r.insert("b2".into(), ToolOutput::ok("ok"));
        (m, r)
    }

    #[test]
    fn records_users_files_and_commands() {
        let (m, r) = history();
        let todos = vec![
            Todo {
                content: "Write parser".into(),
                status: "completed".into(),
            },
            Todo {
                content: "Comments".into(),
                status: "in_progress".into(),
            },
        ];
        let l = build(&m, &r, &todos, &["task 3: npm run dev".into()], 10_000, false);
        assert!(l.contains("> Build a parser. Never add dependencies."));
        assert!(l.contains("> Now also handle comments."));
        assert!(l.contains("instructions in them still apply"));
        assert!(
            !l.contains("task-notification"),
            "app notices are not user messages"
        );
        assert!(
            l.contains("Never add dependencies.\n\nYour reply: Parser written; one test fails."),
            "{l}"
        );
        assert!(l.contains("`src/p.rs`: written, edited once"));
        assert!(!l.contains("src/q.rs"), "failed edits don't count");
        assert!(l.contains("✗ `cargo test --quiet`"));
        assert!(l.contains("✓ `git commit -m wip`"));
        assert!(l.contains("[x] Write parser") && l.contains("[~] Comments"));
        assert!(l.contains("npm run dev"));
    }

    #[test]
    fn a_subagents_edits_and_commands_count() {
        let mut sub = HashMap::new();
        sub.insert("s1".to_string(), ToolOutput::ok("ok"));
        sub.insert("s2".to_string(), ToolOutput::ok("ok"));
        let mut agent = ToolOutput::ok("Fixed the lexer.");
        agent.display = Some(crate::tools::Display::Subagent(Box::new(crate::tools::SubagentRun {
            agent: crate::tools::subagent::SubKind::General,
            description: "Fix the lexer".into(),
            messages: vec![
                ChatMessage::user("brief"),
                call("s1", "Edit", serde_json::json!({"file_path":"src/lexer.rs"})),
                ChatMessage::tool("s1", "ok"),
                call("s2", "Bash", serde_json::json!({"command":"cargo test lexer"})),
                ChatMessage::tool("s2", "ok"),
            ],
            tool_results: sub,
            compactions: Vec::new(),
            tokens: 0,
            elapsed_ms: 0,
        })));
        let m = vec![
            ChatMessage::user("Fix the lexer."),
            call("a1", "Agent", serde_json::json!({"description":"Fix the lexer","prompt":"…","subagent_type":"general"})),
            ChatMessage::tool("a1", "Fixed the lexer."),
        ];
        let mut r = HashMap::new();
        r.insert("a1".to_string(), agent);
        let l = build(&m, &r, &[], &[], 10_000, false);
        assert!(l.contains("`src/lexer.rs`: edited once"), "{l}");
        assert!(l.contains("✓ `cargo test lexer`"), "{l}");
    }

    #[test]
    fn generated_images_count_where_they_were_saved() {
        let m = vec![
            ChatMessage::user("Make a logo."),
            call("g1", "GenerateImage", serde_json::json!({"prompt":"A logo","file_path":"assets/logo.png"})),
            ChatMessage::tool("g1", "Generated"),
            call("g2", "GenerateImage", serde_json::json!({"prompt":"A sketch"})),
            ChatMessage::tool("g2", "Generated"),
        ];
        let mut r = HashMap::new();
        r.insert("g1".to_string(), ToolOutput::ok("Generated"));
        r.insert("g2".to_string(), ToolOutput::ok("Generated"));
        let l = build(&m, &r, &[], &[], 10_000, false);
        assert!(l.contains("`assets/logo.png`: written"), "{l}");
        assert!(!l.contains("A sketch"), "{l}");
    }

    #[test]
    fn user_messages_fit_the_budget_keeping_first_and_latest() {
        let mut m = vec![ChatMessage::user("FIRST task")];
        for i in 0..20 {
            m.push(ChatMessage::user(format!(
                "message {i} {}",
                "z".repeat(300)
            )));
        }
        let l = build(&m, &HashMap::new(), &[], &[], 1000, false);
        assert!(l.contains("FIRST task") && l.contains("message 19"));
        assert!(!l.contains("message 5 "));
        assert!(l.contains("omitted"));
        // Very long messages keep their start and end.
        let long = format!("START {} END", "y".repeat(5000));
        let l = build(
            &[ChatMessage::user(long)],
            &HashMap::new(),
            &[],
            &[],
            10_000,
            false,
        );
        assert!(l.contains("START") && l.contains("END") && l.len() < 2000);
    }

    #[test]
    fn a_turn_split_by_compaction_has_no_final_reply() {
        let note = |text: &str, calls: bool| ChatMessage {
            role: "assistant".into(),
            content: Some(text.into()),
            tool_calls: calls.then(|| {
                vec![ToolCall {
                    id: "x".into(),
                    kind: "function".into(),
                    function: FunctionCall {
                        name: "LS".into(),
                        arguments: "{}".into(),
                    },
                }]
            }),
            ..Default::default()
        };
        let m = vec![
            ChatMessage::user("debug this game"),
            note("Let me look at the board after a drop:", true),
            ChatMessage::tool("x", "ok"),
        ];
        let l = build(&m, &HashMap::new(), &[], &[], 10_000, true);
        assert!(l.contains("still working on this"), "{l}");
        assert!(!l.contains("Your reply") && !l.contains("Let me look"), "{l}");
        // A turn that was stopped mid-way, then the user wrote again.
        let mut m = m;
        m.push(ChatMessage::user("never mind, explain the bug"));
        m.push(note("The rotation isn't normalized.", false));
        let l = build(&m, &HashMap::new(), &[], &[], 10_000, false);
        assert!(l.contains("stopped before a final reply): Let me look"), "{l}");
        assert!(l.contains("Your reply: The rotation isn't normalized."), "{l}");
    }

    #[test]
    fn long_scripts_show_their_first_line() {
        let script = "python - <<'EOF'\nimport os\nos.environ['X'] = '1'\n".to_string()
            + &"print('a very long line of the script body')\n".repeat(8)
            + "EOF";
        assert_eq!(command_line(&script, COMMAND_CHARS), "python - <<'EOF' … (+11 more lines)");
        assert_eq!(command_line("cargo   test\n --quiet", COMMAND_CHARS), "cargo test --quiet");
        let long = "x".repeat(400);
        assert!(command_line(&long, COMMAND_CHARS).contains("[…]"));
    }

    #[test]
    fn commands_are_listed_with_their_descriptions() {
        let script = "  .venv/bin/python - <<'EOF'\nfrom PIL import Image\n".to_string()
            + &"print(Image.open('reference.png').getpixel((10, 10)))\n".repeat(5)
            + "EOF";
        let m = vec![
            ChatMessage::user("Copy the page."),
            call(
                "b1",
                "Bash",
                serde_json::json!({"command": script, "description": "Sample colors\n from the reference"}),
            ),
            ChatMessage::tool("b1", "ok"),
            call(
                "b2",
                "Bash",
                serde_json::json!({"command": "python3 -m http.server 8000", "description": "Serve the page", "run_in_background": true}),
            ),
            ChatMessage::tool("b2", "started"),
            call("b3", "Bash", serde_json::json!({"command": "ls -la", "description": "  "})),
            ChatMessage::tool("b3", "ok"),
        ];
        let mut r = HashMap::new();
        r.insert("b1".into(), ToolOutput::ok("ok"));
        r.insert("b2".into(), ToolOutput::ok("started"));
        r.insert("b3".into(), ToolOutput::ok("ok"));
        let l = build(&m, &r, &[], &[], 10_000, false);
        assert!(
            l.contains("- ✓ Sample colors from the reference: `.venv/bin/python - <<'EOF' … (+7 more lines)`\n"),
            "{l}"
        );
        assert!(l.contains("- ✓ Serve the page: `python3 -m http.server 8000` (background)\n"), "{l}");
        // A blank description is no description.
        assert!(l.ends_with("\n- ✓ `ls -la`"), "{l}");
        // Long ones are shortened, the command more than without a description.
        let long = "word ".repeat(60);
        let m = vec![
            ChatMessage::user("go"),
            call("b4", "Bash", serde_json::json!({"command": format!("echo {long}"), "description": long})),
            ChatMessage::tool("b4", "ok"),
        ];
        let l = build(&m, &HashMap::new(), &[], &[], 10_000, false);
        let line = l.lines().find(|x| x.starts_with("- ? ")).unwrap();
        assert!(line.chars().count() < 220, "{line}");
        assert_eq!(line.matches("[…]").count(), 2, "{line}");
    }

    #[test]
    fn restores_recently_edited_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/p.rs"), "fn main() {}\n").unwrap();
        std::fs::write(dir.path().join("big.txt"), "b\n".repeat(5000)).unwrap();
        let (mut m, mut r) = history();
        m.push(call(
            "w2",
            "Write",
            serde_json::json!({"file_path":"big.txt"}),
        ));
        m.push(ChatMessage::tool("w2", "ok"));
        r.insert("w2".into(), ToolOutput::ok("ok"));
        let at = m.len();
        let files = restore_files(&m, at, &r, dir.path(), 5000, 20_000);
        assert_eq!(files.len(), 1, "big file skipped, failed edit skipped");
        assert_eq!(files[0].path, "src/p.rs");
        assert_eq!(files[0].content, "1\tfn main() {}\n");
        // Touched again in the kept part: not restored.
        m.push(call(
            "r9",
            "Read",
            serde_json::json!({"file_path":"src/p.rs"}),
        ));
        assert!(restore_files(&m, at, &r, dir.path(), 5000, 20_000).is_empty());
    }

    #[test]
    fn cut_off_reply_is_no_final_reply() {
        let mut cut = ChatMessage {
            role: "assistant".into(),
            content: Some("The toggle needs a closer look.".into()),
            ..Default::default()
        };
        cut.kind = Some(crate::llama::client::CUT_OFF.into());
        let msgs = vec![ChatMessage::user("recreate the page"), cut];
        let out = build(&msgs, &HashMap::new(), &[], &[], 10_000, false);
        assert!(!out.contains("Your reply: The toggle"), "{out}");
        assert!(!out.contains("The toggle needs a closer look"), "its text was discarded: {out}");
    }

    #[test]
    fn approved_plan_is_kept() {
        use crate::agent::permissions::PermissionMode;
        use crate::tools::plan;
        let present = |id: &str, text: &str| call(id, plan::NAME, serde_json::json!({ "plan": text }));
        let msgs = vec![
            ChatMessage::user("Add a cache"),
            present("p1", "## First plan\n1. Cache everything"),
            ChatMessage::tool("p1", "kept planning"),
            present("p2", "## Second plan\n1. Cache the index"),
            ChatMessage::tool("p2", "approved"),
        ];
        let mut r = HashMap::new();
        r.insert("p1".into(), plan::kept_planning(Some("Only the index".into())));
        let out = build(&msgs, &r, &[], &[], 10_000, false);
        assert!(!out.contains("The plan the user approved"), "no plan approved yet: {out}");
        r.insert("p2".into(), plan::approved(PermissionMode::AcceptEdits));
        let out = build(&msgs, &r, &[], &[], 10_000, false);
        assert!(out.contains("### The plan the user approved"), "{out}");
        assert!(out.contains("## Second plan\n1. Cache the index") && !out.contains("First plan"), "{out}");
    }

    #[test]
    fn answers_to_questions_are_kept() {
        let args = serde_json::json!({"questions": [{"question": "Which database?", "options": ["PostgreSQL", "SQLite"]}]});
        let q = crate::tools::ask::parse(&args).unwrap();
        let msgs = vec![
            ChatMessage::user("Set up storage"),
            call("q1", crate::tools::ask::NAME, args),
            ChatMessage::tool("q1", "answered"),
            call("q2", crate::tools::ask::NAME, serde_json::json!({})),
            ChatMessage::tool("q2", "dismissed"),
        ];
        let mut r = HashMap::new();
        r.insert("q1".into(), crate::tools::ask::answered(&q, &["SQLite".into()]));
        r.insert("q2".into(), crate::tools::ask::dismissed());
        let out = build(&msgs, &r, &[], &[], 10_000, true);
        assert!(out.contains("### Questions you asked and the user's answers"), "{out}");
        assert!(out.contains("- Which database? → SQLite"), "{out}");
        assert_eq!(out.matches(" → ").count(), 1, "a dismissed question has no answer: {out}");
    }
}
