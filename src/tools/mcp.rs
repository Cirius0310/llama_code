//! `llama_code mcp`: WebFetch and WebSearch for other agents (Qwen Code, Claude
//! Code, …) as an MCP server on stdin and stdout (JSON-RPC 2.0, one message per
//! line). The tools run as in the app ([`super::execute`]) with its Settings → Web:
//! the user's Chrome through the extension (opened when it is closed), the separate
//! Chrome, the other search engines when Google in that Chrome isn't there.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use super::ToolOutput;

/// The tools served, by their names in the app.
pub const TOOLS: [&str; 2] = ["WebFetch", "WebSearch"];

/// Protocol revisions this server speaks, newest first. A client asking for one of
/// them gets it; any other gets the newest (the client then decides).
const PROTOCOLS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// What to do with one message from the client.
#[derive(Debug, PartialEq)]
enum Step {
    /// Send this reply now.
    Answer(Value),
    /// Run this tool and answer request `id` when it is done.
    Call { id: Value, name: String, args: Value },
    /// The client gave up on request `id`.
    Cancel(Value),
    /// A notification or a reply: nothing to answer.
    Nothing,
}

fn result(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn error(id: Value, code: i64, message: &str) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
}

/// The served tools as MCP lists them: the app's own descriptions and schemas.
fn tool_list() -> Vec<Value> {
    super::definitions(false)
        .into_iter()
        .filter_map(|d| {
            let f = d.get("function")?;
            let name = f.get("name")?.as_str()?;
            TOOLS.contains(&name).then(|| {
                json!({
                    "name": name,
                    "title": if name == "WebFetch" { "Web fetch" } else { "Web search" },
                    "description": f["description"],
                    "inputSchema": f["parameters"],
                    "annotations": { "readOnlyHint": true, "destructiveHint": false, "openWorldHint": true },
                })
            })
        })
        .collect()
}

fn step(msg: &Value) -> Step {
    let method = msg.get("method").and_then(Value::as_str);
    let params = msg.get("params").cloned().unwrap_or(Value::Null);
    let Some(id) = msg.get("id").cloned() else {
        return match method {
            Some("notifications/cancelled") => Step::Cancel(params["requestId"].clone()),
            _ => Step::Nothing,
        };
    };
    match method {
        Some("initialize") => {
            let asked = params["protocolVersion"].as_str().unwrap_or("");
            let version = PROTOCOLS.iter().find(|v| **v == asked).unwrap_or(&PROTOCOLS[0]);
            Step::Answer(result(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": { "tools": { "listChanged": false } },
                    "serverInfo": { "name": "llama-code", "title": "Llama Code", "version": env!("CARGO_PKG_VERSION") },
                }),
            ))
        }
        Some("ping") => Step::Answer(result(id, json!({}))),
        Some("tools/list") => Step::Answer(result(id, json!({ "tools": tool_list() }))),
        Some("tools/call") => {
            let name = params["name"].as_str().unwrap_or_default();
            if !TOOLS.contains(&name) {
                return Step::Answer(error(id, -32602, &format!("Unknown tool: {name}")));
            }
            let args = match params.get("arguments") {
                Some(a) if !a.is_null() => a.clone(),
                _ => json!({}),
            };
            Step::Call { id, name: name.to_string(), args }
        }
        // A reply to something this server never asks.
        None => Step::Nothing,
        Some(_) => Step::Answer(error(id, -32601, "Method not found")),
    }
}

/// A tool's output as an MCP tool result: its text, then the images it attached
/// (WebFetch of a picture), which the app keeps as data URLs.
fn call_result(out: &ToolOutput) -> Value {
    let mut content = vec![json!({ "type": "text", "text": out.content })];
    for url in &out.images {
        if let Some((mime, data)) = url.strip_prefix("data:").and_then(|u| u.split_once(";base64,")) {
            content.push(json!({ "type": "image", "data": data, "mimeType": mime }));
        }
    }
    json!({ "content": content, "isError": out.is_error })
}

/// Keep the real stdout for the protocol and point descriptor 1 at stderr, so
/// nothing else written there (a child process, a stray print) breaks a message.
fn protocol_output() -> std::io::Result<std::fs::File> {
    use std::os::fd::FromRawFd;
    // SAFETY: plain descriptor calls; the duplicate is owned by the File alone.
    unsafe {
        let fd = libc::fcntl(1, libc::F_DUPFD_CLOEXEC, 3);
        if fd < 0 || libc::dup2(2, 1) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(std::fs::File::from_raw_fd(fd))
    }
}

/// Serve until the client closes stdin. Tool calls run side by side; a call the
/// client cancels is stopped and gets no answer, as MCP asks.
pub async fn serve() -> anyhow::Result<()> {
    let mut out = tokio::fs::File::from_std(protocol_output()?);
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            let mut line = msg.to_string();
            line.push('\n');
            if out.write_all(line.as_bytes()).await.is_err() || out.flush().await.is_err() {
                break;
            }
        }
    });
    let running: Arc<Mutex<HashMap<String, CancellationToken>>> = Arc::default();
    let project = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        let msgs = match serde_json::from_str::<Value>(&line) {
            Ok(Value::Array(batch)) => batch,
            Ok(msg) => vec![msg],
            Err(e) => {
                let _ = tx.send(error(Value::Null, -32700, &format!("Parse error: {e}")));
                continue;
            }
        };
        for msg in msgs {
            match step(&msg) {
                Step::Answer(reply) => {
                    let _ = tx.send(reply);
                }
                Step::Call { id, name, args } => {
                    let cancel = CancellationToken::new();
                    running.lock().unwrap().insert(id.to_string(), cancel.clone());
                    let (tx, running, project) = (tx.clone(), running.clone(), project.clone());
                    tokio::spawn(async move {
                        let mut ctx = super::ToolContext::new(project);
                        ctx.cancel = cancel.clone();
                        let out = super::execute(&name, &args.to_string(), &ctx).await;
                        running.lock().unwrap().remove(&id.to_string());
                        if !cancel.is_cancelled() {
                            let _ = tx.send(result(id, call_result(&out)));
                        }
                    });
                }
                Step::Cancel(id) => {
                    if let Some(c) = running.lock().unwrap().get(&id.to_string()) {
                        c.cancel();
                    }
                }
                Step::Nothing => {}
            }
        }
    }
    // The client is gone: stop what still runs and leave at once (the separate
    // Chrome ends with this process; the user's Chrome is the native host's to close).
    for c in running.lock().unwrap().values() {
        c.cancel();
    }
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_answers_the_clients_revision_or_the_newest() {
        let init = |v: &str| step(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":v,"capabilities":{},"clientInfo":{"name":"t","version":"1"}}}));
        let Step::Answer(r) = init("2025-06-18") else { panic!() };
        assert_eq!(r["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(r["result"]["serverInfo"]["name"], "llama-code");
        assert!(r["result"]["capabilities"]["tools"].is_object());
        let Step::Answer(r) = init("2099-01-01") else { panic!() };
        assert_eq!(r["result"]["protocolVersion"], PROTOCOLS[0]);
    }

    #[test]
    fn lists_the_apps_web_tools_with_their_schemas() {
        let Step::Answer(r) = step(&json!({"jsonrpc":"2.0","id":"a","method":"tools/list"})) else { panic!() };
        assert_eq!(r["id"], "a");
        let tools = r["result"]["tools"].as_array().unwrap();
        let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["WebFetch", "WebSearch"]);
        assert_eq!(tools[0]["inputSchema"]["required"], json!(["urls"]));
        assert_eq!(tools[1]["inputSchema"]["required"], json!(["query"]));
        assert!(tools[0]["description"].as_str().unwrap().contains("Chrome"));
        assert_eq!(tools[1]["annotations"]["readOnlyHint"], true);
    }

    #[test]
    fn calls_only_the_served_tools() {
        let call = |name: &str, args: Value| step(&json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":name,"arguments":args}}));
        assert_eq!(
            call("WebSearch", json!({"query":"herons"})),
            Step::Call { id: json!(7), name: "WebSearch".into(), args: json!({"query":"herons"}) }
        );
        assert_eq!(
            call("WebFetch", Value::Null),
            Step::Call { id: json!(7), name: "WebFetch".into(), args: json!({}) }
        );
        let Step::Answer(r) = call("Bash", json!({"command":"rm -rf /"})) else { panic!() };
        assert_eq!(r["error"]["code"], -32602);
    }

    #[test]
    fn notifications_and_unknown_methods() {
        assert_eq!(step(&json!({"jsonrpc":"2.0","method":"notifications/initialized"})), Step::Nothing);
        assert_eq!(
            step(&json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":3}})),
            Step::Cancel(json!(3))
        );
        assert_eq!(step(&json!({"jsonrpc":"2.0","id":2,"result":{}})), Step::Nothing);
        let Step::Answer(r) = step(&json!({"jsonrpc":"2.0","id":4,"method":"ping"})) else { panic!() };
        assert_eq!(r["result"], json!({}));
        let Step::Answer(r) = step(&json!({"jsonrpc":"2.0","id":5,"method":"resources/list"})) else { panic!() };
        assert_eq!(r["error"]["code"], -32601);
    }

    #[test]
    fn tool_output_becomes_text_and_images() {
        let mut out = ToolOutput::ok("URL: https://example.com/heron.png");
        out.images = vec!["data:image/png;base64,iVBORw0KGgo=".into(), "not a data url".into()];
        let r = call_result(&out);
        assert_eq!(r["isError"], false);
        assert_eq!(r["content"][0], json!({"type":"text","text":"URL: https://example.com/heron.png"}));
        assert_eq!(r["content"][1], json!({"type":"image","data":"iVBORw0KGgo=","mimeType":"image/png"}));
        assert_eq!(r["content"].as_array().unwrap().len(), 2);
        assert_eq!(call_result(&ToolOutput::err("Blocked"))["isError"], true);
    }
}
