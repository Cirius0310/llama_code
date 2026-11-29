//! Running a graph on ComfyUI over its HTTP API, following it on its websocket.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use futures::StreamExt;
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message;
use tokio_util::sync::CancellationToken;

use super::workflow;

/// What a websocket message says about the prompt being run.
#[derive(Debug, PartialEq)]
pub enum Event {
    /// Progress to show ("Loading the image model", "Step 12/25").
    Progress(String),
    Done,
    Failed(String),
    Interrupted,
}

/// Read one of ComfyUI's websocket messages (`{"type", "data"}`) about `prompt_id`.
pub fn event(v: &Value, prompt_id: &str) -> Option<Event> {
    let data = v.get("data")?;
    // Messages about another prompt (or none, like "status") don't matter.
    if data.get("prompt_id").and_then(Value::as_str).is_some_and(|p| p != prompt_id) {
        return None;
    }
    let mine = data.get("prompt_id").and_then(Value::as_str) == Some(prompt_id);
    match v.get("type")?.as_str()? {
        "executing" if mine => match data.get("node").and_then(Value::as_str) {
            None => Some(Event::Done),
            Some(node) => workflow::stage(node).map(|s| Event::Progress(s.to_string())),
        },
        "progress" => {
            let (n, max) = (data.get("value")?.as_u64()?, data.get("max")?.as_u64()?);
            Some(Event::Progress(format!("Step {n}/{max}")))
        }
        "execution_success" if mine => Some(Event::Done),
        "execution_interrupted" if mine => Some(Event::Interrupted),
        "execution_error" if mine => {
            let msg = data.get("exception_message").and_then(Value::as_str).unwrap_or("unknown error");
            let node = data.get("node_type").and_then(Value::as_str).unwrap_or("a node");
            Some(Event::Failed(format!("ComfyUI failed in {node}: {}", msg.trim())))
        }
        _ => None,
    }
}

/// The error ComfyUI gave for a prompt it refused (`POST /prompt` → 400).
pub fn refusal(body: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(m) = body.pointer("/error/message").and_then(Value::as_str) {
        parts.push(m.to_string());
    }
    if let Some(nodes) = body.get("node_errors").and_then(Value::as_object) {
        for n in nodes.values() {
            let class = n.get("class_type").and_then(Value::as_str).unwrap_or("node");
            for e in n.get("errors").and_then(Value::as_array).into_iter().flatten() {
                let msg = e.get("message").and_then(Value::as_str).unwrap_or("");
                let details = e.get("details").and_then(Value::as_str).unwrap_or("");
                parts.push(format!("{class}: {msg} {details}").trim().to_string());
            }
        }
    }
    if parts.is_empty() {
        body.to_string()
    } else {
        parts.join("; ")
    }
}

/// Run `graph` on the ComfyUI at `url` and return the PNG of its output node.
/// Cancelling interrupts the run. `progress` gets what ComfyUI is doing.
pub async fn generate(
    url: &str,
    graph: &Value,
    mut progress: impl FnMut(String),
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let client = reqwest::Client::new();
    let client_id = uuid::Uuid::new_v4().to_string();
    let ws_url = format!("{}/ws?clientId={client_id}", url.replacen("http", "ws", 1));
    let (ws, _) = tokio::time::timeout(Duration::from_secs(20), tokio_tungstenite::connect_async(ws_url))
        .await
        .map_err(|_| anyhow!("connecting to ComfyUI timed out"))?
        .context("connecting to ComfyUI")?;
    let (_sink, mut stream) = ws.split();

    let resp = client
        .post(format!("{url}/prompt"))
        .json(&json!({"prompt": graph, "client_id": client_id}))
        .send()
        .await
        .context("sending the prompt to ComfyUI")?;
    let status = resp.status();
    let body: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        bail!("ComfyUI refused the prompt: {}", refusal(&body));
    }
    let prompt_id = body
        .get("prompt_id")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("ComfyUI gave no prompt id: {body}"))?
        .to_string();

    loop {
        let msg = tokio::select! {
            m = stream.next() => m,
            _ = cancel.cancelled() => {
                let _ = client.post(format!("{url}/interrupt")).json(&json!({"prompt_id": prompt_id}))
                    .timeout(Duration::from_secs(5)).send().await;
                return Err(anyhow::Error::new(crate::llama::server::Cancelled));
            }
        };
        let Some(msg) = msg else {
            bail!("ComfyUI closed the connection while making the image");
        };
        let Message::Text(text) = msg.context("reading from ComfyUI")? else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(text.as_str()) else {
            continue;
        };
        match event(&v, &prompt_id) {
            Some(Event::Progress(p)) => progress(p),
            Some(Event::Done) => break,
            Some(Event::Failed(e)) => bail!(e),
            Some(Event::Interrupted) => bail!("ComfyUI interrupted the run"),
            None => {}
        }
    }

    let history: Value = client
        .get(format!("{url}/history/{prompt_id}"))
        .send()
        .await?
        .json()
        .await
        .context("reading ComfyUI's history")?;
    let image = history
        .pointer(&format!("/{prompt_id}/outputs/{}/images/0", workflow::OUTPUT_NODE))
        .ok_or_else(|| anyhow!("ComfyUI finished without an image"))?;
    let field = |k: &str| image.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let (filename, subfolder, kind) = (field("filename"), field("subfolder"), field("type"));
    let resp = client
        .get(format!("{url}/view"))
        .query(&[("filename", &filename), ("subfolder", &subfolder), ("type", &kind)])
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("fetching the image from ComfyUI failed: {}", resp.status());
    }
    let bytes = resp.bytes().await?.to_vec();
    // The app keeps its own copy; ComfyUI's output folder would only fill up.
    if super::external_url().is_none() && kind == "output" {
        let _ = std::fs::remove_file(super::base_dir().join("output").join(&subfolder).join(&filename));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn websocket_messages_become_progress() {
        let ev = |v: Value| event(&v, "p1");
        assert_eq!(
            ev(json!({"type": "executing", "data": {"node": "2", "prompt_id": "p1"}})),
            Some(Event::Progress("Loading the text encoder".into()))
        );
        assert_eq!(
            ev(json!({"type": "progress", "data": {"value": 12, "max": 25, "prompt_id": "p1", "node": "7"}})),
            Some(Event::Progress("Step 12/25".into()))
        );
        assert_eq!(ev(json!({"type": "executing", "data": {"node": null, "prompt_id": "p1"}})), Some(Event::Done));
        assert_eq!(ev(json!({"type": "execution_success", "data": {"prompt_id": "p1"}})), Some(Event::Done));
        assert_eq!(
            ev(json!({"type": "execution_error", "data": {"prompt_id": "p1", "node_type": "KSampler",
                "exception_message": "CUDA out of memory\n"}})),
            Some(Event::Failed("ComfyUI failed in KSampler: CUDA out of memory".into()))
        );
        assert_eq!(ev(json!({"type": "execution_interrupted", "data": {"prompt_id": "p1"}})), Some(Event::Interrupted));
        // Other prompts and queue status don't count.
        assert_eq!(ev(json!({"type": "executing", "data": {"node": null, "prompt_id": "p2"}})), None);
        assert_eq!(ev(json!({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 0}}}})), None);
    }

    #[test]
    fn refused_prompts_say_why() {
        let body = json!({
            "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation"},
            "node_errors": {"1": {"class_type": "UNETLoader", "errors": [
                {"message": "Value not in list", "details": "unet_name: 'x.safetensors' not in []"}]}}
        });
        assert_eq!(
            refusal(&body),
            "Prompt outputs failed validation; UNETLoader: Value not in list unet_name: 'x.safetensors' not in []"
        );
    }
}
