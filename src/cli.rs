//! Command-line entry points (headless agent, build, model management).

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand};
use tokio_util::sync::CancellationToken;

use crate::agent::permissions::PermissionMode;
use crate::agent::{self, AgentEvent, AgentRun, PermissionReply};
use crate::config::Config;
use crate::llama::build;
use crate::llama::client::ChatMessage;
use crate::llama::server::{ServerHandle, ServerSpec, model_alias};
use crate::models::{download, hf};
use crate::tools::{self, ToolContext};

#[derive(Parser, Debug)]
#[command(
    name = "llama_code",
    version,
    about = "Local coding agent powered by llama.cpp"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run the agent without the GUI and print the transcript.
    Run {
        /// The prompt to send.
        prompt: String,
        /// Project directory (default: current directory).
        #[arg(long)]
        cwd: Option<PathBuf>,
        /// Model GGUF path (default: from config).
        #[arg(long)]
        model: Option<PathBuf>,
        /// Permission mode: ask, accept_edits, plan, bypass. In `ask` mode prompts on stdin.
        #[arg(long, default_value = "bypass")]
        mode: String,
    },
    /// Fetch and build the latest llama.cpp commit.
    Build,
    /// Show installed vs latest llama.cpp commit.
    Status,
    /// List local GGUF models.
    Models,
    /// Search Hugging Face for GGUF repos.
    Search { query: String },
    /// List quantizations in a repo, or download one (`--quant Q4_K_M`).
    Download {
        repo: String,
        #[arg(long)]
        quant: Option<String>,
        /// Make the downloaded model the default in config.
        #[arg(long)]
        select: bool,
    },
}

pub async fn main(cmd: Command) -> Result<()> {
    match cmd {
        Command::Run {
            prompt,
            cwd,
            model,
            mode,
        } => run_headless(prompt, cwd, model, &mode).await,
        Command::Build => {
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let printer = tokio::spawn(async move {
                while let Some(line) = rx.recv().await {
                    println!("{line}");
                }
            });
            let sha = build::build_latest(tx, CancellationToken::new()).await;
            let _ = printer.await;
            println!("installed {}", sha?);
            Ok(())
        }
        Command::Status => {
            println!(
                "installed: {}",
                build::installed_sha().unwrap_or_else(|| "none".into())
            );
            println!("latest:    {}", build::remote_head().await?);
            println!("backend:   {}", build::detect_backend().label());
            Ok(())
        }
        Command::Models => {
            for m in download::local_models() {
                println!(
                    "{:>10}  {}  [{}]",
                    download::human_size(m.size),
                    m.path.display(),
                    m.source
                );
            }
            Ok(())
        }
        Command::Search { query } => {
            for r in hf::search(&query).await? {
                println!("{:<60} {:>10} downloads", r.id, r.downloads);
            }
            Ok(())
        }
        Command::Download {
            repo,
            quant,
            select,
        } => {
            let variants = hf::list_variants(&repo).await?;
            let Some(q) = quant else {
                for v in variants {
                    println!(
                        "{:<50} {:>10}  ({} file(s))",
                        v.label,
                        download::human_size(v.total_size),
                        v.files.len()
                    );
                }
                return Ok(());
            };
            let v = variants
                .iter()
                .find(|v| v.label.to_lowercase().ends_with(&q.to_lowercase()))
                .or_else(|| {
                    variants
                        .iter()
                        .find(|v| v.label.to_lowercase().contains(&q.to_lowercase()))
                })
                .ok_or_else(|| anyhow!("no variant matching {q}"))?;
            println!(
                "Downloading {} ({})",
                v.label,
                download::human_size(v.total_size)
            );
            let cancel = CancellationToken::new();
            let c2 = cancel.clone();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                c2.cancel();
            });
            let mut last = 0u64;
            let path = download::download_variant(v, cancel, |p| {
                let pct = p.downloaded * 100 / p.total.max(1);
                if pct != last {
                    last = pct;
                    print!(
                        "\r{pct:>3}%  {} / {}   ",
                        download::human_size(p.downloaded),
                        download::human_size(p.total)
                    );
                    let _ = std::io::stdout().flush();
                }
            })
            .await?;
            println!("\nSaved to {}", path.display());
            if select {
                let mut cfg = Config::load();
                cfg.model_path = Some(path);
                cfg.save()?;
                println!("Set as default model.");
            }
            Ok(())
        }
    }
}

async fn run_headless(
    prompt: String,
    cwd: Option<PathBuf>,
    model: Option<PathBuf>,
    mode: &str,
) -> Result<()> {
    let mut cfg = Config::load();
    if let Some(m) = model {
        cfg.model_path = Some(m);
    }
    let project = match cwd {
        Some(p) => p,
        None => std::env::current_dir()?,
    }
    .canonicalize()
    .context("project directory")?;
    let binary = build::server_binary()
        .ok_or_else(|| anyhow!("llama.cpp not built; run `llama_code build`"))?;
    let spec = ServerSpec::from_config(binary, &cfg)
        .ok_or_else(|| anyhow!("no model configured; pass --model"))?;
    let handle = ServerHandle::default();
    let info = handle.ensure(&spec, |s| eprintln!("[server] {s}")).await?;

    let ctx = ToolContext::new(project.clone());
    let cancel = ctx.cancel.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        cancel.cancel();
    });
    let mode = PermissionMode::from_key(mode);
    let run = AgentRun {
        n_ctx: info.n_ctx.unwrap_or(cfg.ctx_size as u64),
        compactions: Vec::new(),
        last_tokens: 0,
        base_url: info.base_url,
        system_prompt: agent::system_prompt(&project, &model_alias(&spec.model)),
        messages: vec![ChatMessage::user(prompt)],
        tool_results: HashMap::new(),
        always_allow: Default::default(),
        mode: Arc::new(Mutex::new(mode)),
        temperature: cfg.temperature,
        max_iterations: cfg.max_iterations,
        ctx: ctx.clone(),
    };
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let task = tokio::spawn(agent::run(run, tx));
    let mut failed = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            AgentEvent::ContentDelta(t) => {
                print!("{t}");
                let _ = std::io::stdout().flush();
            }
            AgentEvent::ReasoningDelta(t) => {
                eprint!("\x1b[2m{t}\x1b[0m");
            }
            AgentEvent::AssistantMessage(m) => {
                println!();
                for c in m.tool_calls.unwrap_or_default() {
                    let args = tools::parse_args(&c.function.arguments).unwrap_or_default();
                    println!(
                        "● {}({})",
                        c.function.name,
                        tools::summarize(&c.function.name, &args, Some(&ctx))
                    );
                }
            }
            AgentEvent::PermissionRequest {
                name, args, reply, ..
            } => {
                print!(
                    "Allow {name}({})? [y/N/a=always] ",
                    tools::summarize(&name, &args, Some(&ctx))
                );
                let _ = std::io::stdout().flush();
                let mut line = String::new();
                let _ = std::io::stdin().read_line(&mut line);
                let r = match line.trim() {
                    "y" | "Y" => PermissionReply::Allow,
                    "a" | "A" => PermissionReply::AlwaysAllow,
                    _ => PermissionReply::Deny(None),
                };
                if let Some(tx) = reply.lock().unwrap().take() {
                    let _ = tx.send(r);
                }
            }
            AgentEvent::ToolResult { output, .. } => {
                let mark = if output.is_error { "✗" } else { "⎿" };
                let preview: String = output
                    .content
                    .lines()
                    .take(8)
                    .collect::<Vec<_>>()
                    .join("\n    ");
                println!("  {mark} {preview}");
            }
            AgentEvent::Usage(u) => eprintln!(
                "[usage] prompt={} completion={}",
                u.prompt_tokens, u.completion_tokens
            ),
            AgentEvent::Error(e) => {
                eprintln!("error: {e}");
                failed = true;
            }
            AgentEvent::Finished(r) => {
                if r.cancelled {
                    eprintln!("[interrupted]");
                }
                break;
            }
            AgentEvent::Compacting => eprintln!("[compacting conversation]"),
            AgentEvent::Compacted(c) => eprintln!(
                "[compacted: kept messages from #{}, ~{} -> ~{} tokens]\n--- summary ---\n{}\n---",
                c.at, c.tokens_before, c.tokens_after, c.summary
            ),
            AgentEvent::ToolStart { .. }
            | AgentEvent::ToolCallStreaming(_)
            | AgentEvent::Todos(_) => {}
        }
    }
    let _ = task.await;
    handle.stop().await;
    if failed {
        bail!("agent run failed");
    }
    Ok(())
}
