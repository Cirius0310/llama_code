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
use crate::llama::server::{ServerHandle, ServerSpec};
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
        /// Permission mode: ask, accept_edits, plan, bypass. In `ask` mode prompts on stdin;
        /// in `plan` mode the plan is shown for approval there.
        #[arg(long, default_value = "bypass")]
        mode: String,
        /// Attach an image to the prompt (needs a model with a vision projector).
        #[arg(long)]
        image: Vec<PathBuf>,
        /// Reasoning effort (if the model supports it), e.g. low / high.
        #[arg(long)]
        effort: Option<String>,
        /// Use this OpenRouter model (e.g. `qwen/qwen3-coder`) instead of a local
        /// one. The key comes from OPENROUTER_API_KEY or the app's settings.
        #[arg(long, conflicts_with = "model")]
        openrouter: Option<String>,
        /// Use this installed Strata model (its id, as `strata models` lists it).
        #[arg(long, conflicts_with_all = ["model", "openrouter"])]
        strata: Option<String>,
    },
    /// Get the latest llama.cpp the way Settings → llama.cpp says: the official build
    /// for this computer's graphics card, or compiled here from master.
    Build {
        /// Download the official build, whatever the setting says.
        #[arg(long, conflicts_with = "source")]
        official: bool,
        /// Build from source (needs Git, CMake and a C/C++ compiler), whatever the
        /// setting says.
        #[arg(long)]
        source: bool,
    },
    /// Show the installed llama.cpp and the latest one.
    Status,
    /// Check what the app needs from this system, and print the command that
    /// installs what is missing.
    Doctor,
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
        /// Download the repo's vision projector (mmproj) instead of a model.
        #[arg(long)]
        mmproj: bool,
    },
    /// Install the app for this user: binary in ~/.local/bin, icon, and an
    /// application-menu launcher. Run it from a release build.
    Install,
    /// Remove what `install` added (settings, sessions and models are kept).
    Uninstall,
    /// Run llama-server for the configured model in the foreground, with the
    /// arguments the app uses (for other clients, or as a server several app
    /// instances share through `LLAMA_CODE_SERVER_URL`, as the GUI tests do).
    Serve {
        /// Port to listen on (127.0.0.1).
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Model GGUF path (default: from config).
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// Auto-tune llama-server for the configured model (as Settings → Model →
    /// Auto-tune does): the largest context that keeps generation and prompt
    /// reading at half of full speed or more. Starts llama-server several times;
    /// the GPU must be free (quit the app or unload its model first).
    Tune {
        /// Model GGUF path (default: from config).
        #[arg(long)]
        model: Option<PathBuf>,
        /// Save the result in the config. The app keeps its own copy of the config
        /// while it runs and would write over it: use this with the app closed.
        #[arg(long)]
        save: bool,
        /// Only measure with this many of the tuner's units (tensors) in RAM, each
        /// given count in turn, and print the details (no search, nothing saved).
        #[arg(long)]
        probe: Vec<usize>,
    },
    /// Fetch web pages the way the WebFetch tool does and print what the model sees.
    Fetch {
        urls: Vec<String>,
        /// Character offset into long pages.
        #[arg(long, default_value_t = 0)]
        offset: u64,
        /// Print the response as it came (status, headers, body) instead.
        #[arg(long)]
        raw: bool,
        /// Load the pages in Chrome right away.
        #[arg(long)]
        browser: bool,
    },
    /// Search Google the way the WebSearch tool does (in your Chrome, through the
    /// Llama Code extension) and print what the model sees.
    WebSearch {
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Results page (1 = the first ten results).
        #[arg(long, default_value_t = 1)]
        page: u32,
    },
    /// Set up the Llama Code extension, which lets WebFetch load pages in your own
    /// Chrome, and say whether it is connected.
    SetupChrome,
    /// Run as Chrome's native messaging host for the extension (Chrome starts it).
    #[command(hide = true)]
    NativeHost {
        /// What Chrome passes (the extension's origin).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Show what the app reads from a model file (effort levels, sampling defaults, vision).
    Info {
        /// Model path (default: the configured model).
        model: Option<PathBuf>,
    },
    /// The app's own ComfyUI, which makes images for the GenerateImage tool.
    Comfy {
        #[command(subcommand)]
        action: ComfyCmd,
    },
    /// Strata, the app's own install of it: Control (Strata's tools) and the engine for
    /// this computer's graphics card.
    Strata {
        #[command(subcommand)]
        action: StrataCmd,
    },
    /// OpenRouter as the model source: the API key and the model list.
    Openrouter {
        #[command(subcommand)]
        action: OpenRouterCmd,
    },
    /// Make an image with MOSS-Image the way the GenerateImage tool does (the app's
    /// ComfyUI must be installed; the GPU must have room: stop llama-server first).
    Image {
        /// What the image shows: a detailed English caption.
        prompt: String,
        /// Where to save the PNG.
        #[arg(short, long, default_value = "image.png")]
        output: PathBuf,
        /// Shape as width:height, e.g. 16:9 (default 1:1); with no size, about 2 megapixels.
        #[arg(long)]
        aspect: Option<String>,
        /// Width in pixels (default: about 2 megapixels in all).
        #[arg(long)]
        width: Option<u32>,
        /// Height in pixels (default: about 2 megapixels in all).
        #[arg(long)]
        height: Option<u32>,
        #[arg(long)]
        seed: Option<u64>,
        /// Use the faster "Fast" settings (ComfyUI's template) instead of OpenMOSS's own.
        #[arg(long)]
        fast: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum ComfyCmd {
    /// Install ComfyUI with PyTorch, and download MOSS-Image (about 23 GB in all).
    Install,
    /// Update ComfyUI to its latest commit (and download missing model files).
    Update,
    /// Show the installed and latest ComfyUI commits and the model files.
    Status,
}

#[derive(Subcommand, Debug)]
pub enum StrataCmd {
    /// Install Strata: its Control (about 95 MB) and the engine for this graphics card.
    Install,
    /// Update Strata's Control and engine to what its signed update feed offers.
    Update,
    /// Show what an update would change (reads Strata's signed feed, downloads nothing).
    Check,
    /// Show what is installed and where.
    Status,
    /// Remove Strata's programs (Control and engines); models and their settings stay.
    Uninstall,
    /// Show the folder Strata's model files go to, or set it (while the app isn't running:
    /// the app would write its own setting back).
    Folder { path: Option<PathBuf> },
    /// List the models Strata offers, with whether each fits this computer, and the
    /// installed ones.
    Models,
    /// Download and set up a model, e.g. `strata download inkling-2-mini SQ-15`. Shows
    /// Strata's plan and asks first unless --yes.
    Download {
        family: String,
        model: String,
        #[arg(long)]
        yes: bool,
    },
    /// Set an installed model up again with other settings (Strata's setup; nothing is
    /// downloaded unless the settings need new files).
    Setup {
        id: String,
        /// Context in tokens, e.g. 65536.
        #[arg(long)]
        context: Option<u64>,
        /// Pictures: yes, gpu, cpu or no.
        #[arg(long)]
        vision: Option<String>,
        /// KV format (Qwen3.8-Flash-Next): int8, q4_0 or k8v4.
        #[arg(long)]
        kv: Option<String>,
        /// Drafter (Qwen3.8-Flash-Next): mtp, dflash2 or off.
        #[arg(long)]
        drafter: Option<String>,
    },
    /// Tune an installed model for this computer with Strata's tuner (quick: about 20
    /// minutes; `--thorough`: up to 2 hours); `--plan` only says whether it can.
    Tune {
        id: String,
        #[arg(long)]
        thorough: bool,
        #[arg(long)]
        plan: bool,
    },
    /// Delete an installed model's own files (by its id, as `strata models` shows it).
    /// Shows what goes and asks first unless --yes.
    Remove {
        id: String,
        #[arg(long)]
        yes: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum OpenRouterCmd {
    /// Save the API key (typed or pasted, not shown); `--remove` forgets it.
    Key {
        #[arg(long)]
        remove: bool,
    },
    /// Show where the key comes from and the configured model.
    Status,
    /// List the models that can use tools, with context and price per million
    /// tokens; only those whose id or name contains FILTER, if given.
    Models {
        filter: Option<String>,
        /// Fetch the list again instead of using the one saved today.
        #[arg(long)]
        refresh: bool,
    },
}

pub async fn main(cmd: Command) -> Result<()> {
    match cmd {
        Command::Install => crate::install::install(),
        Command::Uninstall => crate::install::uninstall(),
        Command::Run {
            prompt,
            cwd,
            model,
            mode,
            image,
            effort,
            openrouter,
            strata,
        } => {
            let remote = match (openrouter, strata) {
                (Some(id), _) => Some(Remote::OpenRouter(id)),
                (None, Some(id)) => Some(Remote::Strata(id)),
                (None, None) => None,
            };
            run_headless(prompt, cwd, model, &mode, image, effort, remote).await
        }
        Command::Build { official, source } => {
            use crate::config::LlamaFrom;
            let from = match (official, source) {
                (true, _) => LlamaFrom::Release,
                (_, true) => LlamaFrom::Source,
                _ => build::method(Config::load().llama_cpp_from),
            };
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let printer = tokio::spawn(async move {
                while let Some(line) = rx.recv().await {
                    println!("{line}");
                }
            });
            let sha = build::get_latest(from, tx, CancellationToken::new()).await;
            let _ = printer.await;
            println!("installed {}", sha?);
            Ok(())
        }
        Command::Status => {
            use crate::config::LlamaFrom;
            let from = build::method(Config::load().llama_cpp_from);
            println!(
                "installed: {}",
                build::installed_info().map(|i| i.describe()).unwrap_or_else(|| "none".into())
            );
            match from {
                LlamaFrom::Release => {
                    let (r, c) = crate::llama::release::latest().await?;
                    println!(
                        "latest:    {} · {} · official build (commit {}, {} MB to download)",
                        r.tag_name,
                        c.flavor.label(),
                        build::short(&r.commit()),
                        c.size() / 1_000_000
                    );
                }
                LlamaFrom::Source => {
                    println!("latest:    commit {} on master", build::short(&build::remote_head().await?));
                    println!("backend:   {}", build::detect_backend().label());
                }
            }
            Ok(())
        }
        Command::Doctor => {
            let ok = crate::doctor::print_report(build::method(Config::load().llama_cpp_from));
            if !ok {
                std::process::exit(1);
            }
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
        Command::Fetch { urls, raw: true, .. } => {
            for u in urls {
                let url = tools::web::parse_url(&u).map_err(|e| anyhow!(e))?;
                match tools::web::fetch_raw(&url).await {
                    Ok(r) => {
                        println!("HTTP {} {}", r.status, r.url);
                        for (k, v) in &r.headers {
                            println!("{k}: {}", v.to_str().unwrap_or("?"));
                        }
                        println!("\n{}", String::from_utf8_lossy(&r.body));
                    }
                    Err(e) => println!("{u}: {e:?}"),
                }
            }
            Ok(())
        }
        Command::NativeHost { .. } => tools::extension::run_host().await,
        Command::SetupChrome => {
            let dir = tools::extension::set_up(&std::env::current_exe()?)?;
            match tools::extension::status().await {
                Ok(s) => println!(
                    "The Llama Code extension is connected (Chrome {}).",
                    tools::extension::chrome_version(&s.user_agent).unwrap_or("?")
                ),
                Err(e) => {
                    let why = match e {
                        tools::extension::Error::NotConnected(w) | tools::extension::Error::Failed(w) => w,
                    };
                    println!("Not connected yet: {why}.\n");
                    println!("1. In Chrome, open chrome://extensions and turn on Developer mode (top right).");
                    println!("2. Click Load unpacked and choose this folder:\n   {}", dir.display());
                    println!("3. Run this command again to check.");
                }
            }
            Ok(())
        }
        Command::Fetch {
            urls,
            offset,
            browser,
            ..
        } => {
            let ctx = tools::ToolContext::new(std::env::current_dir()?);
            let args = serde_json::json!({ "urls": urls, "offset": offset, "browser": browser });
            let out = tools::execute("WebFetch", &args.to_string(), &ctx).await;
            println!("{}", out.content);
            if !out.images.is_empty() {
                println!("[{} image(s) attached]", out.images.len());
            }
            if out.is_error {
                std::process::exit(1);
            }
            Ok(())
        }
        Command::WebSearch { query, page } => {
            let ctx = tools::ToolContext::new(std::env::current_dir()?);
            let args = serde_json::json!({ "query": query.join(" "), "page": page });
            let out = tools::execute("WebSearch", &args.to_string(), &ctx).await;
            println!("{}", out.content);
            if out.is_error {
                std::process::exit(1);
            }
            Ok(())
        }
        Command::Search { query } => {
            for r in hf::search(&query, hf::RepoSort::Downloads).await? {
                println!("{:<60} {:>10} downloads", r.id, r.downloads);
            }
            Ok(())
        }
        Command::Serve { port, model } => {
            let mut cfg = Config::load();
            if let Some(m) = model {
                cfg.model_path = Some(m);
            }
            let binary = build::server_binary()
                .ok_or_else(|| anyhow!("llama.cpp not built; run `llama_code build`"))?;
            let spec = ServerSpec::from_config(binary, &cfg)
                .ok_or_else(|| anyhow!("no model configured; pass --model"))?;
            let mut cmd = crate::llama::server::command(&spec, port)?;
            eprintln!("{cmd:?}");
            // Become llama-server: signals and the exit status are its own.
            use std::os::unix::process::CommandExt;
            Err(anyhow::Error::new(cmd.exec()).context("starting llama-server"))
        }
        Command::Tune { model, save, probe } => {
            let mut cfg = Config::load();
            if let Some(m) = model {
                cfg.model_path = Some(m);
            }
            let binary = build::server_binary()
                .ok_or_else(|| anyhow!("llama.cpp not built; run `llama_code build`"))?;
            let spec = ServerSpec::from_config(binary, &cfg)
                .ok_or_else(|| anyhow!("no model configured; pass --model"))?;
            let cancel = CancellationToken::new();
            let c2 = cancel.clone();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                c2.cancel();
            });
            let say = |s: String| eprintln!("{s}");
            if !probe.is_empty() {
                crate::llama::tune::probe_units(&spec, &probe, &cancel, &say).await?;
                return Ok(());
            }
            let started = std::time::Instant::now();
            let tuning = crate::llama::tune::tune(&spec, Default::default(), &cancel, &say).await?;
            eprintln!("Took {:.0} s.", started.elapsed().as_secs_f64());
            println!("{}", crate::llama::tune::summary(&tuning));
            if let Some(ot) = &tuning.cpu_tensors {
                println!("-ot {ot}");
            }
            if let Some(f) = tuning.fit_target_mib {
                println!("-fitt {f}");
            }
            if save {
                cfg.set_tuning(&crate::config::model_key(&spec.model), Some(tuning));
                cfg.save()?;
                println!("Saved to {}.", crate::config::config_path().display());
            }
            Ok(())
        }
        Command::Comfy { action } => comfy_command(action).await,
        Command::Strata { action } => strata_command(action).await,
        Command::Openrouter { action } => openrouter_command(action).await,
        Command::Image {
            prompt,
            output,
            width,
            height,
            seed,
            fast,
            aspect,
        } => {
            use crate::comfy;
            if let Some(why) = comfy::not_ready() {
                bail!("{why}");
            }
            let ratio = match aspect.as_deref() {
                Some(a) => Some(crate::tools::image::parse_ratio(a).ok_or_else(|| anyhow!("can't read --aspect {a:?} (e.g. 16:9)"))?),
                None => None,
            };
            let (width, height) = crate::tools::image::fit_size(width, height, ratio);
            let quality = if fast { crate::config::ImageQuality::Fast } else { crate::config::ImageQuality::Best };
            let req = comfy::workflow::Request {
                prompt,
                negative: comfy::workflow::default_negative(quality).into(),
                width,
                height,
                seed: seed.unwrap_or_else(crate::tools::image::random_seed),
                quality,
            };
            let _lock = comfy::LOCK.lock().await;
            let started = std::time::Instant::now();
            let cancel = CancellationToken::new();
            let c = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    c.cancel();
                }
            });
            let mut last = String::new();
            let png = comfy::make_image(
                &req,
                |p| {
                    if p != last {
                        eprintln!("[{:5.1}s] {p}", started.elapsed().as_secs_f64());
                        last = p;
                    }
                },
                &cancel,
            )
            .await?;
            std::fs::write(&output, png)?;
            println!(
                "saved {} ({width}x{height}, seed {}) in {:.1}s",
                output.display(),
                req.seed,
                started.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Command::Info { model } => {
            let cfg = Config::load();
            let path = model
                .or(cfg.model_path.clone())
                .ok_or_else(|| anyhow!("no model given or configured"))?;
            let info = crate::models::gguf::model_info(&path)?;
            println!("model:          {}", path.display());
            println!("architecture:   {}", info.architecture.unwrap_or_default());
            println!(
                "context length: {}",
                info.context_length
                    .map(|c| c.to_string())
                    .unwrap_or_default()
            );
            println!(
                "effort levels:  {:?} (default {:?})",
                info.effort_levels, info.default_effort
            );
            if let Some(s) = &info.shape {
                println!(
                    "shape:          {} layers, {} wide, {} experts",
                    s.layers, s.embedding, s.experts
                );
            }
            println!("file sampling:  {:?}", info.sampling);
            println!(
                "mtp head:       {}",
                if info.mtp { "yes (--spec-type draft-mtp)" } else { "no" }
            );
            println!(
                "vision:         {}",
                download::find_mmproj(&path)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "no mmproj".into())
            );
            let mut c2 = cfg.clone();
            c2.model_path = Some(path.clone());
            // As the app would set them up on first use.
            c2.set_up_selected_model();
            println!("app settings:   {:?}", c2.model_settings());
            Ok(())
        }
        Command::Download {
            repo,
            quant,
            select,
            mmproj,
        } => {
            if mmproj {
                let path = download::download_mmproj(&repo, CancellationToken::new(), |p| {
                    print!("\r{:>3}%", p.downloaded * 100 / p.total.max(1));
                    let _ = std::io::stdout().flush();
                })
                .await?;
                println!("\nSaved to {}", path.display());
                return Ok(());
            }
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
                cfg.set_up_selected_model();
                cfg.save()?;
                println!("Set as default model.");
            }
            Ok(())
        }
    }
}

/// A model the headless run uses instead of the local one.
enum Remote {
    OpenRouter(String),
    Strata(String),
}

async fn run_headless(
    prompt: String,
    cwd: Option<PathBuf>,
    model: Option<PathBuf>,
    mode: &str,
    images: Vec<PathBuf>,
    effort: Option<String>,
    remote: Option<Remote>,
) -> Result<()> {
    let mut cfg = Config::load();
    if let Some(m) = model {
        cfg.model_path = Some(m);
        cfg.model_source = crate::config::ModelSource::Local;
    }
    match remote {
        Some(Remote::OpenRouter(id)) => {
            cfg.openrouter.model = Some(id);
            cfg.model_source = crate::config::ModelSource::OpenRouter;
        }
        Some(Remote::Strata(id)) => {
            cfg.strata.model = Some(id);
            cfg.model_source = crate::config::ModelSource::Strata;
        }
        None => {}
    }
    let local = cfg.model_source == crate::config::ModelSource::Local;
    let project = match cwd {
        Some(p) => p,
        None => std::env::current_dir()?,
    }
    .canonicalize()
    .context("project directory")?;
    let spec = if local {
        let binary = build::server_binary()
            .ok_or_else(|| anyhow!("llama.cpp not built; run `llama_code build`"))?;
        Some(
            ServerSpec::from_config(binary, &cfg)
                .ok_or_else(|| anyhow!("no model configured; pass --model"))?,
        )
    } else {
        None
    };
    let handle = Arc::new(ServerHandle::default());
    let strata_handle = Arc::new(crate::strata::server::StrataHandle::default());
    let on_strata = cfg.model_source == crate::config::ModelSource::Strata;
    let mut ctx = ToolContext::new(project.clone());
    ctx.owner = "cli".into();
    // No saved session to delete it with: a temporary folder, left for the user
    // to look at (the system clears it).
    let scratch = std::env::temp_dir().join(format!("llama_code-scratch-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&scratch).context("scratchpad directory")?;
    eprintln!("[scratchpad: {}]", scratch.display());
    ctx.scratch = Some(scratch.clone());
    let cancel = ctx.cancel.clone();
    // First Ctrl+C stops the agent (it finishes cleanly); a second one quits at once
    // (listening for the signal replaces the default handler for good).
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_err() {
            return;
        }
        cancel.cancel();
        eprintln!("\n[stopping; press Ctrl+C again to quit now]");
        let _ = tokio::signal::ctrl_c().await;
        std::process::exit(130);
    });
    let info = match &spec {
        Some(spec) => handle
            .ensure(spec, &ctx.cancel, |s| eprintln!("[server] {s}"))
            .await?
            .target(),
        None if on_strata => {
            let spec = crate::strata::server::StrataSpec::from_config(&cfg).ok_or_else(|| anyhow!("no Strata model chosen; pass --strata"))?;
            let info = strata_handle.ensure(&spec, &ctx.cancel, |s| eprintln!("[strata] {s}")).await?;
            eprintln!("[strata] {}: context {}, images {}", spec.id, info.n_ctx.map_or("?".into(), |n| n.to_string()), if info.vision { "yes" } else { "no" });
            crate::strata::server::target(&info, &spec.id)
        }
        None => {
            eprintln!("[openrouter] connecting");
            let t = crate::openrouter::connect(&cfg).await?;
            eprintln!(
                "[openrouter] {}: context {}, images {}",
                t.name,
                t.n_ctx.map_or("?".into(), |n| n.to_string()),
                if t.vision { "yes" } else { "no" }
            );
            t
        }
    };
    // Built once: a prompt that changes between turns makes llama-server reprocess
    // the whole conversation.
    let system_prompt = agent::system_prompt(&project, &info.name, Some(&scratch), cfg.images.enabled);
    let mode = PermissionMode::from_key(mode);
    if !images.is_empty() && !info.vision {
        bail!(if local {
            "this model has no vision projector loaded (download an mmproj file next to it)"
        } else {
            "this model doesn't take images"
        });
    }
    let mut first = ChatMessage::user(prompt);
    for img in &images {
        first.images.push(agent::image_data_url(img)?);
    }
    let agent::RunSettings {
        sampling,
        effort: cfg_effort,
        default_effort,
        summary_effort,
    } = agent::model_run_settings(&cfg);
    let effort = effort.or(cfg_effort);
    let mut messages = vec![first];
    let mut tool_results = HashMap::new();
    // Rules saved in the app for this project ("Always allow" there).
    let mut always_allow = cfg.allowed_in(&project);
    let mut compactions = Vec::new();
    let mut clear_before = 0;
    let mut token_ratio = None;
    let mut failed = false;
    // Shared across turns: approving a plan switches the mode for the rest.
    let mode = Arc::new(Mutex::new(mode));
    loop {
        let run = AgentRun {
            sampling: sampling.clone(),
            effort: effort.clone(),
            default_effort: default_effort.clone(),
            summary_effort: summary_effort.clone(),
            n_ctx: info.n_ctx.unwrap_or(cfg.ctx_estimate()),
            compactions: std::mem::take(&mut compactions),
            clear_before,
            token_ratio,
            vision: info.vision,
            role: Default::default(),
            endpoint: info.endpoint.clone(),
            system_prompt: system_prompt.clone(),
            messages: std::mem::take(&mut messages),
            tool_results: std::mem::take(&mut tool_results),
            always_allow: std::mem::take(&mut always_allow),
            mode: mode.clone(),
            ctx: ctx.clone(),
            server: if local {
                Some(crate::llama::server::Pausable::Llama(handle.clone()))
            } else if on_strata {
                Some(crate::llama::server::Pausable::Strata(strata_handle.clone()))
            } else {
                None
            },
            images: cfg.images.enabled,
        };
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let task = tokio::spawn(agent::run(run, tx));
        let mut result = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::ContentDelta(t) => {
                    print!("{t}");
                    let _ = std::io::stdout().flush();
                }
                AgentEvent::ReasoningDelta(t) => {
                    eprint!("\x1b[2m{t}\x1b[0m");
                }
                AgentEvent::ToolProgress { text, .. } => eprintln!("  [{text}]"),
                AgentEvent::Server(change) => eprintln!("[server] {change:?}"),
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
                AgentEvent::Question {
                    questions, reply, ..
                } => {
                    // Numbers pick options (several, comma-separated, where more
                    // than one may apply); anything else is the answer itself; an
                    // empty line dismisses the questions.
                    let mut answers = Vec::new();
                    for q in &questions {
                        println!("? {}", q.question);
                        for (i, o) in q.options.iter().enumerate() {
                            if o.description.is_empty() {
                                println!("  {}. {}", i + 1, o.label);
                            } else {
                                println!("  {}. {} — {}", i + 1, o.label, o.description);
                            }
                        }
                        print!("{} ", if q.multi_select { "Numbers or your answer:" } else { "Number or your answer:" });
                        let _ = std::io::stdout().flush();
                        let mut line = String::new();
                        let _ = std::io::stdin().read_line(&mut line);
                        let line = line.trim();
                        if line.is_empty() {
                            answers.clear();
                            break;
                        }
                        let picked: Option<Vec<String>> = line
                            .split(',')
                            .map(|n| {
                                n.trim()
                                    .parse::<usize>()
                                    .ok()
                                    .and_then(|n| q.options.get(n.wrapping_sub(1)))
                                    .map(|o| o.label.clone())
                            })
                            .collect();
                        answers.push(picked.map_or_else(|| line.to_string(), |p| p.join(", ")));
                    }
                    let r = if answers.len() == questions.len() {
                        tools::ask::QuestionReply::Answered(answers)
                    } else {
                        tools::ask::QuestionReply::Dismissed
                    };
                    if let Some(tx) = reply.lock().unwrap().take() {
                        let _ = tx.send(r);
                    }
                }
                AgentEvent::PlanApproval { plan, reply, .. } => {
                    // A number approves; anything else is feedback for the model;
                    // an empty line keeps planning without any.
                    println!("\n── Plan ──\n{plan}\n──────────");
                    println!("Would you like to proceed?");
                    println!("  1. Yes, and accept edits");
                    println!("  2. Yes, and manually approve edits");
                    println!("  3. No, keep planning (or type what to change)");
                    print!("> ");
                    let _ = std::io::stdout().flush();
                    let mut line = String::new();
                    let _ = std::io::stdin().read_line(&mut line);
                    let r = match line.trim() {
                        "1" => tools::plan::PlanReply::Approve(PermissionMode::AcceptEdits),
                        "2" => tools::plan::PlanReply::Approve(PermissionMode::Ask),
                        "" | "3" => tools::plan::PlanReply::KeepPlanning(None),
                        text => tools::plan::PlanReply::KeepPlanning(Some(text.to_string())),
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
                    "[usage] prompt={} completion={}{}",
                    u.prompt_tokens,
                    u.completion_tokens,
                    match (u.cost, u.cached_tokens) {
                        (Some(c), Some(k)) => format!(" cached={k} cost=${c:.4}"),
                        (Some(c), None) => format!(" cost=${c:.4}"),
                        _ => String::new(),
                    }
                ),
                // A subagent's steps, one line each (its report is the Agent
                // call's result, printed like any other).
                AgentEvent::Subagent { update, .. } => match update {
                    agent::SubUpdate::Message(m) => {
                        for c in m.tool_calls.unwrap_or_default() {
                            let args = tools::parse_args(&c.function.arguments).unwrap_or_default();
                            println!(
                                "  [subagent] {}({})",
                                c.function.name,
                                tools::summarize(&c.function.name, &args, Some(&ctx))
                            );
                        }
                    }
                    agent::SubUpdate::ToolResult { output, .. } if output.is_error => {
                        let first = output.content.lines().next().unwrap_or("");
                        println!("  [subagent] ✗ {first}");
                    }
                    agent::SubUpdate::Status(Some(s)) => eprintln!("  [subagent] {s}"),
                    _ => {}
                },
                AgentEvent::Error(e) => {
                    eprintln!("error: {e}");
                    failed = true;
                }
                AgentEvent::Finished(r) => {
                    if r.cancelled {
                        eprintln!("[interrupted]");
                    }
                    result = Some(r);
                    break;
                }
                AgentEvent::TaskNotice(m) | AgentEvent::Note(m) => {
                    let summary = m.content.as_deref().unwrap_or("");
                    let line = summary
                        .split("<summary>")
                        .nth(1)
                        .and_then(|r| r.split("</summary>").next())
                        .unwrap_or("background task ended");
                    eprintln!("[{line}]");
                }
                AgentEvent::Compacting => eprintln!("[compacting conversation]"),
                AgentEvent::Compacted(c) => eprintln!(
                    "[compacted: kept messages from #{}, ~{} -> ~{} tokens]\n--- summary ---\n{}\n---",
                    c.at, c.tokens_before, c.tokens_after, c.summary
                ),
                AgentEvent::Cleared(at) => {
                    eprintln!("[cleared old tool output before message #{at} from the context]")
                }
                AgentEvent::ToolStart { .. }
                | AgentEvent::ToolCallStreaming(_)
                | AgentEvent::Context(_)
                | AgentEvent::Todos(_) => {}
            }
        }
        let _ = task.await;
        let Some(r) = result.filter(|r| !r.cancelled) else {
            break;
        };
        if failed {
            break;
        }
        messages = r.messages;
        tool_results = r.tool_results;
        always_allow = r.always_allow;
        compactions = r.compactions;
        clear_before = r.clear_before;
        token_ratio = r.token_ratio;
        // Commands still running in the background: wait for them, then let the
        // model see how they ended.
        if !wait_for_background(&ctx).await {
            break;
        }
        eprintln!("[background task finished; continuing]");
    }
    handle.stop().await;
    strata_handle.stop().await;
    if failed {
        bail!("agent run failed");
    }
    Ok(())
}

/// Wait until a background task of this run ends on its own. False if none is
/// running any more (or the user pressed Ctrl+C).
async fn wait_for_background(ctx: &ToolContext) -> bool {
    use crate::tools::tasks::{TaskStatus, registry};
    loop {
        if registry().wake_pending(&ctx.owner) {
            return true;
        }
        let running = registry()
            .list(&ctx.owner)
            .iter()
            .any(|t| t.background && t.status == TaskStatus::Running);
        if !running || ctx.cancel.is_cancelled() {
            return false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    }
}

/// Read a line from the terminal without showing it (a secret).
fn read_hidden(prompt: &str) -> Result<String> {
    use std::io::IsTerminal as _;
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    let stdin = std::io::stdin();
    let fd = libc::STDIN_FILENO;
    let mut old: libc::termios = unsafe { std::mem::zeroed() };
    // SAFETY: tcgetattr/tcsetattr on stdin with a termios it filled in.
    let hidden = stdin.is_terminal() && unsafe { libc::tcgetattr(fd, &mut old) } == 0;
    if hidden {
        let mut quiet = old;
        quiet.c_lflag &= !libc::ECHO;
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, &quiet) };
    }
    let mut line = String::new();
    let read = stdin.read_line(&mut line);
    if hidden {
        unsafe { libc::tcsetattr(fd, libc::TCSANOW, &old) };
        eprintln!();
    }
    read?;
    Ok(line.trim().to_string())
}

async fn openrouter_command(action: OpenRouterCmd) -> Result<()> {
    use crate::openrouter;
    match action {
        OpenRouterCmd::Key { remove: true } => {
            openrouter::remove_key()?;
            println!("Removed the saved key.");
        }
        OpenRouterCmd::Key { remove: false } => {
            let key = read_hidden("OpenRouter API key: ")?;
            openrouter::save_key(&key)?;
            println!("Saved to {} (readable only by you).", openrouter::key_path().display());
        }
        OpenRouterCmd::Status => {
            let cfg = Config::load();
            let key = if openrouter::key_from_env() {
                format!("from {}", openrouter::KEY_ENV)
            } else if openrouter::api_key().is_some() {
                format!("saved in {}", openrouter::key_path().display())
            } else {
                "none".into()
            };
            println!("Key: {key}");
            println!(
                "Model source: {}",
                match cfg.model_source {
                    crate::config::ModelSource::Local => "local (llama.cpp)",
                    crate::config::ModelSource::OpenRouter => "OpenRouter",
                    crate::config::ModelSource::Strata => "Strata",
                }
            );
            println!("OpenRouter model: {}", cfg.openrouter.model.as_deref().unwrap_or("none"));
        }
        OpenRouterCmd::Models { filter, refresh } => {
            let list = openrouter::models(refresh).await?;
            let f = filter.map(|f| f.to_lowercase());
            let per_m = |p: Option<f64>| p.map_or("?".into(), |p| format!("${:.2}", p * 1e6));
            for m in list.iter().filter(|m| m.tools).filter(|m| {
                f.as_ref().is_none_or(|f| m.id.to_lowercase().contains(f) || m.name.to_lowercase().contains(f))
            }) {
                println!(
                    "{:<48} {:>8} ctx  in {:>7}  out {:>7}{}{}",
                    m.id,
                    m.context_length,
                    per_m(m.prompt_price),
                    per_m(m.completion_price),
                    if m.vision { "  images" } else { "" },
                    match m.effort_levels() {
                        l if l.is_empty() => String::new(),
                        l => format!("  effort: {}", l.join("/")),
                    }
                );
            }
        }
    }
    Ok(())
}

async fn strata_command(action: StrataCmd) -> Result<()> {
    use crate::strata::{self, control::Event, install};
    match action {
        StrataCmd::Status => {
            let s = strata::status().await;
            println!("folder:   {}", strata::root().display());
            println!("models:   {}", Config::load().strata.data_dir().display());
            println!("strata:   {}", s.summary());
            if let Some(p) = &s.engine_problem {
                println!("engine:   {p}");
            }
            Ok(())
        }
        StrataCmd::Check => {
            println!("{}", install::check().await?.summary());
            Ok(())
        }
        StrataCmd::Folder { path } => {
            let mut cfg = Config::load();
            if let Some(path) = path {
                let path = std::path::absolute(&path)?;
                std::fs::create_dir_all(&path)?;
                cfg.strata.data_dir = Some(path);
                cfg.save()?;
            }
            let dir = cfg.strata.data_dir();
            let free = download::disk_free(&dir).map(|b| format!(" ({} free)", download::human_size(b))).unwrap_or_default();
            println!("{}{free}", dir.display());
            Ok(())
        }
        StrataCmd::Models => {
            let dir = Config::load().strata.data_dir();
            let cat = strata::catalog::catalog(&dir).await?;
            println!("This computer: {}", cat.this_pc());
            if let Some(r) = &cat.recommendation {
                println!("Recommended:   {} ({})", r.title, r.why);
            }
            for g in cat.groups() {
                println!("\n{}: {}", g.title, g.about);
                for (provider, f) in &g.families {
                    if let Some(p) = provider {
                        println!("  {p} ({}): {}", f.id, f.about);
                    }
                    for b in &f.builds {
                        let fit = match b.fits {
                            Some(true) => "fits",
                            Some(false) => "may run slower",
                            None => "",
                        };
                        let mem = b.memory_gb.map(|m| format!("{m:.0} GB memory")).unwrap_or_default();
                        println!(
                            "    {:<16} {:>6.1} GB download  {:>14}  {:<14} {}",
                            format!("{} {}", f.id, b.model),
                            b.download_gb,
                            mem,
                            fit,
                            if b.installed { "installed" } else { "" }
                        );
                    }
                }
            }
            let installed = strata::catalog::installed(&dir).await?;
            if !installed.is_empty() {
                println!("\nInstalled in {}:", dir.display());
                for m in installed {
                    println!("  {:<28} {}  {}", m.id, download::human_size(m.bytes), cat.title_of(&m.id));
                }
            }
            Ok(())
        }
        StrataCmd::Download { family, model, yes } => {
            let dir = Config::load().strata.data_dir();
            let plan = strata::catalog::plan(&family, &model, &dir).await?;
            let left = plan.download_left_gb.unwrap_or(plan.download_gb);
            println!("{}: {left:.1} GB to download into {}", plan.title, dir.display());
            println!("  disk: about {:.0} GB needed, {} free", plan.disk_needed_gb,
                plan.disk_free_gb.map(|f| format!("{f:.0} GB")).unwrap_or_else(|| "? GB".into()));
            if let Some(l) = &plan.license {
                println!("  license: {l}");
            }
            if plan.fits == Some(false) {
                println!("  Strata says it may run slower on this computer (part of it read from the SSD).");
            }
            if let Some(short) = &plan.disk_short {
                bail!("{short}");
            }
            if !yes {
                print!("Download it? [y/N] ");
                std::io::stdout().flush()?;
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                if !answer.trim().eq_ignore_ascii_case("y") {
                    return Ok(());
                }
            }
            let cancel = CancellationToken::new();
            let c = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    c.cancel();
                }
            });
            let mut shown = (String::new(), u64::MAX);
            let config = strata::download::install(&plan, &dir, move |e: Event| match e {
                Event::Phase(m) => println!("{m}"),
                Event::Log(l) => println!("  {l}"),
                Event::Progress { label, done, total } => {
                    let pct = done * 100 / total.max(1);
                    if (label.as_str(), pct / 5) != (shown.0.as_str(), shown.1) {
                        shown = (label.clone(), pct / 5);
                        println!("  {label}: {pct}% ({} of {})", download::human_size(done), download::human_size(total));
                    }
                }
            }, &cancel).await?;
            println!("{} is installed{}", plan.title, config.map(|c| format!(" ({})", c.display())).unwrap_or_default());
            Ok(())
        }
        StrataCmd::Setup { id, context, vision, kv, drafter } => {
            let dir = Config::load().strata.data_dir();
            let (cat, _) = strata::catalog::read_all(&dir).await?;
            let (family, model) = cat
                .build_of(&id)
                .map(|(f, b)| (f.id.clone(), b.model.clone()))
                .ok_or_else(|| anyhow!("no installed model {id} in Strata's catalog"))?;
            let choices = strata::catalog::Choices { context, vision, kv, drafter };
            let plan = strata::catalog::plan_with(&family, &model, &choices, &dir).await?;
            if let Some(short) = &plan.disk_short {
                bail!("{short}");
            }
            println!("setup {}", plan.args.join(" "));
            let cancel = CancellationToken::new();
            let config = strata::download::install(&plan, &dir, |e: Event| {
                if let Event::Phase(m) = e {
                    println!("{m}");
                }
            }, &cancel)
            .await?;
            println!("{} is set up{}", plan.title, config.map(|c| format!(" ({})", c.display())).unwrap_or_default());
            Ok(())
        }
        StrataCmd::Tune { id, thorough, plan } => {
            let mut cfg = Config::load();
            cfg.strata.model = Some(id);
            let spec = strata::server::StrataSpec::from_config(&cfg).ok_or_else(|| anyhow!("no model"))?;
            match strata::tune::plan(&spec).await? {
                strata::tune::TunePlan::NotNeeded(why) => {
                    println!("{why}");
                    return Ok(());
                }
                strata::tune::TunePlan::Possible { minutes } => println!("Strata's tuner: up to {minutes} minutes for a quick tune."),
            }
            if plan {
                return Ok(());
            }
            let cancel = CancellationToken::new();
            let c = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    c.cancel();
                }
            });
            let mode = if thorough { "thorough" } else { "quick" };
            let r = strata::tune::run(&spec, mode, |t| println!("{t}"), &cancel).await?;
            println!("{} ({}){}", r.message, r.outcome, r.preset.map(|p| format!("; preset “{p}”")).unwrap_or_default());
            Ok(())
        }
        StrataCmd::Remove { id, yes } => {
            let dir = Config::load().strata.data_dir();
            let plan = strata::catalog::remove_plan(&id, &dir).await?;
            println!("Deleting {id} removes {}:", download::human_size(plan.bytes()));
            for (p, b) in &plan.remove {
                println!("  {p} ({})", download::human_size(*b));
            }
            for k in &plan.keep {
                println!("  keeps {k} (another model uses it)");
            }
            if !yes {
                print!("Delete it? [y/N] ");
                std::io::stdout().flush()?;
                let mut answer = String::new();
                std::io::stdin().read_line(&mut answer)?;
                if !answer.trim().eq_ignore_ascii_case("y") {
                    return Ok(());
                }
            }
            strata::catalog::remove(&id, &dir).await?;
            println!("Deleted {id}.");
            Ok(())
        }
        StrataCmd::Uninstall => {
            install::uninstall().await?;
            println!("Strata's programs are removed; models and their settings stay.");
            Ok(())
        }
        StrataCmd::Install | StrataCmd::Update => {
            let cancel = CancellationToken::new();
            let c = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    c.cancel();
                }
            });
            let mut shown = (String::new(), u64::MAX);
            let on = move |e: Event| match e {
                Event::Phase(m) => println!("{m}"),
                Event::Log(l) => eprintln!("  {l}"),
                Event::Progress { label, done, total } => {
                    let pct = done * 100 / total.max(1);
                    if (label.as_str(), pct / 10) != (shown.0.as_str(), shown.1) {
                        shown = (label.clone(), pct / 10);
                        println!("  {label}: {pct}% ({} of {})", download::human_size(done), download::human_size(total));
                    }
                }
            };
            if matches!(action, StrataCmd::Install) {
                install::install(on, &cancel).await?;
            } else {
                install::update(on, &cancel).await?;
            }
            println!("{}", strata::status().await.summary());
            Ok(())
        }
    }
}

async fn comfy_command(action: ComfyCmd) -> Result<()> {
    use crate::comfy;
    match action {
        ComfyCmd::Status => {
            println!("folder:    {}", comfy::root().display());
            println!(
                "installed: {}",
                comfy::installed_sha().unwrap_or_else(|| "none".into())
            );
            println!("latest:    {}", comfy::install::remote_head().await?);
            for f in comfy::models::FILES {
                let state = if f.local_path().is_file() { "downloaded" } else { "missing" };
                println!("{:<14}{} ({state})", format!("{}:", f.label), f.name());
            }
            Ok(())
        }
        ComfyCmd::Install | ComfyCmd::Update => {
            let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
            let printer = tokio::spawn(async move {
                while let Some(line) = rx.recv().await {
                    println!("{line}");
                }
            });
            let cancel = CancellationToken::new();
            let c = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    c.cancel();
                }
            });
            let mut shown = u64::MAX;
            let r = comfy::setup(
                matches!(action, ComfyCmd::Update),
                &tx,
                |p| {
                    let pct = p.downloaded * 100 / p.total.max(1);
                    if pct != shown {
                        shown = pct;
                        println!(
                            "downloading {pct}% ({} of {})",
                            download::human_size(p.downloaded),
                            download::human_size(p.total)
                        );
                    }
                },
                &cancel,
            )
            .await;
            drop(tx);
            let _ = printer.await;
            r?;
            println!(
                "ComfyUI {} is ready",
                comfy::installed_sha().as_deref().map(build::short).unwrap_or("?")
            );
            Ok(())
        }
    }
}
