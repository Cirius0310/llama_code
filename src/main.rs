mod agent;
mod cli;
mod comfy;
mod config;
mod doctor;
mod file_history;
mod install;
mod llama;
mod models;
mod openrouter;
mod pty;
mod scratch;
mod session;
mod single;
mod strata;
mod tools;
mod ui;
mod xdo_stub;

use clap::Parser;

fn main() -> anyhow::Result<()> {
    let args = cli::Cli::parse();
    if !matches!(args.command, Some(cli::Command::NativeHost { .. })) {
        // An earlier version kept a copy of the user's cookies; keep the
        // extension's files in step with this version.
        tools::chrome::remove_old_profile_copy();
        tools::extension::refresh();
    }
    match args.command {
        Some(cmd) => tokio::runtime::Runtime::new()?.block_on(cli::main(cmd)),
        None => {
            match single::acquire() {
                Ok(single::Instance::Primary(listener)) => ui::launch(Some(listener), args.compatible_display),
                Ok(single::Instance::Forwarded) => {
                    eprintln!("Llama Code is already running; brought its window to the front.");
                }
                Err(e) => {
                    eprintln!("single-instance check failed ({e}); starting anyway");
                    ui::launch(None, args.compatible_display);
                }
            }
            Ok(())
        }
    }
}
