mod agent;
mod cli;
mod config;
mod install;
mod llama;
mod models;
mod session;
mod single;
mod tools;
mod ui;

use clap::Parser;

fn main() -> anyhow::Result<()> {
    let args = cli::Cli::parse();
    match args.command {
        Some(cmd) => tokio::runtime::Runtime::new()?.block_on(cli::main(cmd)),
        None => {
            match single::acquire() {
                Ok(single::Instance::Primary(listener)) => ui::launch(Some(listener)),
                Ok(single::Instance::Forwarded) => {
                    eprintln!("Llama Code is already running; brought its window to the front.");
                }
                Err(e) => {
                    eprintln!("single-instance check failed ({e}); starting anyway");
                    ui::launch(None);
                }
            }
            Ok(())
        }
    }
}
