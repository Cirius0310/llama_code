mod agent;
mod cli;
mod config;
mod llama;
mod models;
mod session;
mod tools;
mod ui;

use clap::Parser;

fn main() -> anyhow::Result<()> {
    let args = cli::Cli::parse();
    match args.command {
        Some(cmd) => tokio::runtime::Runtime::new()?.block_on(cli::main(cmd)),
        None => {
            ui::launch();
            Ok(())
        }
    }
}
