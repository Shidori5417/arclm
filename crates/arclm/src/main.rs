//! `arclm` giriş noktası: CLI argümanlarını çözer, TUI veya başsız alt komutu çalıştırır.

mod cli;
mod headless;
mod tui;

use anyhow::Result;
use clap::Parser;

use arclm_core::Config;
use cli::{Cli, Command};

fn main() -> Result<()> {
    let args = Cli::parse();
    let cfg = match &args.config {
        Some(path) => Config::load_from(path)?,
        None => Config::load_default()?,
    };

    match args.command {
        None | Some(Command::Tui) => tui::run(cfg),
        Some(Command::List { json }) => headless::cmd_list(&cfg, json),
        Some(Command::Info {
            model,
            ctx,
            vram,
            kv,
            json,
        }) => headless::cmd_info(&cfg, &model, ctx, vram, kv.into(), json),
        Some(Command::Serve {
            model,
            ngl,
            ctx,
            threads,
            port,
            host,
        }) => headless::cmd_serve(&cfg, &model, ngl, ctx, threads, port, host),
        Some(Command::Bench {
            model,
            ngl,
            threads,
            prompt,
            r#gen,
            reps,
            note,
            compare,
            json,
        }) => headless::cmd_bench(
            &cfg,
            model.as_deref(),
            ngl,
            threads,
            prompt,
            r#gen,
            reps,
            note,
            compare,
            json,
        ),
        Some(Command::Pull {
            repo,
            filename,
            dest,
            revision,
        }) => headless::cmd_pull(&cfg, &repo, &filename, dest, &revision),
    }
}
