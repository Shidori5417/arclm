//! Başsız CLI alt komutlarının uygulaması (`list`, `info`, `serve`, `bench`, `pull`).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use arclm_core::{
    BenchParams, BenchRun, BenchStore, Config, DownloadRequest, HealthStatus, KvCacheType,
    LlamaServer, ServerParams, VramBudget, detect_backend, download_gguf, estimate_vram_offload,
    fetch_health, fetch_metrics, format_bytes, parse_gguf_file, resolve_model_path, scan_library,
};

/// `arclm list`: kütüphanedeki modelleri tablo veya JSON olarak yazdırır.
pub fn cmd_list(cfg: &Config, json: bool) -> Result<()> {
    let scan = scan_library(cfg);
    if json {
        println!("{}", serde_json::to_string_pretty(&scan)?);
        return Ok(());
    }

    if scan.models.is_empty() {
        println!("Kütüphanede GGUF modeli bulunamadı.");
        println!("Taranan dizinler:");
        for d in &cfg.model_dirs {
            println!("  - {}", d.display());
        }
        println!("\nİpucu: `~/.config/arclm/config.toml` dosyasına ek model dizinleri ekleyebilir");
        println!("veya `arclm pull <repo> <dosya.gguf>` ile model indirebilirsiniz.");
        return Ok(());
    }

    println!(
        "{:<34} {:<10} {:>8} {:<8} {:>7} {:>9} {:>12}",
        "MODEL", "MİMARİ", "PARAM", "KUANT", "BAĞLAM", "BOYUT", "8GB NGL"
    );
    println!("{}", "─".repeat(94));

    for m in &scan.models {
        let ctx_str = m
            .metadata
            .context_length
            .map(|c| c.to_string())
            .unwrap_or_else(|| "—".to_owned());
        let ngl_str = if m.vram.total_layers > 0 {
            format!("{}/{}", m.vram.recommended_ngl, m.vram.max_ngl())
        } else {
            "—".to_owned()
        };
        println!(
            "{:<34} {:<10} {:>8} {:<8} {:>7} {:>9} {:>12}",
            truncate(&m.metadata.name, 34),
            truncate(&m.metadata.architecture, 10),
            m.metadata.human_params(),
            truncate(&m.metadata.quantization, 8),
            ctx_str,
            m.metadata.human_size(),
            ngl_str
        );
    }

    if !scan.issues.is_empty() {
        println!("\nOkunamayan {} dosya atlandı:", scan.issues.len());
        for issue in &scan.issues {
            println!("  ! {}: {}", issue.path.display(), issue.reason);
        }
    }
    Ok(())
}

/// `arclm info <model>`: GGUF üstveri ve VRAM offload tahmin dökümü.
pub fn cmd_info(
    cfg: &Config,
    model_query: &str,
    ctx_override: Option<u32>,
    vram_override: Option<u64>,
    kv_type: KvCacheType,
    json: bool,
) -> Result<()> {
    let path = resolve_model_path(model_query, cfg)
        .with_context(|| format!("Model çözümlenemedi: {model_query}"))?;
    let meta = parse_gguf_file(&path)?;
    let budget = VramBudget {
        total_mib: vram_override.unwrap_or(cfg.vram_total_mib),
        reserve_mib: cfg.vram_reserve_mib,
        ctx_size: ctx_override.unwrap_or(cfg.default_ctx),
        kv_type,
    };
    let vram = estimate_vram_offload(&meta, budget);

    if json {
        let payload = serde_json::json!({
            "metadata": meta,
            "vram_estimate": vram,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("Model          : {}", meta.name);
    println!("Dosya          : {}", meta.path.display());
    println!(
        "Boyut          : {} (GGUF v{})",
        meta.human_size(),
        meta.version
    );
    println!("Mimari         : {}", meta.architecture);
    println!(
        "Parametreler   : {} ({} tensör)",
        meta.human_params(),
        meta.tensor_count
    );
    println!("Kuantizasyon   : {}", meta.quantization);
    println!(
        "Katman sayısı  : {}",
        meta.block_count
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".to_owned())
    );
    println!(
        "Eğitim bağlamı : {}",
        meta.context_length
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".to_owned())
    );
    println!(
        "Gömme / Başlık : {} / {} (KV: {})",
        opt_u32(meta.embedding_length),
        opt_u32(meta.head_count),
        opt_u32(meta.head_count_kv)
    );
    println!("Sözlük (vocab) : {}", opt_u32(meta.vocab_size));
    if let Some(pl) = meta.per_layer_bytes {
        println!("Katman ağırlığı: {}/katman", format_bytes(pl));
    }

    println!();
    println!(
        "VRAM Offload Tahmini ({} MiB toplam, {} MiB rezerv, ctx={}, kv={})",
        budget.total_mib,
        budget.reserve_mib,
        vram.effective_ctx,
        budget.kv_type.as_str()
    );
    println!("  Durum            : {}", vram.status.label());
    println!(
        "  Önerilen -ngl    : {} / {} ({} blok + çıkış)",
        vram.recommended_ngl,
        vram.max_ngl(),
        vram.total_layers
    );
    println!(
        "  Tahmini VRAM     : {:.0} MiB / {} MiB (ağırlık {:.0} + KV {:.0} + tampon {:.0})",
        vram.estimated_used_mib,
        vram.budget_mib,
        vram.weights_vram_mib,
        vram.kv_cache_vram_mib,
        vram.compute_overhead_mib
    );
    println!("  Katman maliyeti  : {:.1} MiB/katman", vram.per_layer_mib);

    Ok(())
}

/// `arclm serve <model>`: `llama-server` sürecini başsız çalıştırır, log ve metrikleri izler.
pub fn cmd_serve(
    cfg: &Config,
    model_query: &str,
    ngl_override: Option<u32>,
    ctx_override: Option<u32>,
    threads_override: Option<u32>,
    port_override: Option<u16>,
    host_override: Option<String>,
) -> Result<()> {
    let model_path = resolve_model_path(model_query, cfg)?;
    let meta = parse_gguf_file(&model_path)?;
    let ctx_size = ctx_override.unwrap_or(cfg.default_ctx);
    let ngl = match ngl_override {
        Some(n) => n,
        None => {
            let est = estimate_vram_offload(
                &meta,
                VramBudget {
                    total_mib: cfg.vram_total_mib,
                    reserve_mib: cfg.vram_reserve_mib,
                    ctx_size,
                    ..VramBudget::default()
                },
            );
            est.recommended_ngl
        }
    };

    let backend = detect_backend(&cfg.llama_server_path);
    let params = ServerParams {
        model_path: model_path.clone(),
        host: host_override.unwrap_or_else(|| cfg.default_host.clone()),
        port: port_override.unwrap_or(cfg.default_port),
        ngl,
        ctx_size,
        threads: threads_override.unwrap_or(cfg.default_threads),
    };

    println!(
        "arclm serve — {} ({}, {})",
        meta.name,
        meta.human_params(),
        meta.quantization
    );
    println!(
        "  Arka uç : {} ({})",
        backend.label(),
        cfg.llama_server_path.display()
    );
    println!(
        "  Adres   : {} | ngl={} ctx={} threads={}",
        params.base_url(),
        params.ngl,
        params.ctx_size,
        params.threads
    );
    if let Some(warn) = params.non_loopback_warning() {
        eprintln!("  ! {warn}");
    }
    println!("  Durdurmak için Ctrl+C basın.\n");

    let stop_flag = Arc::new(AtomicBool::new(false));
    signal_hook::flag::register(signal_hook::consts::SIGINT, Arc::clone(&stop_flag))?;
    signal_hook::flag::register(signal_hook::consts::SIGTERM, Arc::clone(&stop_flag))?;

    let mut server = LlamaServer::start(&cfg.llama_server_path, params.clone())?;
    let base_url = params.base_url();
    let mut printed_logs = 0usize;
    let mut last_poll = Instant::now() - Duration::from_secs(10);
    let mut announced_ready = false;

    while !stop_flag.load(Ordering::Relaxed) {
        let logs = server.log_lines();
        if logs.len() > printed_logs {
            for line in &logs[printed_logs..] {
                println!("{line}");
            }
            printed_logs = logs.len();
        }

        if let Some(code) = server.try_exit_status() {
            println!("\n[arclm] llama-server beklenmedik şekilde sonlandı (çıkış kodu: {code}).");
            break;
        }

        if last_poll.elapsed() >= Duration::from_secs(2) {
            last_poll = Instant::now();
            match fetch_health(&base_url) {
                HealthStatus::Ready => {
                    if !announced_ready {
                        println!("\n[arclm] Sunucu HAZIR: {base_url}");
                        announced_ready = true;
                    }
                    if let Ok(m) = fetch_metrics(&base_url)
                        && (m.predicted_tokens_total > 0 || m.requests_processing > 0)
                    {
                        println!(
                            "[arclm] metrik: prompt={:.1} tok/s | üretim={:.1} tok/s | aktif={} | toplam={}",
                            m.prompt_tokens_per_sec,
                            m.predicted_tokens_per_sec,
                            m.requests_processing,
                            m.predicted_tokens_total
                        );
                    }
                }
                HealthStatus::Loading => {}
                HealthStatus::Stopped | HealthStatus::Error(_) => {}
            }
        }

        thread::sleep(Duration::from_millis(150));
    }

    println!("\n[arclm] llama-server kapatılıyor...");
    server.stop()?;
    Ok(())
}

/// `arclm bench`: `llama-bench` çalıştırır, sonucu SQLite'a yazar ve karşılaştırma tablosu gösterir.
#[allow(clippy::too_many_arguments)]
pub fn cmd_bench(
    cfg: &Config,
    model_arg: Option<&str>,
    ngl_override: Option<u32>,
    threads_override: Option<u32>,
    n_prompt: u32,
    n_gen: u32,
    repetitions: u32,
    note: String,
    compare_only: bool,
    json: bool,
) -> Result<()> {
    let store = BenchStore::open(&cfg.db_path)?;

    if compare_only {
        let runs = match model_arg {
            Some(filter) => store.compare_model(filter)?,
            None => store.list_all()?,
        };
        return print_bench_runs(&runs, json);
    }

    let Some(model_query) = model_arg else {
        bail!("Kıyaslama için bir model belirtin veya kayıtları görmek için `--compare` kullanın.");
    };

    let model_path = resolve_model_path(model_query, cfg)?;
    let meta = parse_gguf_file(&model_path)?;
    let ngl = match ngl_override {
        Some(n) => n,
        None => {
            let est = estimate_vram_offload(
                &meta,
                VramBudget {
                    total_mib: cfg.vram_total_mib,
                    reserve_mib: cfg.vram_reserve_mib,
                    ctx_size: cfg.default_ctx,
                    ..VramBudget::default()
                },
            );
            est.recommended_ngl
        }
    };
    let threads = threads_override.unwrap_or(cfg.default_threads);

    let params = BenchParams {
        model_path,
        ngl,
        threads,
        n_prompt,
        n_gen,
        repetitions,
        notes: note,
    };

    if !json {
        println!(
            "llama-bench çalıştırılıyor: {} (ngl={}, t={}, pp={}, tg={}, r={})...",
            meta.name,
            params.ngl,
            params.threads,
            params.n_prompt,
            params.n_gen,
            params.repetitions
        );
    }

    let mut run = arclm_core::bench::run_llama_bench(&cfg.llama_bench_path, &params)?;
    run.id = store.insert(&run)?;

    if json {
        println!("{}", serde_json::to_string_pretty(&run)?);
        return Ok(());
    }

    println!("Kaydedildi (#{}):", run.id);
    print_bench_runs(&[run], false)?;
    Ok(())
}

/// `arclm pull <repo> <filename>`: Hugging Face GGUF indirme.
pub fn cmd_pull(
    cfg: &Config,
    repo: &str,
    filename: &str,
    dest: Option<PathBuf>,
    revision: &str,
) -> Result<()> {
    let dest_dir = dest.unwrap_or_else(|| cfg.primary_model_dir());
    let mut req = DownloadRequest::huggingface(repo, filename, dest_dir);
    req.revision = revision.to_owned();

    println!("İndiriliyor: {}", req.resolve_url());
    println!("Hedef      : {}", req.dest_path().display());

    let res = download_gguf(&req, None, |p| {
        let pct = p
            .percent()
            .map(|v| format!("{v:5.1}%"))
            .unwrap_or_else(|| "  ?  ".to_owned());
        let total = p
            .total_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "?".to_owned());
        let speed = format_bytes(p.bytes_per_sec as u64);
        let resume_tag = if p.resumed { " [devam]" } else { "" };
        print!(
            "\r  {pct}  {} / {}  ({speed}/s){resume_tag}   ",
            format_bytes(p.downloaded_bytes),
            total
        );
        let _ = std::io::stdout().flush();
    })?;

    println!(
        "\nTamamlandı: {} ({})",
        res.path.display(),
        format_bytes(res.total_bytes)
    );
    if res.sha256_verified {
        println!("SHA-256 doğrulandı: {}", res.sha256);
    } else if let Some(warn) = res.warning {
        eprintln!("{warn} (hesaplanan SHA-256: {})", res.sha256);
    }
    Ok(())
}

fn print_bench_runs(runs: &[BenchRun], json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(runs)?);
        return Ok(());
    }
    if runs.is_empty() {
        println!("Henüz kayıtlı kıyaslama sonucu yok.");
        return Ok(());
    }
    println!(
        "{:>4} {:<26} {:<10} {:>4} {:>3} {:>11} {:>11} {:<16}",
        "ID", "MODEL", "ARKA UÇ", "NGL", "T", "PP (tok/s)", "TG (tok/s)", "TARİH"
    );
    println!("{}", "─".repeat(94));
    for r in runs {
        let date = r.created_at.get(..16).unwrap_or(&r.created_at);
        println!(
            "{:>4} {:<26} {:<10} {:>4} {:>3} {:>11.1} {:>11.1} {:<16}",
            r.id,
            truncate(&r.model_name, 26),
            truncate(&r.backends, 10),
            r.n_gpu_layers,
            r.n_threads,
            r.prompt_ts,
            r.gen_ts,
            date
        );
    }
    Ok(())
}

fn opt_u32(v: Option<u32>) -> String {
    v.map(|n| n.to_string()).unwrap_or_else(|| "—".to_owned())
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kisaltma_unicode_guvenli() {
        assert_eq!(truncate("kısa", 10), "kısa");
        assert_eq!(truncate("TürkçeModelAdıÇokUzun", 8), "TürkçeM…");
    }

    #[test]
    fn format_yardimcilari_bos_olmaz() {
        assert_eq!(arclm_core::format_params(8_030_000_000), "8.03B");
        assert_eq!(opt_u32(None), "—");
        assert_eq!(opt_u32(Some(32)), "32");
    }
}
