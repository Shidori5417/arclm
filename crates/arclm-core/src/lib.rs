//! `arclm-core`: Intel Arc GPU üzerinde `llama.cpp` ile yerel LLM yönetimi çekirdek kütüphanesi.
//!
//! Modüller:
//! - [`config`]: `~/.config/arclm/config.toml` yapılandırması ve varsayılan yollar
//! - [`gguf`]: Saf Rust GGUF v2/v3 başlık, üstveri ve tensör bilgisi ayrıştırıcısı
//! - [`vram`]: 8 GB VRAM (veya yapılandırılan kapasite) katman offload tahmini
//! - [`library`]: Yerel GGUF model kütüphanesi tarayıcısı ve çözümleyici
//! - [`hf`]: Hugging Face Hub GGUF indiricisi (ilerleme + HTTP Range devam ettirme)
//! - [`server`]: `llama-server` süreç yöneticisi, canlı log tamponu ve `/health` + `/metrics`
//! - [`bench`]: `llama-bench` çalıştırıcısı ve SQLite kıyaslama deposu
//! - [`gpu`]: Intel Arc frekans/güç/sıcaklık/VRAM izleyici (`arctop`'tan uyarlandı)

pub mod bench;
pub mod config;
pub mod error;
pub mod gguf;
pub mod gpu;
pub mod hf;
pub mod library;
pub mod server;
pub mod vram;

pub use bench::{BenchParams, BenchRun, BenchStore};
pub use config::Config;
pub use error::{Error, ReadError, Result};
pub use gguf::{GgufMetadata, format_bytes, format_params, parse_gguf_file};
pub use gpu::{ArcDevice, ArcMonitor, GpuDriver, GpuSnapshot, SysFs};
pub use hf::{DownloadProgress, DownloadRequest, DownloadResult, download_gguf};
pub use library::{LibraryScan, ModelEntry, resolve_model_path, scan_library};
pub use server::{
    HealthStatus, LlamaBackend, LlamaServer, ServerMetrics, ServerParams, detect_backend,
    fetch_health, fetch_metrics, is_loopback_host, non_loopback_host_warning,
};
pub use vram::{FitStatus, KvCacheType, VramBudget, VramEstimate, estimate_vram_offload};
