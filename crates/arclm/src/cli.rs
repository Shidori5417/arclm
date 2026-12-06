//! Komut satırı arayüzü (`clap`).

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use arclm_core::KvCacheType;

/// Intel Arc GPU üzerinde llama.cpp yerel LLM yöneticisi (TUI + CLI).
#[derive(Debug, Parser)]
#[command(
    name = "arclm",
    version,
    about = "Intel Arc GPU için llama.cpp yerel LLM yöneticisi (TUI ve başsız CLI)",
    long_about = None
)]
pub struct Cli {
    /// Özel yapılandırma dosyası yolu (varsayılan: ~/.config/arclm/config.toml).
    #[arg(long, global = true, value_name = "DOSYA")]
    pub config: Option<PathBuf>,

    /// Alt komut verilmezse etkileşimli TUI başlatılır.
    #[command(subcommand)]
    pub command: Option<Command>,
}

/// KV önbellek tipi CLI seçeneği.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum KvArg {
    /// 16-bit kayan nokta (varsayılan).
    F16,
    /// 8-bit kuantize KV.
    Q8_0,
    /// 4-bit kuantize KV.
    Q4_0,
}

impl From<KvArg> for KvCacheType {
    fn from(value: KvArg) -> Self {
        match value {
            KvArg::F16 => KvCacheType::F16,
            KvArg::Q8_0 => KvCacheType::Q8_0,
            KvArg::Q4_0 => KvCacheType::Q4_0,
        }
    }
}

/// Desteklenen alt komutlar.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Etkileşimli terminal arayüzünü (TUI) başlat.
    Tui,

    /// Yerel GGUF model kütüphanesini listele.
    List {
        /// Makine okunabilir JSON çıktısı üret.
        #[arg(long)]
        json: bool,
    },

    /// Bir GGUF modelinin başlık üstverisini ve 8 GB VRAM katman tahminini göster.
    Info {
        /// Model dosya yolu veya kütüphanedeki model adı.
        model: String,
        /// VRAM tahmini için hedef bağlam uzunluğu (varsayılan: config).
        #[arg(long)]
        ctx: Option<u32>,
        /// Toplam GPU VRAM (MiB; varsayılan: config / 8192).
        #[arg(long)]
        vram: Option<u64>,
        /// KV önbellek tipi (`f16`, `q8-0`, `q4-0`).
        #[arg(long, value_enum, default_value = "f16")]
        kv: KvArg,
        /// JSON çıktısı üret.
        #[arg(long)]
        json: bool,
    },

    /// Belirtilen modeli `llama-server` ile başsız olarak sun.
    Serve {
        /// Model dosya yolu veya kütüphanedeki model adı.
        model: String,
        /// GPU katman sayısı (`--n-gpu-layers`; verilmezse VRAM tahmini kullanılır).
        #[arg(long)]
        ngl: Option<u32>,
        /// Bağlam uzunluğu (`--ctx-size`).
        #[arg(long)]
        ctx: Option<u32>,
        /// CPU iş parçacığı sayısı (`--threads`).
        #[arg(long)]
        threads: Option<u32>,
        /// Dinleme portu.
        #[arg(long)]
        port: Option<u16>,
        /// Dinleme adresi.
        #[arg(long)]
        host: Option<String>,
    },

    /// `llama-bench` çalıştır, sonucu SQLite'a kaydet ve karşılaştırma tablosu göster.
    Bench {
        /// Model dosya yolu, kütüphane adı veya `--compare` için filtre (isteğe bağlı).
        model: Option<String>,
        /// GPU katman sayısı (`-ngl`; verilmezse VRAM tahmini kullanılır).
        #[arg(long)]
        ngl: Option<u32>,
        /// CPU iş parçacığı sayısı (`-t`).
        #[arg(long)]
        threads: Option<u32>,
        /// Prompt token sayısı (`-p`).
        #[arg(long, default_value_t = 512)]
        prompt: u32,
        /// Üretim token sayısı (`-n`).
        #[arg(long, default_value_t = 128)]
        r#gen: u32,
        /// Tekrar sayısı (`-r`).
        #[arg(long, default_value_t = 3)]
        reps: u32,
        /// Kayda eklenecek isteğe bağlı not.
        #[arg(long, default_value = "")]
        note: String,
        /// Yeni test çalıştırmadan yalnızca SQLite'taki kayıtları karşılaştır.
        #[arg(long)]
        compare: bool,
        /// JSON çıktısı üret.
        #[arg(long)]
        json: bool,
    },

    /// Hugging Face Hub'dan GGUF dosyası indir (devam ettirme destekli).
    Pull {
        /// Depo adı (örn. `Qwen/Qwen2.5-3B-Instruct-GGUF`).
        repo: String,
        /// İndirilecek GGUF dosya adı.
        filename: String,
        /// Hedef dizin (varsayılan: config'teki ilk model dizini).
        #[arg(long)]
        dest: Option<PathBuf>,
        /// Depo dalı/revizyonu (varsayılan: `main`).
        #[arg(long, default_value = "main")]
        revision: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_alt_komutlar_ayrisir() {
        let c = Cli::try_parse_from(["arclm", "list", "--json"]).expect("list");
        assert!(matches!(c.command, Some(Command::List { json: true })));

        let c =
            Cli::try_parse_from(["arclm", "info", "model.gguf", "--ctx", "8192"]).expect("info");
        assert!(matches!(
            c.command,
            Some(Command::Info {
                ctx: Some(8192),
                ..
            })
        ));

        let c = Cli::try_parse_from([
            "arclm", "serve", "llm.gguf", "--ngl", "28", "--port", "9090",
        ])
        .expect("serve");
        assert!(matches!(
            c.command,
            Some(Command::Serve {
                ngl: Some(28),
                port: Some(9090),
                ..
            })
        ));

        let c = Cli::try_parse_from(["arclm", "bench", "--compare"]).expect("bench");
        assert!(matches!(
            c.command,
            Some(Command::Bench { compare: true, .. })
        ));
    }
}
