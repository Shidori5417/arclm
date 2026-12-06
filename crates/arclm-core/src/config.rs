//! Yapılandırma yönetimi (`~/.config/arclm/config.toml`).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Varsayılan `llama-server` ikili yolu.
pub const DEFAULT_LLAMA_SERVER_PATH: &str = "/home/noelbaba/src/llama.cpp/build/bin/llama-server";

/// Varsayılan `llama-bench` ikili yolu.
pub const DEFAULT_LLAMA_BENCH_PATH: &str = "/home/noelbaba/src/llama.cpp/build/bin/llama-bench";

/// Intel Arc A750 varsayılan toplam VRAM (MiB).
pub const DEFAULT_VRAM_TOTAL_MIB: u64 = 8192;

/// Masaüstü / Vulkan sürücü payı için ayrılan varsayılan VRAM rezervi (MiB).
pub const DEFAULT_VRAM_RESERVE_MIB: u64 = 512;

/// `arclm` kullanıcı yapılandırması.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Config {
    /// GGUF modellerinin taranacağı dizinler.
    pub model_dirs: Vec<PathBuf>,
    /// `llama-server` ikili yolu.
    pub llama_server_path: PathBuf,
    /// `llama-bench` ikili yolu.
    pub llama_bench_path: PathBuf,
    /// Kıyaslama (benchmark) SQLite veritabanı yolu.
    pub db_path: PathBuf,
    /// Varsayılan dinleme adresi.
    pub default_host: String,
    /// Varsayılan sunucu portu.
    pub default_port: u16,
    /// Varsayılan bağlam boyutu (`--ctx-size`).
    pub default_ctx: u32,
    /// Varsayılan CPU iş parçacığı sayısı (`--threads`, 0 = otomatik).
    pub default_threads: u32,
    /// GPU VRAM toplam kapasitesi (MiB); i915 sysfs'de toplam yoksa bu kullanılır.
    pub vram_total_mib: u64,
    /// VRAM offload hesabında ayrılacak emniyet payı (MiB).
    pub vram_reserve_mib: u64,
    /// Hugging Face varsayılan revizyon (`main`).
    pub hf_revision: String,
}

impl Default for Config {
    fn default() -> Self {
        let data_dir = default_data_dir();
        Self {
            model_dirs: vec![data_dir.join("models")],
            llama_server_path: PathBuf::from(DEFAULT_LLAMA_SERVER_PATH),
            llama_bench_path: PathBuf::from(DEFAULT_LLAMA_BENCH_PATH),
            db_path: data_dir.join("arclm.db"),
            default_host: "127.0.0.1".to_owned(),
            default_port: 8080,
            default_ctx: 4096,
            default_threads: default_thread_count(),
            vram_total_mib: DEFAULT_VRAM_TOTAL_MIB,
            vram_reserve_mib: DEFAULT_VRAM_RESERVE_MIB,
            hf_revision: "main".to_owned(),
        }
    }
}

impl Config {
    /// Varsayılan yapılandırma dosya yolu (`~/.config/arclm/config.toml`).
    pub fn default_path() -> PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| PathBuf::from(".config"))
            .join("arclm")
            .join("config.toml")
    }

    /// Varsayılan yoldan yapılandırmayı yükler; dosya yoksa varsayılanı döndürür.
    pub fn load_default() -> Result<Self> {
        let path = Self::default_path();
        if path.exists() {
            Self::load_from(&path)
        } else {
            Ok(Self::default())
        }
    }

    /// Verilen TOML dosyasından yapılandırmayı okur ve `~` öneklerini genişletir.
    pub fn load_from(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let mut cfg: Self = toml::from_str(&raw).map_err(|e| Error::Config(e.to_string()))?;
        cfg.expand_tilde();
        // Varsayılan model dizini her zaman en azından mevcut olsun
        let default_models = default_data_dir().join("models");
        if cfg.model_dirs.is_empty() {
            cfg.model_dirs.push(default_models);
        }
        Ok(cfg)
    }

    /// Yapılandırmayı verilen TOML dosyasına yazar (üst dizinleri oluşturur).
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| Error::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let content = toml::to_string_pretty(self).map_err(|e| Error::Config(e.to_string()))?;
        std::fs::write(path, content).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    /// İndirilen modellerin kaydedileceği birincil dizin.
    pub fn primary_model_dir(&self) -> PathBuf {
        self.model_dirs
            .first()
            .cloned()
            .unwrap_or_else(|| default_data_dir().join("models"))
    }

    /// Yapılandırma yollarındaki baştaki `~/` ifadesini ev dizinine genişletir.
    fn expand_tilde(&mut self) {
        for dir in &mut self.model_dirs {
            *dir = expand_path(dir);
        }
        self.llama_server_path = expand_path(&self.llama_server_path);
        self.llama_bench_path = expand_path(&self.llama_bench_path);
        self.db_path = expand_path(&self.db_path);
    }
}

/// Varsayılan veri dizini (`~/.local/share/arclm`).
pub fn default_data_dir() -> PathBuf {
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from(".local/share"))
        .join("arclm")
}

/// Varsayılan CPU iş parçacığı sayısı (mantıksal çekirdek / 2, en az 4).
fn default_thread_count() -> u32 {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);
    (cpus / 2).max(4)
}

/// `~/...` önekli yolu ev dizinine çevirir.
pub fn expand_path(path: &Path) -> PathBuf {
    if let Some(s) = path.to_str()
        && let Some(rest) = s.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varsayilan_yapilandirma_tutarli() {
        let cfg = Config::default();
        assert_eq!(
            cfg.llama_server_path,
            PathBuf::from(DEFAULT_LLAMA_SERVER_PATH)
        );
        assert_eq!(cfg.vram_total_mib, 8192);
        assert_eq!(cfg.default_port, 8080);
        assert!(!cfg.model_dirs.is_empty());
    }

    #[test]
    fn toml_kaydet_ve_yukle() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("config.toml");
        let cfg = Config {
            default_port: 9931,
            vram_total_mib: 8128,
            ..Config::default()
        };
        cfg.save_to(&path).expect("kaydet");
        let loaded = Config::load_from(&path).expect("yukle");
        assert_eq!(loaded.default_port, 9931);
        assert_eq!(loaded.vram_total_mib, 8128);
    }

    #[test]
    fn kismi_toml_varsayilanlari_korur() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let path = tmp.path().join("partial.toml");
        std::fs::write(&path, "default_port = 11434\ndefault_ctx = 8192\n").expect("yaz");
        let loaded = Config::load_from(&path).expect("yukle");
        assert_eq!(loaded.default_port, 11434);
        assert_eq!(loaded.default_ctx, 8192);
        assert_eq!(loaded.vram_total_mib, DEFAULT_VRAM_TOTAL_MIB);
    }
}
