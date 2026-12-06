//! Çekirdek hata tipleri (`thiserror`).

use std::path::PathBuf;

/// `arclm-core` genel hata tipi.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Dosya sistemi veya G/Ç hatası.
    #[error("G/Ç hatası ({path}): {source}")]
    Io {
        /// İlgili yol.
        path: PathBuf,
        /// Altta yatan G/Ç hatası.
        #[source]
        source: std::io::Error,
    },

    /// Yapılandırma ayrıştırma/yazma hatası.
    #[error("yapılandırma hatası: {0}")]
    Config(String),

    /// GGUF başlık veya üstveri ayrıştırma hatası.
    #[error("GGUF hatası ({path}): {reason}")]
    Gguf {
        /// İlgili GGUF dosya yolu.
        path: PathBuf,
        /// Hata açıklaması.
        reason: String,
    },

    /// Model bulunamadı veya belirsiz eşleşme.
    #[error("model bulunamadı: {0}")]
    ModelNotFound(String),

    /// Hugging Face indirme hatası.
    #[error("indirme hatası: {0}")]
    Download(String),

    /// İndirme kullanıcı tarafından iptal edildi.
    #[error("indirme iptal edildi")]
    Cancelled,

    /// `llama-server` veya `llama-bench` süreç hatası.
    #[error("süreç hatası: {0}")]
    Process(String),

    /// HTTP iletişim hatası.
    #[error("HTTP hatası: {0}")]
    Http(String),

    /// SQLite veritabanı hatası.
    #[error("veritabanı hatası: {0}")]
    Database(#[from] rusqlite::Error),

    /// JSON ayrıştırma hatası.
    #[error("JSON ayrıştırma hatası: {0}")]
    Json(#[from] serde_json::Error),
}

/// sysfs/proc okuma hatası (arctop'tan uyarlandı).
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    /// Dosya veya dizin bulunamadı.
    #[error("bulunamadı: {0}")]
    NotFound(PathBuf),

    /// İzin reddedildi.
    #[error("izin yok: {0}")]
    PermissionDenied(PathBuf),

    /// İçerik beklenen biçimde ayrıştırılamadı.
    #[error("ayrıştırılamadı ({path}): {value:?}")]
    Parse {
        /// Dosya yolu.
        path: PathBuf,
        /// Ham metin değeri.
        value: String,
    },

    /// Diğer G/Ç hatası.
    #[error("G/Ç hatası ({path}): {source}")]
    Io {
        /// Dosya yolu.
        path: PathBuf,
        /// Kaynak hata.
        #[source]
        source: std::io::Error,
    },
}

impl ReadError {
    /// Kullanıcı arayüzünde gösterilecek kısa Türkçe neden metni.
    pub fn reason(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "yok",
            Self::PermissionDenied(_) => "izin yok",
            Self::Parse { .. } => "ayrıştırılamadı",
            Self::Io { .. } => "okunamadı",
        }
    }
}

/// Kolaylık `Result` takma adı.
pub type Result<T> = std::result::Result<T, Error>;
