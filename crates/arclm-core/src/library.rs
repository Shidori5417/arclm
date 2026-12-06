//! Yerel GGUF model kütüphanesi tarayıcısı ve model çözümleyici.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::error::{Error, Result};
use crate::gguf::{GgufMetadata, parse_gguf_file};
use crate::vram::{VramBudget, VramEstimate, estimate_vram_offload};

/// Özyinelemeli dizin tarama en fazla derinliği.
const MAX_SCAN_DEPTH: usize = 4;

/// Kütüphanedeki bir yerel GGUF modeli ve VRAM offload tahmini.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Dosya adı (örn. `qwen2.5-7b-q4_k_m.gguf`).
    pub filename: String,
    /// Ayrıştırılmış GGUF üstverisi.
    pub metadata: GgufMetadata,
    /// Varsayılan bütçe ile hesaplanmış VRAM offload tahmini.
    pub vram: VramEstimate,
}

/// Tarama sırasında okunamayan veya geçersiz GGUF dosyası uyarısı.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanIssue {
    /// Sorunlu dosya yolu.
    pub path: PathBuf,
    /// Hata açıklaması.
    pub reason: String,
}

/// Model kütüphanesi tarama sonucu.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LibraryScan {
    /// Başarıyla ayrıştırılan modeller (ada göre sıralı).
    pub models: Vec<ModelEntry>,
    /// Ayrıştırılamayan dosyalar.
    pub issues: Vec<ScanIssue>,
}

/// Yapılandırmadaki tüm model dizinlerini tarar.
pub fn scan_library(cfg: &Config) -> LibraryScan {
    let budget = VramBudget {
        total_mib: cfg.vram_total_mib,
        reserve_mib: cfg.vram_reserve_mib,
        ctx_size: cfg.default_ctx,
        ..VramBudget::default()
    };
    scan_dirs(&cfg.model_dirs, budget)
}

/// Verilen dizin listesinde `.gguf` dosyalarını tarar, tekilleştirir ve üstverilerini okur.
pub fn scan_dirs(dirs: &[PathBuf], budget: VramBudget) -> LibraryScan {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut files: Vec<PathBuf> = Vec::new();

    for dir in dirs {
        if dir.is_dir() {
            collect_gguf_files(dir, 0, &mut seen, &mut files);
        }
    }

    files.sort();
    let mut scan = LibraryScan::default();
    for path in files {
        match parse_gguf_file(&path) {
            Ok(metadata) => {
                let vram = estimate_vram_offload(&metadata, budget);
                let filename = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model.gguf")
                    .to_owned();
                scan.models.push(ModelEntry {
                    filename,
                    metadata,
                    vram,
                });
            }
            Err(err) => {
                scan.issues.push(ScanIssue {
                    path,
                    reason: err.to_string(),
                });
            }
        }
    }
    scan.models.sort_by(|a, b| {
        a.metadata
            .name
            .to_lowercase()
            .cmp(&b.metadata.name.to_lowercase())
    });
    scan
}

fn collect_gguf_files(
    dir: &Path,
    depth: usize,
    seen: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_gguf_files(&path, depth + 1, seen, out);
        } else if is_gguf_extension(&path) {
            let canonical = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if seen.insert(canonical) {
                out.push(path);
            }
        }
    }
}

fn is_gguf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// CLI argümanından (doğrudan dosya yolu, dosya adı veya model adı parçası) GGUF dosya yolunu çözer.
pub fn resolve_model_path(query: &str, cfg: &Config) -> Result<PathBuf> {
    let direct = PathBuf::from(query);
    if direct.is_file() {
        return Ok(direct);
    }

    // Dizinlerin içinde doğrudan görece yol olarak ara
    for dir in &cfg.model_dirs {
        let candidate = dir.join(query);
        if candidate.is_file() {
            return Ok(candidate);
        }
        let with_ext = dir.join(format!("{query}.gguf"));
        if with_ext.is_file() {
            return Ok(with_ext);
        }
    }

    // Kütüphane taraması üzerinden ad / alt-dize eşleşmesi
    let scan = scan_library(cfg);
    let q = query.to_ascii_lowercase();

    // Tam eşleşme öncelikli
    if let Some(m) = scan
        .models
        .iter()
        .find(|m| m.filename.to_ascii_lowercase() == q || m.metadata.name.to_ascii_lowercase() == q)
    {
        return Ok(m.metadata.path.clone());
    }

    // Parçalı eşleşme
    let matches: Vec<&ModelEntry> = scan
        .models
        .iter()
        .filter(|m| {
            m.filename.to_ascii_lowercase().contains(&q)
                || m.metadata.name.to_ascii_lowercase().contains(&q)
        })
        .collect();

    match matches.len() {
        1 => Ok(matches[0].metadata.path.clone()),
        0 => Err(Error::ModelNotFound(query.to_owned())),
        _ => {
            let names: Vec<&str> = matches.iter().map(|m| m.filename.as_str()).collect();
            Err(Error::ModelNotFound(format!(
                "'{query}' birden fazla modelle eşleşti: {}",
                names.join(", ")
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::build_test_gguf;

    #[test]
    fn dizin_tarama_ve_model_cozumleme() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let good_path = tmp.path().join("qwen2.5-3b-q4_k_m.gguf");
        let bad_path = tmp.path().join("bozuk.gguf");
        let ignored_path = tmp.path().join("notlar.txt");

        let data = build_test_gguf("Qwen2.5-3B", "qwen2", 36, 32768, 2048, 16, 2, 15, 32);
        std::fs::write(&good_path, data).expect("yaz");
        std::fs::write(&bad_path, b"INVALID").expect("yaz");
        std::fs::write(&ignored_path, b"hello").expect("yaz");

        let cfg = Config {
            model_dirs: vec![tmp.path().to_path_buf()],
            ..Config::default()
        };

        let scan = scan_library(&cfg);
        assert_eq!(scan.models.len(), 1);
        assert_eq!(scan.issues.len(), 1);
        assert_eq!(scan.models[0].metadata.name, "Qwen2.5-3B");

        // İsimle çözümleme
        let resolved = resolve_model_path("qwen2.5-3b", &cfg).expect("çözülmeli");
        assert_eq!(resolved, good_path);

        // Doğrudan yol ile çözümleme
        let direct = resolve_model_path(good_path.to_str().expect("utf8"), &cfg).expect("doğrudan");
        assert_eq!(direct, good_path);
    }
}
