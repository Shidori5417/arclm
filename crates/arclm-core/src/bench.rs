//! `llama-bench` çalıştırıcısı, JSON çıktı ayrıştırıcısı ve SQLite kıyaslama deposu.

use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::Utc;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// `llama-bench` çalıştırma parametreleri.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchParams {
    /// Test edilecek GGUF model dosyası.
    pub model_path: PathBuf,
    /// GPU'ya aktarılacak katman sayısı (`-ngl`).
    pub ngl: u32,
    /// CPU iş parçacığı sayısı (`-t`).
    pub threads: u32,
    /// Prompt uzunluğu (`-p`, varsayılan 512).
    pub n_prompt: u32,
    /// Üretilecek token sayısı (`-n`, varsayılan 128).
    pub n_gen: u32,
    /// Tekrar sayısı (`-r`, varsayılan 3).
    pub repetitions: u32,
    /// İsteğe bağlı kullanıcı notu.
    pub notes: String,
}

impl BenchParams {
    /// Varsayılan `pp512` / `tg128` (3 tekrar) parametreleri.
    pub fn with_defaults(model_path: PathBuf, ngl: u32, threads: u32) -> Self {
        Self {
            model_path,
            ngl,
            threads,
            n_prompt: 512,
            n_gen: 128,
            repetitions: 3,
            notes: String::new(),
        }
    }
}

/// SQLite'ta saklanan tek bir kıyaslama çalıştırması (prompt + üretim özet satırı).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchRun {
    /// Veritabanı kimliği (`insert` sonrası atanır).
    pub id: i64,
    /// RFC 3339 (UTC) çalıştırma zamanı.
    pub created_at: String,
    /// Görünen model adı / dosya adı.
    pub model_name: String,
    /// Modelin tam dosya yolu.
    pub model_path: String,
    /// `llama-bench` tarafından bildirilen model türü / kuantizasyon.
    pub model_type: String,
    /// Model boyutu (bayt).
    pub model_size: u64,
    /// Etkin arka uçlar (örn. `Vulkan`).
    pub backends: String,
    /// GPU bilgisi (örn. `Intel(R) Arc(tm) A750 Graphics`).
    pub gpu_info: String,
    /// GPU katman sayısı (`n_gpu_layers`).
    pub n_gpu_layers: u32,
    /// İş parçacığı sayısı (`n_threads`).
    pub n_threads: u32,
    /// Test edilen prompt token sayısı (`pp`).
    pub n_prompt: u32,
    /// Test edilen üretim token sayısı (`tg`).
    pub n_gen: u32,
    /// Prompt işleme hızı (token/s).
    pub prompt_ts: f64,
    /// Prompt hızı standart sapması (token/s).
    pub prompt_stddev: f64,
    /// Token üretim hızı (token/s).
    pub gen_ts: f64,
    /// Token üretim hızı standart sapması (token/s).
    pub gen_stddev: f64,
    /// İsteğe bağlı not.
    pub notes: String,
}

/// `llama-bench -o json` dizisindeki tek test girdisi.
#[derive(Debug, Deserialize)]
struct RawBenchEntry {
    #[serde(default)]
    model_filename: String,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    model_size: u64,
    #[serde(default)]
    backends: String,
    #[serde(default)]
    gpu_info: String,
    #[serde(default)]
    n_gpu_layers: i64,
    #[serde(default)]
    n_threads: i64,
    #[serde(default)]
    n_prompt: u32,
    #[serde(default)]
    n_gen: u32,
    #[serde(default)]
    avg_ts: f64,
    #[serde(default)]
    stddev_ts: f64,
}

/// `llama-bench` ikilisini çözümler: yapılandırılan yol varsa o, yoksa `PATH` içinde arar.
pub fn resolve_bench_binary(configured: &Path) -> Option<PathBuf> {
    if configured.is_file() {
        return Some(configured.to_path_buf());
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("llama-bench");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// `llama-bench` sürecini `-o json` ile çalıştırır ve sonucu ayrıştırır.
pub fn run_llama_bench(configured_bin: &Path, params: &BenchParams) -> Result<BenchRun> {
    let Some(bench_bin) = resolve_bench_binary(configured_bin) else {
        return Err(Error::Process(format!(
            "llama-bench ikilisi bulunamadı ({}). llama.cpp derleme dizininde \
             `cmake --build build --target llama-bench` ile derleyebilir veya \
             config.toml içinde llama_bench_path ayarlayabilirsiniz.",
            configured_bin.display()
        )));
    };
    if !params.model_path.is_file() {
        return Err(Error::ModelNotFound(
            params.model_path.display().to_string(),
        ));
    }

    let mut cmd = Command::new(&bench_bin);
    cmd.args([
        "-m",
        &params.model_path.to_string_lossy(),
        "-ngl",
        &params.ngl.to_string(),
        "-t",
        &params.threads.to_string(),
        "-p",
        &params.n_prompt.to_string(),
        "-n",
        &params.n_gen.to_string(),
        "-r",
        &params.repetitions.to_string(),
        "-o",
        "json",
    ]);

    if let Some(bin_dir) = bench_bin.parent() {
        let current_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let new_ld = if current_ld.is_empty() {
            bin_dir.to_string_lossy().into_owned()
        } else {
            format!("{}:{current_ld}", bin_dir.display())
        };
        cmd.env("LD_LIBRARY_PATH", new_ld);
    }

    let output = cmd.output().map_err(|e| {
        Error::Process(format!(
            "llama-bench çalıştırılamadı ({}): {e}",
            bench_bin.display()
        ))
    })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::Process(format!(
            "llama-bench hata ile çıktı ({}): {}",
            output.status,
            stderr.trim()
        )));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_llama_bench_json(&stdout, params)
}

/// `llama-bench -o json` çıktısını tek bir `BenchRun` kaydına birleştirir.
pub fn parse_llama_bench_json(json_text: &str, params: &BenchParams) -> Result<BenchRun> {
    // Bazı sürümler JSON'dan önce bilgi satırı basabilir; ilk `[` karakterinden itibaren ayrıştır.
    let trimmed = match json_text.find('[') {
        Some(idx) => &json_text[idx..],
        None => json_text.trim(),
    };
    let entries: Vec<RawBenchEntry> = serde_json::from_str(trimmed)?;
    if entries.is_empty() {
        return Err(Error::Process(
            "llama-bench boş JSON dizisi döndürdü".to_owned(),
        ));
    }

    let first = &entries[0];
    let mut prompt_ts = 0.0;
    let mut prompt_stddev = 0.0;
    let mut gen_ts = 0.0;
    let mut gen_stddev = 0.0;
    let mut n_prompt = params.n_prompt;
    let mut n_gen = params.n_gen;

    for e in &entries {
        if e.n_prompt > 0 && e.n_gen == 0 {
            prompt_ts = e.avg_ts;
            prompt_stddev = e.stddev_ts;
            n_prompt = e.n_prompt;
        } else if e.n_gen > 0 {
            gen_ts = e.avg_ts;
            gen_stddev = e.stddev_ts;
            n_gen = e.n_gen;
        }
    }

    let model_name = Path::new(&first.model_filename)
        .file_name()
        .or_else(|| params.model_path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_owned();

    Ok(BenchRun {
        id: 0,
        created_at: Utc::now().to_rfc3339(),
        model_name,
        model_path: params.model_path.to_string_lossy().into_owned(),
        model_type: first.model_type.clone(),
        model_size: first.model_size,
        backends: first.backends.clone(),
        gpu_info: first.gpu_info.clone(),
        n_gpu_layers: u32::try_from(first.n_gpu_layers.max(0)).unwrap_or(params.ngl),
        n_threads: u32::try_from(first.n_threads.max(0)).unwrap_or(params.threads),
        n_prompt,
        n_gen,
        prompt_ts,
        prompt_stddev,
        gen_ts,
        gen_stddev,
        notes: params.notes.clone(),
    })
}

/// Kıyaslama sonuçlarını saklayan SQLite deposu.
pub struct BenchStore {
    conn: Connection,
}

impl BenchStore {
    /// Diskteki SQLite veritabanını açar (yoksa üst dizinlerle birlikte oluşturur).
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| Error::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let conn = Connection::open(path)?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    /// Bellek içi SQLite veritabanı (testler için).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS bench_runs (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at    TEXT    NOT NULL,
                model_name    TEXT    NOT NULL,
                model_path    TEXT    NOT NULL,
                model_type    TEXT    NOT NULL,
                model_size    INTEGER NOT NULL,
                backends      TEXT    NOT NULL,
                gpu_info      TEXT    NOT NULL,
                n_gpu_layers  INTEGER NOT NULL,
                n_threads     INTEGER NOT NULL,
                n_prompt      INTEGER NOT NULL,
                n_gen         INTEGER NOT NULL,
                prompt_ts     REAL    NOT NULL,
                prompt_stddev REAL    NOT NULL,
                gen_ts        REAL    NOT NULL,
                gen_stddev    REAL    NOT NULL,
                notes         TEXT    NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_bench_model ON bench_runs(model_name);
            CREATE INDEX IF NOT EXISTS idx_bench_created ON bench_runs(created_at DESC);",
        )?;
        Ok(())
    }

    /// Yeni bir kıyaslama sonucunu veritabanına ekler ve atanan kimliği döndürür.
    pub fn insert(&self, run: &BenchRun) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO bench_runs (
                created_at, model_name, model_path, model_type, model_size,
                backends, gpu_info, n_gpu_layers, n_threads, n_prompt, n_gen,
                prompt_ts, prompt_stddev, gen_ts, gen_stddev, notes
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                run.created_at,
                run.model_name,
                run.model_path,
                run.model_type,
                run.model_size as i64,
                run.backends,
                run.gpu_info,
                run.n_gpu_layers,
                run.n_threads,
                run.n_prompt,
                run.n_gen,
                run.prompt_ts,
                run.prompt_stddev,
                run.gen_ts,
                run.gen_stddev,
                run.notes,
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Tüm kayıtları en yeniden en eskiye sıralı döndürür.
    pub fn list_all(&self) -> Result<Vec<BenchRun>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, model_name, model_path, model_type, model_size,
                    backends, gpu_info, n_gpu_layers, n_threads, n_prompt, n_gen,
                    prompt_ts, prompt_stddev, gen_ts, gen_stddev, notes
             FROM bench_runs
             ORDER BY id DESC",
        )?;
        let rows = stmt.query_map([], map_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Belirli bir model adı alt-dizesine uyan kayıtları üretim hızına (tok/s) göre sıralı döndürür.
    pub fn compare_model(&self, model_filter: &str) -> Result<Vec<BenchRun>> {
        let escaped = escape_like_pattern(model_filter);
        let pattern = format!("%{escaped}%");
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, model_name, model_path, model_type, model_size,
                    backends, gpu_info, n_gpu_layers, n_threads, n_prompt, n_gen,
                    prompt_ts, prompt_stddev, gen_ts, gen_stddev, notes
             FROM bench_runs
             WHERE lower(model_name) LIKE lower(?1) ESCAPE '\\'
             ORDER BY gen_ts DESC",
        )?;
        let rows = stmt.query_map([pattern], map_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Kimliğe göre bir kıyaslama kaydını siler.
    pub fn delete(&self, id: i64) -> Result<bool> {
        let affected = self
            .conn
            .execute("DELETE FROM bench_runs WHERE id = ?1", [id])?;
        Ok(affected > 0)
    }
}

/// SQLite `LIKE ... ESCAPE '\'` için `\`, `%` ve `_` karakterlerini kaçırır.
fn escape_like_pattern(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

fn map_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<BenchRun> {
    Ok(BenchRun {
        id: row.get(0)?,
        created_at: row.get(1)?,
        model_name: row.get(2)?,
        model_path: row.get(3)?,
        model_type: row.get(4)?,
        model_size: row.get::<_, i64>(5)?.max(0) as u64,
        backends: row.get(6)?,
        gpu_info: row.get(7)?,
        n_gpu_layers: row.get(8)?,
        n_threads: row.get(9)?,
        n_prompt: row.get(10)?,
        n_gen: row.get(11)?,
        prompt_ts: row.get(12)?,
        prompt_stddev: row.get(13)?,
        gen_ts: row.get(14)?,
        gen_stddev: row.get(15)?,
        notes: row.get(16)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_JSON: &str = r#"[
  {
    "model_filename": "/models/qwen2.5-7b-q4_k_m.gguf",
    "model_type": "qwen2 7B Q4_K - Medium",
    "model_size": 4683075584,
    "backends": "Vulkan",
    "gpu_info": "Intel(R) Arc(tm) A750 Graphics (DG2)",
    "n_gpu_layers": 28,
    "n_threads": 8,
    "n_prompt": 512,
    "n_gen": 0,
    "avg_ts": 412.85,
    "stddev_ts": 3.12
  },
  {
    "model_filename": "/models/qwen2.5-7b-q4_k_m.gguf",
    "model_type": "qwen2 7B Q4_K - Medium",
    "model_size": 4683075584,
    "backends": "Vulkan",
    "gpu_info": "Intel(R) Arc(tm) A750 Graphics (DG2)",
    "n_gpu_layers": 28,
    "n_threads": 8,
    "n_prompt": 0,
    "n_gen": 128,
    "avg_ts": 54.21,
    "stddev_ts": 0.45
  }
]"#;

    #[test]
    fn llama_bench_json_ayristirma() {
        let params =
            BenchParams::with_defaults(PathBuf::from("/models/qwen2.5-7b-q4_k_m.gguf"), 28, 8);
        let run = parse_llama_bench_json(SAMPLE_JSON, &params).expect("ayrıştırılmalı");
        assert_eq!(run.model_name, "qwen2.5-7b-q4_k_m.gguf");
        assert_eq!(run.backends, "Vulkan");
        assert_eq!(run.n_gpu_layers, 28);
        assert_eq!(run.n_prompt, 512);
        assert_eq!(run.n_gen, 128);
        assert!((run.prompt_ts - 412.85).abs() < 0.01);
        assert!((run.gen_ts - 54.21).abs() < 0.01);
    }

    #[test]
    fn sqlite_kayit_ekle_karsilastir_sil() {
        let store = BenchStore::open_in_memory().expect("db");
        let params =
            BenchParams::with_defaults(PathBuf::from("/models/qwen2.5-7b-q4_k_m.gguf"), 28, 8);
        let mut r1 = parse_llama_bench_json(SAMPLE_JSON, &params).expect("parse");
        r1.gen_ts = 48.0;
        r1.n_gpu_layers = 20;

        let mut r2 = r1.clone();
        r2.gen_ts = 56.5;
        r2.n_gpu_layers = 28;

        let id1 = store.insert(&r1).expect("insert 1");
        let id2 = store.insert(&r2).expect("insert 2");
        assert_ne!(id1, id2);

        let all = store.list_all().expect("list");
        assert_eq!(all.len(), 2);

        let compared = store.compare_model("qwen2.5").expect("compare");
        assert_eq!(compared.len(), 2);
        // gen_ts DESC sırası: en hızlı ilk sırada
        assert_eq!(compared[0].n_gpu_layers, 28);
        assert_eq!(compared[1].n_gpu_layers, 20);

        assert!(store.delete(id1).expect("delete"));
        assert_eq!(store.list_all().expect("list").len(), 1);
    }

    #[test]
    fn compare_model_like_joker_karakterlerini_kacirir() {
        let store = BenchStore::open_in_memory().expect("db");
        let params =
            BenchParams::with_defaults(PathBuf::from("/models/qwen2.5-7b-q4_k_m.gguf"), 28, 8);
        let base = parse_llama_bench_json(SAMPLE_JSON, &params).expect("parse");

        let mut underscore_real = base.clone();
        underscore_real.model_name = "qwen2.5-7b-q4_k_m.gguf".into();
        let mut underscore_fake = base.clone();
        underscore_fake.model_name = "qwen2.5-7b-q4XkXm.gguf".into();
        let mut percent_model = base.clone();
        percent_model.model_name = "model-100%-quant.gguf".into();

        store.insert(&underscore_real).expect("insert 1");
        store.insert(&underscore_fake).expect("insert 2");
        store.insert(&percent_model).expect("insert 3");

        // `_` tek karakter jokeri gibi davranmamalı
        let by_underscore = store.compare_model("q4_k").expect("compare _");
        assert_eq!(by_underscore.len(), 1);
        assert_eq!(by_underscore[0].model_name, "qwen2.5-7b-q4_k_m.gguf");

        // `%` tüm satırları eşlememeli
        let by_percent = store.compare_model("%").expect("compare %");
        assert_eq!(by_percent.len(), 1);
        assert_eq!(by_percent[0].model_name, "model-100%-quant.gguf");
    }

    #[cfg(unix)]
    #[test]
    fn mock_llama_bench_ikilisi_ile_calistirma() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = tempfile::tempdir().expect("tempdir");
        let model = tmp.path().join("dummy.gguf");
        std::fs::write(&model, b"GGUF").expect("model");

        let script = tmp.path().join("llama-bench");
        std::fs::write(
            &script,
            format!("#!/bin/sh\ncat <<'EOF'\n{SAMPLE_JSON}\nEOF\n"),
        )
        .expect("script");
        let mut perms = std::fs::metadata(&script).expect("meta").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script, perms).expect("chmod");

        let params = BenchParams::with_defaults(model, 28, 8);
        let run = run_llama_bench(&script, &params).expect("mock bench çalışmalı");
        assert!((run.gen_ts - 54.21).abs() < 0.01);
        assert_eq!(run.backends, "Vulkan");
    }
}
