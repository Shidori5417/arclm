//! Hugging Face Hub GGUF indiricisi: ilerleme bildirimi ve devam ettirme (HTTP Range).

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use reqwest::StatusCode;
use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE, USER_AGENT};

use crate::error::{Error, Result};

/// Varsayılan Hugging Face Hub taban URL'si.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

/// İndirme isteği parametreleri.
#[derive(Debug, Clone)]
pub struct DownloadRequest {
    /// Taban URL (varsayılan `https://huggingface.co`; testlerde yerel mock URL).
    pub base_url: String,
    /// Hugging Face deposu (örn. `Qwen/Qwen2.5-3B-Instruct-GGUF`).
    pub repo: String,
    /// Depo içindeki dosya yolu (örn. `qwen2.5-3b-instruct-q4_k_m.gguf`).
    pub filename: String,
    /// Dal/etiket revizyonu (varsayılan `main`).
    pub revision: String,
    /// Hedef kayıt dizini.
    pub dest_dir: PathBuf,
    /// İsteğe bağlı Hugging Face erişim anahtarı (`HF_TOKEN`).
    pub token: Option<String>,
}

impl DownloadRequest {
    /// Varsayılan Hugging Face Hub için yeni indirme isteği oluşturur.
    pub fn huggingface(
        repo: impl Into<String>,
        filename: impl Into<String>,
        dest_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            base_url: DEFAULT_HF_BASE_URL.to_owned(),
            repo: repo.into(),
            filename: filename.into(),
            revision: "main".to_owned(),
            dest_dir: dest_dir.into(),
            token: std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()),
        }
    }

    /// İndirme URL'sini üretir.
    pub fn resolve_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        let repo = self.repo.trim_matches('/');
        let file = self.filename.trim_start_matches('/');
        format!("{base}/{repo}/resolve/{}/{file}", self.revision)
    }

    /// Hedef son dosya yolunu döndürür (dizin ayırıcılarını yalnızca taban ada indirger).
    pub fn dest_path(&self) -> PathBuf {
        let base_name = Path::new(&self.filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf");
        self.dest_dir.join(base_name)
    }
}

/// İndirme ilerleme bilgisi.
#[derive(Debug, Clone)]
pub struct DownloadProgress {
    /// Şimdiye kadar indirilen toplam bayt (kaldığı yerden devam dahil).
    pub downloaded_bytes: u64,
    /// Biliniyorsa toplam dosya boyutu (bayt).
    pub total_bytes: Option<u64>,
    /// Anlık ortalama indirme hızı (bayt/sn).
    pub bytes_per_sec: f64,
    /// Yarım kalan dosyadan devam edilip edilmediği.
    pub resumed: bool,
}

impl DownloadProgress {
    /// Yüzde ilerleme (`0.0..=100.0`).
    pub fn percent(&self) -> Option<f64> {
        let total = self.total_bytes?;
        if total == 0 {
            return Some(100.0);
        }
        Some((self.downloaded_bytes as f64 / total as f64 * 100.0).min(100.0))
    }
}

/// Tamamlanan indirme sonucu.
#[derive(Debug, Clone)]
pub struct DownloadResult {
    /// Son dosya yolu.
    pub path: PathBuf,
    /// Dosyanın toplam bayt boyutu.
    pub total_bytes: u64,
    /// Önceki `.part` dosyasından devam edilip edilmediği.
    pub resumed: bool,
}

/// GGUF dosyasını Hugging Face'ten (veya mock sunucudan) indirir; `.part` dosyası
/// varsa `Range` başlığıyla kaldığı yerden devam eder.
pub fn download_gguf<F>(
    req: &DownloadRequest,
    cancel: Option<Arc<AtomicBool>>,
    mut on_progress: F,
) -> Result<DownloadResult>
where
    F: FnMut(&DownloadProgress),
{
    if req.repo.trim().is_empty() || req.filename.trim().is_empty() {
        return Err(Error::Download(
            "depo adı ve dosya adı boş olamaz".to_owned(),
        ));
    }

    std::fs::create_dir_all(&req.dest_dir).map_err(|source| Error::Io {
        path: req.dest_dir.clone(),
        source,
    })?;

    let final_path = req.dest_path();
    let part_path = PathBuf::from(format!("{}.part", final_path.display()));

    let existing_len = part_path.metadata().map(|m| m.len()).unwrap_or(0);
    let url = req.resolve_url();

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| Error::Download(format!("HTTP istemcisi kurulamadı: {e}")))?;

    let mut http_req = client
        .get(&url)
        .header(USER_AGENT, format!("arclm/{}", env!("CARGO_PKG_VERSION")));

    if let Some(tok) = &req.token {
        http_req = http_req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    if existing_len > 0 {
        http_req = http_req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let mut resp = http_req
        .send()
        .map_err(|e| Error::Download(format!("bağlantı hatası ({url}): {e}")))?;

    let status = resp.status();

    // 416 Range Not Satisfiable: `.part` dosyası zaten tamamlanmış olabilir veya geçersizdir.
    if status == StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
        if let Some(total) = parse_content_range_total(resp.headers().get(CONTENT_RANGE))
            && total == existing_len
        {
            std::fs::rename(&part_path, &final_path).map_err(|source| Error::Io {
                path: final_path.clone(),
                source,
            })?;
            on_progress(&DownloadProgress {
                downloaded_bytes: total,
                total_bytes: Some(total),
                bytes_per_sec: 0.0,
                resumed: true,
            });
            return Ok(DownloadResult {
                path: final_path,
                total_bytes: total,
                resumed: true,
            });
        }
        return Err(Error::Download(format!(
            "sunucu Range isteğini reddetti (HTTP 416); bozuk .part dosyasını silin: {}",
            part_path.display()
        )));
    }

    if !status.is_success() {
        return Err(Error::Download(format!(
            "indirme başarısız (HTTP {}): {url}",
            status.as_u16()
        )));
    }

    let resumed = status == StatusCode::PARTIAL_CONTENT && existing_len > 0;
    let total_bytes = if resumed {
        parse_content_range_total(resp.headers().get(CONTENT_RANGE)).or_else(|| {
            parse_content_length(resp.headers().get(CONTENT_LENGTH)).map(|rem| existing_len + rem)
        })
    } else {
        parse_content_length(resp.headers().get(CONTENT_LENGTH))
    };

    let mut file: File = if resumed {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .map_err(|source| Error::Io {
                path: part_path.clone(),
                source,
            })?
    } else {
        File::create(&part_path).map_err(|source| Error::Io {
            path: part_path.clone(),
            source,
        })?
    };

    let mut downloaded = if resumed { existing_len } else { 0 };
    let session_start_bytes = downloaded;
    let started = Instant::now();
    let mut last_report = Instant::now();
    let mut buf = vec![0u8; 64 * 1024];

    on_progress(&DownloadProgress {
        downloaded_bytes: downloaded,
        total_bytes,
        bytes_per_sec: 0.0,
        resumed,
    });

    loop {
        if cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            let _ = file.flush();
            return Err(Error::Cancelled);
        }

        let n = resp
            .read(&mut buf)
            .map_err(|e| Error::Download(format!("akış okuma hatası: {e}")))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|source| Error::Io {
            path: part_path.clone(),
            source,
        })?;
        downloaded += n as u64;

        if last_report.elapsed() >= Duration::from_millis(100) {
            let elapsed = started.elapsed().as_secs_f64().max(0.001);
            let speed = (downloaded - session_start_bytes) as f64 / elapsed;
            on_progress(&DownloadProgress {
                downloaded_bytes: downloaded,
                total_bytes,
                bytes_per_sec: speed,
                resumed,
            });
            last_report = Instant::now();
        }
    }

    file.flush().map_err(|source| Error::Io {
        path: part_path.clone(),
        source,
    })?;
    drop(file);

    if let Some(expected) = total_bytes
        && downloaded != expected
    {
        return Err(Error::Download(format!(
            "eksik indirme: {downloaded}/{expected} bayt alındı (tekrar çalıştırarak devam edebilirsiniz)"
        )));
    }

    std::fs::rename(&part_path, &final_path).map_err(|source| Error::Io {
        path: final_path.clone(),
        source,
    })?;

    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    let speed = (downloaded - session_start_bytes) as f64 / elapsed;
    on_progress(&DownloadProgress {
        downloaded_bytes: downloaded,
        total_bytes: Some(downloaded),
        bytes_per_sec: speed,
        resumed,
    });

    Ok(DownloadResult {
        path: final_path,
        total_bytes: downloaded,
        resumed,
    })
}

fn parse_content_length(val: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    val?.to_str().ok()?.trim().parse().ok()
}

/// `Content-Range: bytes 100-199/200` veya `bytes */200` başlığından toplam boyutu çıkarır.
fn parse_content_range_total(val: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    let s = val?.to_str().ok()?;
    let (_, total) = s.rsplit_once('/')?;
    total.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    /// Gerçek ağa çıkmadan HTTP 200 / 206 Range / 404 yanıtı veren yerel test sunucusu.
    fn spawn_mock_hf(
        payload: Vec<u8>,
        expected_path: &'static str,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let base_url = format!("http://{addr}");

        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                let mut req_line = String::new();
                let _ = reader.read_line(&mut req_line);
                let path = req_line.split_whitespace().nth(1).unwrap_or("");

                let mut range_start: Option<usize> = None;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    if let Some(rest) = line.to_ascii_lowercase().strip_prefix("range: bytes=")
                        && let Some((start_str, _)) = rest.trim().split_once('-')
                    {
                        range_start = start_str.parse().ok();
                    }
                }

                if path != expected_path {
                    let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
                    let _ = stream.write_all(resp.as_bytes());
                    return;
                }

                if let Some(start) = range_start {
                    if start < payload.len() {
                        let slice = &payload[start..];
                        let end = payload.len() - 1;
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                            slice.len(),
                            payload.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(slice);
                    } else {
                        let header = format!(
                            "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            payload.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                    }
                } else {
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(&payload);
                }
            }
        });

        (base_url, handle)
    }

    #[test]
    fn mock_sifirdan_indirme_ve_ilerleme() {
        let payload: Vec<u8> = (0..16_384).map(|i| (i % 251) as u8).collect();
        let (base_url, server) = spawn_mock_hf(payload.clone(), "/org/repo/resolve/main/mini.gguf");

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url,
            repo: "org/repo".into(),
            filename: "mini.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let mut progress_calls = 0usize;
        let res = download_gguf(&req, None, |_| progress_calls += 1).expect("indirme başarılı");
        server.join().expect("server");

        assert!(!res.resumed);
        assert_eq!(res.total_bytes, payload.len() as u64);
        assert!(progress_calls >= 2);
        assert_eq!(std::fs::read(&res.path).expect("oku"), payload);
    }

    #[test]
    fn mock_yarim_indirmeden_devam_etme() {
        let payload: Vec<u8> = (0..12_000).map(|i| ((i * 7) % 256) as u8).collect();
        let (base_url, server) =
            spawn_mock_hf(payload.clone(), "/org/repo/resolve/main/resume.gguf");

        let tmp = tempfile::tempdir().expect("tempdir");
        // İlk 4000 bayt zaten .part dosyasında olsun
        let part_path = tmp.path().join("resume.gguf.part");
        std::fs::write(&part_path, &payload[..4000]).expect("part yaz");

        let req = DownloadRequest {
            base_url,
            repo: "org/repo".into(),
            filename: "resume.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let res = download_gguf(&req, None, |_| {}).expect("devam başarılı");
        server.join().expect("server");

        assert!(res.resumed);
        assert_eq!(res.total_bytes, payload.len() as u64);
        assert!(!part_path.exists());
        assert_eq!(std::fs::read(&res.path).expect("oku"), payload);
    }

    #[test]
    fn mock_404_hata_doner() {
        let (base_url, server) = spawn_mock_hf(vec![1, 2, 3], "/org/repo/resolve/main/var.gguf");
        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url,
            repo: "org/repo".into(),
            filename: "yok.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let err = download_gguf(&req, None, |_| {}).expect_err("404 dönmeli");
        server.join().expect("server");
        assert!(err.to_string().contains("404"));
    }
}
