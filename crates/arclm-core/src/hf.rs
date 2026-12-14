//! Hugging Face Hub GGUF indiricisi: ilerleme bildirimi, devam ettirme (HTTP Range),
//! SHA-256 içerik doğrulaması ve HTTPS anahtar güvenliği.

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use fs2::FileExt;
use reqwest::StatusCode;
use reqwest::blocking::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, ETAG, RANGE, USER_AGENT};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Varsayılan Hugging Face Hub taban URL'si.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

/// Sunucudan bu süre boyunca hiç veri gelmezse (yanıt başlığı beklerken veya akış okurken)
/// indirme kesilir. Süre toplam indirmeye değil, her bir okuma beklemesine uygulanır.
const BOSTA_ZAMAN_ASIMI: Duration = Duration::from_secs(30);

/// İptal bayrağının bloklayıcı ağ beklemesi sırasında ne sıklıkla yoklanacağı.
const IPTAL_YOKLAMA_ARALIGI: Duration = Duration::from_millis(100);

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

    /// Hugging Face tree API URL'sini üretir (`lfs.oid` SHA-256 sorgusu için).
    pub fn tree_api_url(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        let repo = self.repo.trim_matches('/');
        let file = self.filename.trim_start_matches('/');
        let subdir = Path::new(file)
            .parent()
            .and_then(|p| p.to_str())
            .filter(|s| !s.is_empty());
        match subdir {
            Some(sub) => format!("{base}/api/models/{repo}/tree/{}/{sub}", self.revision),
            None => format!("{base}/api/models/{repo}/tree/{}", self.revision),
        }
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

/// Token varsa taban URL'nin HTTPS (veya testler için yerel loopback) olduğunu doğrular.
pub fn validate_token_transport(base_url: &str, token: Option<&str>) -> Result<()> {
    let Some(tok) = token else {
        return Ok(());
    };
    if tok.is_empty() {
        return Ok(());
    }
    let parsed = reqwest::Url::parse(base_url)
        .map_err(|e| Error::Download(format!("geçersiz taban URL ({base_url}): {e}")))?;
    if parsed.scheme().eq_ignore_ascii_case("https") {
        return Ok(());
    }
    let is_loopback = parsed.scheme().eq_ignore_ascii_case("http")
        && matches!(
            parsed.host_str(),
            Some(h) if h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "[::1]"
        );
    if is_loopback {
        return Ok(());
    }
    Err(Error::Download(format!(
        "güvenlik hatası: HTTPS olmayan taban URL'ye ({base_url}) erişim anahtarı gönderilemez \
         (yalnızca https:// veya yerel localhost/127.0.0.1 adresleri kabul edilir)"
    )))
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
    /// İndirilen dosyanın hesaplanan SHA-256 özeti (küçük harf onaltılık).
    pub sha256: String,
    /// Sunucudan alınan beklenen SHA-256 ile doğrulamanın başarılı olup olmadığı.
    pub sha256_verified: bool,
    /// Beklenen SHA-256 alınamadıysa kullanıcıya gösterilecek uyarı.
    pub warning: Option<String>,
}

/// GGUF dosyasını Hugging Face'ten (veya mock sunucudan) indirir; `.part` dosyası
/// varsa `Range` başlığıyla kaldığı yerden devam eder ve indirme sonunda SHA-256
/// bütünlüğünü doğrular.
///
/// Sunucu 30 sn boyunca veri göndermezse indirme hata ile biter; `cancel` bayrağı
/// ağ beklemesi sürerken bile ~100 ms içinde fark edilir.
pub fn download_gguf<F>(
    req: &DownloadRequest,
    cancel: Option<Arc<AtomicBool>>,
    on_progress: F,
) -> Result<DownloadResult>
where
    F: FnMut(&DownloadProgress),
{
    download_gguf_zaman_asimli(req, cancel, BOSTA_ZAMAN_ASIMI, on_progress)
}

/// [`download_gguf`] ile aynıdır; boşta zaman aşımı parametre olarak verilir (testler için).
fn download_gguf_zaman_asimli<F>(
    req: &DownloadRequest,
    cancel: Option<Arc<AtomicBool>>,
    bosta_zaman_asimi: Duration,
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

    validate_token_transport(&req.base_url, req.token.as_deref())?;

    std::fs::create_dir_all(&req.dest_dir).map_err(|source| Error::Io {
        path: req.dest_dir.clone(),
        source,
    })?;

    let final_path = req.dest_path();
    let part_path = PathBuf::from(format!("{}.part", final_path.display()));

    // Kilit dosyası yerinde kalır; süreç sonlandığında işletim sistemi kilidi bırakır.
    let lock_path = PathBuf::from(format!("{}.lock", part_path.display()));
    let guard = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|source| Error::Io {
            path: lock_path.clone(),
            source,
        })?;
    guard
        .try_lock_exclusive()
        .map_err(|source| match source.kind() {
            std::io::ErrorKind::WouldBlock => {
                Error::Download("bu hedef için indirme zaten sürüyor".to_owned())
            }
            _ => Error::Io {
                path: lock_path,
                source,
            },
        })?;
    let mut existing_len = part_path.metadata().map(|m| m.len()).unwrap_or(0);
    let url = req.resolve_url();

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(20))
        // Bloklayıcı reqwest'te `timeout`, yanıt başlığı beklemesine ve her `Response::read`
        // çağrısına ayrı ayrı uygulanır (toplam indirme süresine değil): takılan sunucuyu keser.
        .timeout(bosta_zaman_asimi)
        .build()
        .map_err(|e| Error::Download(format!("HTTP istemcisi kurulamadı: {e}")))?;

    let mut resp = send_get_iptal_edilebilir(
        &client,
        &url,
        req.token.as_deref(),
        existing_len,
        cancel.as_ref(),
    )?;
    let mut status = resp.status();

    // 416 Range Not Satisfiable: `.part` dosyası zaten tamamlanmış olabilir veya geçersizdir.
    if status == StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
        let cr = parse_content_range(resp.headers().get(CONTENT_RANGE));
        if let Some(total) = cr.and_then(|c| c.total)
            && total == existing_len
        {
            let header_sha = extract_expected_sha256(resp.headers());
            drop(resp);
            let actual_sha = sha256_file(&part_path)?;
            let expected_sha = header_sha.or_else(|| fetch_expected_sha256_from_tree(&client, req));
            let (sha256_verified, warning) =
                verify_sha256(&actual_sha, expected_sha.as_deref(), &part_path)?;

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
                sha256: actual_sha,
                sha256_verified,
                warning,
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

    // 206 Partial Content yanıtında Content-Range başlangıç ofsetinin mevcut `.part`
    // boyutuna eşit olduğunu doğrula; uyuşmuyorsa `.part`'ı sil ve baştan indir.
    if status == StatusCode::PARTIAL_CONTENT && existing_len > 0 {
        let range_start =
            parse_content_range(resp.headers().get(CONTENT_RANGE)).and_then(|cr| cr.start);
        if range_start != Some(existing_len) {
            drop(resp);
            if part_path.exists() {
                std::fs::remove_file(&part_path).map_err(|source| Error::Io {
                    path: part_path.clone(),
                    source,
                })?;
            }
            existing_len = 0;
            resp =
                send_get_iptal_edilebilir(&client, &url, req.token.as_deref(), 0, cancel.as_ref())?;
            status = resp.status();
            if !status.is_success() {
                return Err(Error::Download(format!(
                    "baştan indirme başarısız (HTTP {}): {url}",
                    status.as_u16()
                )));
            }
        }
    }

    let resumed = status == StatusCode::PARTIAL_CONTENT && existing_len > 0;
    let header_sha = extract_expected_sha256(resp.headers());
    let total_bytes = if resumed {
        parse_content_range(resp.headers().get(CONTENT_RANGE))
            .and_then(|cr| cr.total)
            .or_else(|| {
                parse_content_length(resp.headers().get(CONTENT_LENGTH))
                    .map(|rem| existing_len + rem)
            })
    } else {
        parse_content_length(resp.headers().get(CONTENT_LENGTH))
    };

    let mut hasher = Sha256::new();
    let mut file: File = if resumed {
        hash_file_into(&part_path, &mut hasher)?;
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

    on_progress(&DownloadProgress {
        downloaded_bytes: downloaded,
        total_bytes,
        bytes_per_sec: 0.0,
        resumed,
    });

    // Bloklayıcı `resp.read` çağrısı iptal bayrağını yoklayamaz; bu yüzden okuma ayrı bir
    // iş parçacığında yapılır ve ana döngü kanalı kısa aralıklarla bekleyip bayrağa bakar.
    // Takılan sunucuda okuma iş parçacığı en geç `bosta_zaman_asimi` sonra hata ile sonlanır.
    let akis = akisi_baslat(resp);

    loop {
        if iptal_istendi(cancel.as_ref()) {
            let _ = file.flush();
            return Err(Error::Cancelled);
        }

        let parca = match akis.recv_timeout(IPTAL_YOKLAMA_ARALIGI) {
            Ok(Ok(parca)) => parca,
            Ok(Err(e)) => {
                let _ = file.flush();
                return Err(if zaman_asimi_mi(&e) {
                    Error::Download(format!(
                        "sunucu {} sn boyunca veri göndermedi, indirme kesildi \
                         (tekrar çalıştırarak devam edebilirsiniz)",
                        bosta_zaman_asimi.as_secs_f64().round()
                    ))
                } else {
                    Error::Download(format!("akış okuma hatası: {e}"))
                });
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                let _ = file.flush();
                return Err(Error::Download(
                    "akış okuma iş parçacığı beklenmedik biçimde sonlandı".to_owned(),
                ));
            }
        };
        if parca.is_empty() {
            break;
        }
        let n = parca.len();
        file.write_all(&parca).map_err(|source| Error::Io {
            path: part_path.clone(),
            source,
        })?;
        hasher.update(&parca);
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

    let actual_sha = encode_hex_lower(&hasher.finalize());
    let expected_sha = header_sha.or_else(|| fetch_expected_sha256_from_tree(&client, req));
    let (sha256_verified, warning) =
        verify_sha256(&actual_sha, expected_sha.as_deref(), &part_path)?;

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
        sha256: actual_sha,
        sha256_verified,
        warning,
    })
}

/// reqwest'in okuma zaman aşımı `io::Error` içine sarılı gelir; bunu diğer okuma hatalarından ayırır.
fn zaman_asimi_mi(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::TimedOut
        || e.get_ref()
            .and_then(|inner| inner.downcast_ref::<reqwest::Error>())
            .is_some_and(reqwest::Error::is_timeout)
}

fn iptal_istendi(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Yanıt gövdesini ayrı bir iş parçacığında okur ve 64 KiB'a kadar parçaları kanaldan iletir.
/// Akış sonunda boş bir parça, okuma hatasında `Err` gönderilir. Alıcı bırakılırsa
/// (iptal veya hata) iş parçacığı bir sonraki parçada ya da zaman aşımında kendiliğinden biter.
fn akisi_baslat(
    mut resp: reqwest::blocking::Response,
) -> std::sync::mpsc::Receiver<std::io::Result<Vec<u8>>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(4);
    std::thread::spawn(move || {
        loop {
            let mut buf = vec![0u8; 64 * 1024];
            let mesaj = match resp.read(&mut buf) {
                Ok(0) => Ok(Vec::new()),
                Ok(n) => {
                    buf.truncate(n);
                    Ok(buf)
                }
                Err(e) => Err(e),
            };
            let son = !matches!(&mesaj, Ok(parca) if !parca.is_empty());
            if tx.send(mesaj).is_err() || son {
                break;
            }
        }
    });
    rx
}

/// [`send_get`]'i ayrı iş parçacığında çalıştırır; yanıt başlığı beklenirken iptal
/// bayrağı ~100 ms içinde fark edilir.
fn send_get_iptal_edilebilir(
    client: &Client,
    url: &str,
    token: Option<&str>,
    range_start: u64,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<reqwest::blocking::Response> {
    if iptal_istendi(cancel) {
        return Err(Error::Cancelled);
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let client = client.clone();
    let url_sahip = url.to_owned();
    let token = token.map(str::to_owned);
    std::thread::spawn(move || {
        let _ = tx.send(send_get(&client, &url_sahip, token.as_deref(), range_start));
    });
    loop {
        match rx.recv_timeout(IPTAL_YOKLAMA_ARALIGI) {
            Ok(sonuc) => return sonuc,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if iptal_istendi(cancel) {
                    return Err(Error::Cancelled);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                return Err(Error::Download(format!(
                    "bağlantı iş parçacığı beklenmedik biçimde sonlandı ({url})"
                )));
            }
        }
    }
}

fn send_get(
    client: &Client,
    url: &str,
    token: Option<&str>,
    range_start: u64,
) -> Result<reqwest::blocking::Response> {
    let mut http_req = client
        .get(url)
        .header(USER_AGENT, format!("arclm/{}", env!("CARGO_PKG_VERSION")));

    if let Some(tok) = token
        && !tok.is_empty()
    {
        http_req = http_req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    if range_start > 0 {
        http_req = http_req.header(RANGE, format!("bytes={range_start}-"));
    }

    http_req
        .send()
        .map_err(|e| Error::Download(format!("bağlantı hatası ({url}): {e}")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContentRange {
    start: Option<u64>,
    end: Option<u64>,
    total: Option<u64>,
}

fn parse_content_length(val: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    val?.to_str().ok()?.trim().parse().ok()
}

/// `Content-Range: bytes 100-199/200`, `bytes 100-199/*` veya `bytes */200` başlığını ayrıştırır.
fn parse_content_range(val: Option<&reqwest::header::HeaderValue>) -> Option<ContentRange> {
    let raw = val?.to_str().ok()?.trim();
    let rest = raw
        .strip_prefix("bytes ")
        .or_else(|| raw.strip_prefix("BYTES "))?;
    let (range_part, total_part) = rest.split_once('/')?;
    let total_str = total_part.trim();
    let total = if total_str == "*" {
        None
    } else {
        Some(total_str.parse::<u64>().ok()?)
    };
    let range_str = range_part.trim();
    if range_str == "*" {
        return Some(ContentRange {
            start: None,
            end: None,
            total,
        });
    }
    let (start_s, end_s) = range_str.split_once('-')?;
    let start = start_s.trim().parse::<u64>().ok()?;
    let end = end_s.trim().parse::<u64>().ok()?;
    if start > end {
        return None;
    }
    Some(ContentRange {
        start: Some(start),
        end: Some(end),
        total,
    })
}

/// `X-Linked-Etag` veya `ETag` başlığından 64 karakterlik SHA-256 değerini çıkarır.
fn extract_expected_sha256(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("x-linked-etag")
        .and_then(|v| v.to_str().ok())
        .and_then(parse_sha256_etag)
        .or_else(|| {
            headers
                .get(ETAG)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_sha256_etag)
        })
}

fn parse_sha256_etag(raw: &str) -> Option<String> {
    let s = raw.trim();
    let s = s
        .strip_prefix("W/")
        .or_else(|| s.strip_prefix("w/"))
        .unwrap_or(s);
    let s = s.trim_matches('"');
    if s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(s.to_ascii_lowercase())
    } else {
        None
    }
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    path: String,
    lfs: Option<HfLfsMeta>,
}

#[derive(Debug, Deserialize)]
struct HfLfsMeta {
    oid: String,
}

/// `X-Linked-Etag` / `ETag` alınamadığında Hugging Face tree API'den `lfs.oid` SHA-256 sorgular.
fn fetch_expected_sha256_from_tree(client: &Client, req: &DownloadRequest) -> Option<String> {
    let url = req.tree_api_url();
    let mut http_req = client
        .get(&url)
        .timeout(Duration::from_secs(5))
        .header(USER_AGENT, format!("arclm/{}", env!("CARGO_PKG_VERSION")));
    if let Some(tok) = &req.token
        && !tok.is_empty()
    {
        http_req = http_req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = http_req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let entries: Vec<HfTreeEntry> = resp.json().ok()?;
    let target = req.filename.trim_start_matches('/');
    entries
        .into_iter()
        .find(|e| e.path == target)
        .and_then(|e| e.lfs)
        .and_then(|lfs| parse_sha256_etag(&lfs.oid))
}

fn verify_sha256(
    actual_sha: &str,
    expected_sha: Option<&str>,
    part_path: &Path,
) -> Result<(bool, Option<String>)> {
    match expected_sha {
        Some(expected) => {
            if expected.eq_ignore_ascii_case(actual_sha) {
                Ok((true, None))
            } else {
                // Bozuk `.part` dosyası bir sonraki çalıştırmada devam edilip aynı hatayla
                // takılmasın diye silinir.
                let cleanup = match std::fs::remove_file(part_path) {
                    Ok(()) => "bozuk kısmi dosya silindi, yeniden deneyin".to_owned(),
                    Err(e) => format!(
                        "bozuk kısmi dosya silinemedi ({e}); lütfen elle silin: {}",
                        part_path.display()
                    ),
                };
                Err(Error::Download(format!(
                    "SHA-256 doğrulama başarısız: beklenen {expected}, hesaplanan {actual_sha}; {cleanup}"
                )))
            }
        }
        None => Ok((
            false,
            Some(
                "Uyarı: sunucudan beklenen SHA-256 alınamadı; içerik bütünlük doğrulaması atlandı."
                    .to_owned(),
            ),
        )),
    }
}

fn hash_file_into(path: &Path, hasher: &mut Sha256) -> Result<u64> {
    let mut f = File::open(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok(total)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    hash_file_into(path, &mut hasher)?;
    Ok(encode_hex_lower(&hasher.finalize()))
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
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
    fn ikinci_indirme_mevcut_kismi_dosyayi_korur() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut req = DownloadRequest::huggingface("org/repo", "locked.gguf", temp.path());
        req.token = None;
        let part = temp.path().join("locked.gguf.part");
        std::fs::write(&part, b"partial").expect("write partial");
        let lock = File::create(temp.path().join("locked.gguf.part.lock")).expect("open lock");
        lock.try_lock_exclusive().expect("acquire lock");

        let result = download_gguf(&req, None, |_| {});
        assert!(
            matches!(result, Err(Error::Download(message)) if message.contains("zaten sürüyor"))
        );
        assert_eq!(std::fs::read(part).expect("read partial"), b"partial");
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
        // Mock ETag göndermediği için doğrulama atlandı uyarısı üretilmeli
        assert!(!res.sha256_verified);
        assert!(res.warning.is_some());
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

    fn sha256_bytes(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        encode_hex_lower(&h.finalize())
    }

    #[test]
    fn mock_sha256_dogru_hash_basarili() {
        let payload: Vec<u8> = (0..8192).map(|i| ((i * 13) % 251) as u8).collect();
        let expected_sha = sha256_bytes(&payload);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");

        let payload_srv = payload.clone();
        let sha_srv = expected_sha.clone();
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Linked-Etag: \"{sha_srv}\"\r\nConnection: close\r\n\r\n",
                    payload_srv.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&payload_srv);
            }
        });

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url: format!("http://{addr}"),
            repo: "org/repo".into(),
            filename: "ok.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let res = download_gguf(&req, None, |_| {}).expect("doğru SHA-256 başarılı olmalı");
        server.join().expect("server");

        assert!(res.sha256_verified);
        assert!(res.warning.is_none());
        assert_eq!(res.sha256, expected_sha);
        assert_eq!(std::fs::read(&res.path).expect("oku"), payload);
    }

    /// Her bağlantıda sırayla `(etag, gövde)` yanıtı veren yerel sunucu. Her bağlantının
    /// gördüğü `Range` başlığını (varsa) döndürür.
    fn spawn_mock_hf_sirali(
        yanitlar: Vec<(String, Vec<u8>)>,
    ) -> (String, thread::JoinHandle<Vec<Option<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = thread::spawn(move || {
            let mut range_basliklari = Vec::new();
            for (etag, govde) in yanitlar {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                let mut range = None;
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range = Some(line.trim().to_owned());
                    }
                }
                range_basliklari.push(range);
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"{etag}\"\r\nConnection: close\r\n\r\n",
                    govde.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&govde);
            }
            range_basliklari
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn mock_sha256_yanlis_hash_hata_ve_part_silinir() {
        let payload: Vec<u8> = b"gercek gguf icerigi".to_vec();
        let wrong_sha = "0".repeat(64);
        let (base_url, server) = spawn_mock_hf_sirali(vec![(wrong_sha, payload)]);

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url,
            repo: "org/repo".into(),
            filename: "bozuk.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let err = download_gguf(&req, None, |_| {}).expect_err("yanlış SHA-256 hata vermeli");
        server.join().expect("server");

        let mesaj = err.to_string();
        assert!(mesaj.contains("SHA-256"), "mesaj: {mesaj}");
        assert!(
            mesaj.contains("bozuk kısmi dosya silindi, yeniden deneyin"),
            "mesaj: {mesaj}"
        );
        assert!(!tmp.path().join("bozuk.gguf").exists());
        assert!(
            !tmp.path().join("bozuk.gguf.part").exists(),
            "bozuk .part dosyası silinmeliydi"
        );
    }

    #[test]
    fn mock_sha256_yanlis_hash_sonra_ikinci_calistirma_sifirdan_basarili() {
        let payload: Vec<u8> = (0..6_000).map(|i| ((i * 31) % 253) as u8).collect();
        let dogru_sha = sha256_bytes(&payload);
        let yanlis_sha = "f".repeat(64);
        // 1. çalıştırma yanlış hash, 2. çalıştırma doğru hash döner.
        let (base_url, server) = spawn_mock_hf_sirali(vec![
            (yanlis_sha, payload.clone()),
            (dogru_sha.clone(), payload.clone()),
        ]);

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url,
            repo: "org/repo".into(),
            filename: "tekrar.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let ilk = download_gguf(&req, None, |_| {});
        assert!(ilk.is_err(), "ilk çalıştırma SHA-256 hatası vermeli");
        assert!(!tmp.path().join("tekrar.gguf.part").exists());

        let ikinci = download_gguf(&req, None, |_| {}).expect("ikinci çalıştırma başarılı olmalı");
        let range_basliklari = server.join().expect("server");

        // İkinci çalıştırma `.part` olmadığı için Range göndermeden sıfırdan indirmeli.
        assert_eq!(range_basliklari.len(), 2);
        assert!(
            range_basliklari[1].is_none(),
            "ikinci istekte Range olmamalı"
        );
        assert!(!ikinci.resumed);
        assert!(ikinci.sha256_verified);
        assert!(ikinci.warning.is_none());
        assert_eq!(ikinci.sha256, dogru_sha);
        assert_eq!(std::fs::read(&ikinci.path).expect("oku"), payload);
    }

    #[test]
    fn mock_sha256_tree_api_yedek_dogrulama() {
        let payload: Vec<u8> = (0..4096).map(|i| (i % 199) as u8).collect();
        let expected_sha = sha256_bytes(&payload);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");

        let payload_srv = payload.clone();
        let sha_srv = expected_sha.clone();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                    let mut req_line = String::new();
                    let _ = reader.read_line(&mut req_line);
                    let path = req_line.split_whitespace().nth(1).unwrap_or("");
                    loop {
                        let mut line = String::new();
                        let n = reader.read_line(&mut line).unwrap_or(0);
                        if n == 0 || line == "\r\n" || line == "\n" {
                            break;
                        }
                    }
                    if path == "/org/repo/resolve/main/tree.gguf" {
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            payload_srv.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(&payload_srv);
                    } else if path == "/api/models/org/repo/tree/main" {
                        let body =
                            format!(r#"[{{"path":"tree.gguf","lfs":{{"oid":"{sha_srv}"}}}}]"#);
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(body.as_bytes());
                    }
                }
            }
        });

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url: format!("http://{addr}"),
            repo: "org/repo".into(),
            filename: "tree.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let res = download_gguf(&req, None, |_| {}).expect("tree API ile doğrulanmalı");
        server.join().expect("server");

        assert!(res.sha256_verified);
        assert!(res.warning.is_none());
        assert_eq!(res.sha256, expected_sha);
    }

    #[test]
    fn mock_206_content_range_ofset_uyusmazligi_bastan_indirir() {
        let payload: Vec<u8> = (0..10_000).map(|i| ((i * 5 + 3) % 256) as u8).collect();
        let expected_sha = sha256_bytes(&payload);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");

        let payload_srv = payload.clone();
        let sha_srv = expected_sha.clone();
        let server = thread::spawn(move || {
            let mut saw_second_without_range = false;
            for req_idx in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                    let mut req_line = String::new();
                    let _ = reader.read_line(&mut req_line);
                    let mut has_range = false;
                    loop {
                        let mut line = String::new();
                        let n = reader.read_line(&mut line).unwrap_or(0);
                        if n == 0 || line == "\r\n" || line == "\n" {
                            break;
                        }
                        if line.to_ascii_lowercase().starts_with("range:") {
                            has_range = true;
                        }
                    }

                    if req_idx == 0 {
                        // İstemci 4000 beklerken kasten 1000 ofsetli 206 dön
                        assert!(has_range);
                        let bad_slice = &payload_srv[1000..];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 1000-{}/{}\r\nConnection: close\r\n\r\n",
                            bad_slice.len(),
                            payload_srv.len() - 1,
                            payload_srv.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(bad_slice);
                    } else {
                        saw_second_without_range = !has_range;
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Linked-Etag: \"{sha_srv}\"\r\nConnection: close\r\n\r\n",
                            payload_srv.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(&payload_srv);
                    }
                }
            }
            saw_second_without_range
        });

        let tmp = tempfile::tempdir().expect("tempdir");
        let part_path = tmp.path().join("mismatch.gguf.part");
        // Bozuk/uyumsuz 4000 baytlık ön parça
        std::fs::write(&part_path, vec![0xAAu8; 4000]).expect("part yaz");

        let req = DownloadRequest {
            base_url: format!("http://{addr}"),
            repo: "org/repo".into(),
            filename: "mismatch.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: None,
        };

        let res = download_gguf(&req, None, |_| {}).expect("baştan indirip başarılı olmalı");
        let saw_clean_retry = server.join().expect("server");

        assert!(
            saw_clean_retry,
            "ikinci istek Range başlığı olmadan gitmeli"
        );
        assert!(!res.resumed);
        assert!(res.sha256_verified);
        assert!(!part_path.exists());
        assert_eq!(std::fs::read(&res.path).expect("oku"), payload);
    }

    #[test]
    fn https_olmayan_uzak_url_token_reddedilir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        for bad_url in [
            "http://example.com",
            "http://huggingface.co",
            "http://localhost.evil.com",
            "http://192.168.1.50:8080",
        ] {
            let req = DownloadRequest {
                base_url: bad_url.to_owned(),
                repo: "org/repo".into(),
                filename: "m.gguf".into(),
                revision: "main".into(),
                dest_dir: tmp.path().to_path_buf(),
                token: Some("hf_gizli_anahtar".into()),
            };
            let err = download_gguf(&req, None, |_| {})
                .expect_err("HTTPS olmayan uzak URL token ile reddedilmeli");
            assert!(
                err.to_string().contains("HTTPS"),
                "beklenen HTTPS hatası ({bad_url}): {err}"
            );
        }

        assert!(validate_token_transport("https://huggingface.co", Some("hf_tok")).is_ok());
        assert!(validate_token_transport("http://localhost:8080", Some("hf_tok")).is_ok());
        assert!(validate_token_transport("http://127.0.0.1:1234", Some("hf_tok")).is_ok());
    }

    #[test]
    fn mock_localhost_http_token_izin_verilir() {
        let payload = b"yerel-test-token".to_vec();
        let expected_sha = sha256_bytes(&payload);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");

        let payload_srv = payload.clone();
        let sha_srv = expected_sha.clone();
        let server = thread::spawn(move || {
            let mut got_auth = false;
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                loop {
                    let mut line = String::new();
                    let n = reader.read_line(&mut line).unwrap_or(0);
                    if n == 0 || line == "\r\n" || line == "\n" {
                        break;
                    }
                    if line.trim() == "authorization: Bearer hf_local_ok"
                        || line.trim() == "Authorization: Bearer hf_local_ok"
                    {
                        got_auth = true;
                    }
                }
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Linked-Etag: \"{sha_srv}\"\r\nConnection: close\r\n\r\n",
                    payload_srv.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&payload_srv);
            }
            got_auth
        });

        let tmp = tempfile::tempdir().expect("tempdir");
        let req = DownloadRequest {
            base_url: format!("http://{addr}"),
            repo: "org/repo".into(),
            filename: "tok.gguf".into(),
            revision: "main".into(),
            dest_dir: tmp.path().to_path_buf(),
            token: Some("hf_local_ok".into()),
        };

        let res = download_gguf(&req, None, |_| {}).expect("localhost http+token kabul edilmeli");
        let got_auth = server.join().expect("server");
        assert!(got_auth);
        assert!(res.sha256_verified);
    }

    /// Takılan sunucu: isteği okur; `govde_baslat` ise başlık + `ilk_parca` yollar, sonra
    /// bağlantıyı açık tutup hiçbir şey göndermez. `birak` kanalı kapanınca (veya 15 sn sonra) biter.
    fn spawn_takilan_sunucu(
        govde_baslat: bool,
        ilk_parca: Vec<u8>,
    ) -> (String, std::sync::mpsc::Sender<()>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (birak_tx, birak_rx) = std::sync::mpsc::channel::<()>();
        let handle = thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            loop {
                let mut line = String::new();
                let n = reader.read_line(&mut line).unwrap_or(0);
                if n == 0 || line == "\r\n" || line == "\n" {
                    break;
                }
            }
            if govde_baslat {
                let header = "HTTP/1.1 200 OK\r\nContent-Length: 1000000\r\n\r\n";
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&ilk_parca);
                let _ = stream.flush();
            }
            // Bağlantıyı açık tutarak takılmayı taklit et.
            let _ = birak_rx.recv_timeout(Duration::from_secs(15));
        });
        (format!("http://{addr}"), birak_tx, handle)
    }

    fn takilan_istek(base_url: String, dest: &Path) -> DownloadRequest {
        DownloadRequest {
            base_url,
            repo: "org/repo".into(),
            filename: "takildi.gguf".into(),
            revision: "main".into(),
            dest_dir: dest.to_path_buf(),
            token: None,
        }
    }

    #[test]
    fn mock_veri_kesilince_bosta_zaman_asimi_ile_hata_doner() {
        let (base_url, birak, server) = spawn_takilan_sunucu(true, vec![7u8; 4096]);
        let tmp = tempfile::tempdir().expect("tempdir");
        let req = takilan_istek(base_url, tmp.path());

        let t0 = Instant::now();
        let res = download_gguf_zaman_asimli(&req, None, Duration::from_millis(400), |_| {});
        let gecen = t0.elapsed();
        drop(birak);
        server.join().expect("server");

        assert!(
            matches!(&res, Err(Error::Download(m)) if m.contains("veri göndermedi")),
            "beklenmeyen sonuç: {res:?}"
        );
        assert!(
            gecen < Duration::from_secs(10),
            "çok geç kesildi: {gecen:?}"
        );
        // Gelen kısım .part dosyasında kalır; sonraki çalıştırma devam edebilir.
        let part = std::fs::read(tmp.path().join("takildi.gguf.part")).expect("part");
        assert_eq!(part.len(), 4096);
        // Kilit serbest bırakılmış olmalı.
        let lock = File::create(tmp.path().join("takildi.gguf.part.lock")).expect("lock");
        lock.try_lock_exclusive().expect("kilit serbest olmalı");
    }

    #[test]
    fn mock_yanit_basligi_gelmezse_bosta_zaman_asimi_ile_hata_doner() {
        let (base_url, birak, server) = spawn_takilan_sunucu(false, Vec::new());
        let tmp = tempfile::tempdir().expect("tempdir");
        let req = takilan_istek(base_url, tmp.path());

        let t0 = Instant::now();
        let res = download_gguf_zaman_asimli(&req, None, Duration::from_millis(400), |_| {});
        let gecen = t0.elapsed();
        drop(birak);
        server.join().expect("server");

        assert!(
            matches!(&res, Err(Error::Download(m)) if m.contains("bağlantı hatası")),
            "beklenmeyen sonuç: {res:?}"
        );
        assert!(
            gecen < Duration::from_secs(10),
            "çok geç kesildi: {gecen:?}"
        );
    }

    /// Zaman aşımı çok uzun olsa bile (30 sn) iptal bayrağı okuma beklemesini hemen bozmalı.
    #[test]
    fn mock_iptal_akis_okuma_beklerken_hemen_etkili_olur() {
        let (base_url, birak, server) = spawn_takilan_sunucu(true, vec![1u8; 2048]);
        let tmp = tempfile::tempdir().expect("tempdir");
        let req = takilan_istek(base_url, tmp.path());
        let iptal = Arc::new(AtomicBool::new(false));

        let bayrak = iptal.clone();
        let iptalci = thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            bayrak.store(true, Ordering::Relaxed);
        });

        let t0 = Instant::now();
        let res = download_gguf_zaman_asimli(&req, Some(iptal), Duration::from_secs(30), |_| {});
        let gecen = t0.elapsed();
        iptalci.join().expect("iptalci");
        drop(birak);
        server.join().expect("server");

        assert!(matches!(res, Err(Error::Cancelled)), "beklenmeyen: {res:?}");
        assert!(
            gecen < Duration::from_secs(5),
            "iptal 30 sn'lik zaman aşımını beklememeli: {gecen:?}"
        );
        let lock = File::create(tmp.path().join("takildi.gguf.part.lock")).expect("lock");
        lock.try_lock_exclusive().expect("kilit serbest olmalı");
    }

    #[test]
    fn mock_iptal_yanit_basligi_beklerken_hemen_etkili_olur() {
        let (base_url, birak, server) = spawn_takilan_sunucu(false, Vec::new());
        let tmp = tempfile::tempdir().expect("tempdir");
        let req = takilan_istek(base_url, tmp.path());
        let iptal = Arc::new(AtomicBool::new(false));

        let bayrak = iptal.clone();
        let iptalci = thread::spawn(move || {
            thread::sleep(Duration::from_millis(500));
            bayrak.store(true, Ordering::Relaxed);
        });

        let t0 = Instant::now();
        let res = download_gguf_zaman_asimli(&req, Some(iptal), Duration::from_secs(30), |_| {});
        let gecen = t0.elapsed();
        iptalci.join().expect("iptalci");
        drop(birak);
        server.join().expect("server");

        assert!(matches!(res, Err(Error::Cancelled)), "beklenmeyen: {res:?}");
        assert!(
            gecen < Duration::from_secs(5),
            "iptal 30 sn'lik zaman aşımını beklememeli: {gecen:?}"
        );
    }
}
