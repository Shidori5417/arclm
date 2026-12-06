//! `llama-server` süreç yönetimi, arka uç (Vulkan/SYCL) tespiti, canlı log tamponu
//! ve `/health` + `/metrics` (Prometheus) istemcisi.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Canlı log tamponunda tutulacak en fazla satır sayısı.
pub const MAX_LOG_LINES: usize = 500;

/// Tespit edilen `llama.cpp` donanım arka ucu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlamaBackend {
    /// Vulkan (Intel Arc için birincil/doğrulanmış).
    Vulkan,
    /// Intel SYCL / oneAPI.
    Sycl,
    /// Hem Vulkan hem SYCL mevcut.
    VulkanAndSycl,
    /// Yalnızca CPU (veya tanımlanamayan arka uç).
    CpuOnly,
}

impl LlamaBackend {
    /// Okunabilir Türkçe/teknik etiket.
    pub fn label(self) -> &'static str {
        match self {
            Self::Vulkan => "Vulkan",
            Self::Sycl => "SYCL",
            Self::VulkanAndSycl => "Vulkan + SYCL",
            Self::CpuOnly => "CPU",
        }
    }
}

/// `llama-server` ikilisinin bulunduğu dizine ve üst `CMakeCache.txt` dosyasına
/// bakarak derlendiği donanım arka ucunu tespit eder (yeniden derleme yapmaz).
pub fn detect_backend(server_bin: &Path) -> LlamaBackend {
    let mut has_vulkan = false;
    let mut has_sycl = false;

    if let Some(bin_dir) = server_bin.parent() {
        if let Ok(rd) = std::fs::read_dir(bin_dir) {
            for entry in rd.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if s.starts_with("libggml-vulkan") {
                    has_vulkan = true;
                } else if s.starts_with("libggml-sycl") {
                    has_sycl = true;
                }
            }
        }
        // Bir üst build dizininde CMakeCache.txt varsa onu da kontrol et
        if !has_vulkan
            && !has_sycl
            && let Some(build_dir) = bin_dir.parent()
            && let Ok(text) = std::fs::read_to_string(build_dir.join("CMakeCache.txt"))
        {
            for line in text.lines() {
                if line.starts_with("GGML_VULKAN:BOOL=ON") {
                    has_vulkan = true;
                } else if line.starts_with("GGML_SYCL:BOOL=ON") {
                    has_sycl = true;
                }
            }
        }
    }

    match (has_vulkan, has_sycl) {
        (true, true) => LlamaBackend::VulkanAndSycl,
        (true, false) => LlamaBackend::Vulkan,
        (false, true) => LlamaBackend::Sycl,
        (false, false) => LlamaBackend::CpuOnly,
    }
}

/// `llama-server` başlatma parametreleri.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServerParams {
    /// Yüklenecek GGUF model dosyası.
    pub model_path: PathBuf,
    /// Dinlenecek adres (örn. `127.0.0.1`).
    pub host: String,
    /// Dinlenecek TCP portu (örn. `8080`).
    pub port: u16,
    /// GPU'ya aktarılacak katman sayısı (`--n-gpu-layers`).
    pub ngl: u32,
    /// Bağlam boyutu (`--ctx-size`).
    pub ctx_size: u32,
    /// CPU iş parçacığı sayısı (`--threads`; 0 ise `-t` geçilmez).
    pub threads: u32,
}

impl ServerParams {
    /// `llama-server` komut satırı argüman listesini üretir.
    pub fn build_args(&self) -> Vec<String> {
        let mut args = vec![
            "-m".to_owned(),
            self.model_path.to_string_lossy().into_owned(),
            "--host".to_owned(),
            self.host.clone(),
            "--port".to_owned(),
            self.port.to_string(),
            "--n-gpu-layers".to_owned(),
            self.ngl.to_string(),
            "--ctx-size".to_owned(),
            self.ctx_size.to_string(),
            "--metrics".to_owned(),
        ];
        if self.threads > 0 {
            args.push("--threads".to_owned());
            args.push(self.threads.to_string());
        }
        args
    }

    /// Sunucu taban HTTP URL'si (`http://host:port`).
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    /// Dinleme adresinin yerel loopback (`127.0.0.1` / `localhost` / `::1`) olup olmadığını döndürür.
    pub fn is_loopback_host(&self) -> bool {
        is_loopback_host(&self.host)
    }

    /// `--host` yerel loopback (`127.0.0.1`) dışında bir değerse güvenlik uyarısı döndürür.
    pub fn non_loopback_warning(&self) -> Option<String> {
        non_loopback_host_warning(&self.host)
    }
}

/// Verilen dinleme adresinin yerel loopback (`127.0.0.1`, `localhost`, `::1`) olup olmadığını kontrol eder.
pub fn is_loopback_host(host: &str) -> bool {
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1" | "[::1]"
    )
}

/// Dinleme adresi `127.0.0.1` (yerel loopback) dışında ise `llama-server` kimlik doğrulamasızlığı
/// hakkında uyarı metni döndürür.
pub fn non_loopback_host_warning(host: &str) -> Option<String> {
    if is_loopback_host(host) {
        None
    } else {
        Some(format!(
            "UYARI: llama-server '{host}' adresinde dinliyor; llama-server kimlik doğrulamasızdır \
             ve ağdaki diğer cihazlar doğrudan erişebilir!"
        ))
    }
}

/// `/health` uç noktasından alınan sağlık durumu.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HealthStatus {
    /// Sunucu durdurulmuş.
    Stopped,
    /// Model yükleniyor (HTTP 503).
    Loading,
    /// Sunucu hazır (HTTP 200, `{"status":"ok"}`).
    Ready,
    /// Sunucuya ulaşılamıyor veya hata döndü.
    Error(String),
}

impl HealthStatus {
    /// Kısa Türkçe durum etiketi.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Stopped => "Durduruldu",
            Self::Loading => "Model yükleniyor...",
            Self::Ready => "Hazır",
            Self::Error(_) => "Hata / Ulaşılamıyor",
        }
    }
}

/// `/metrics` (Prometheus) uç noktasından ayrıştırılan token/s ve slot metrikleri.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerMetrics {
    /// Ortalama prompt işleme hızı (token/s; `llamacpp:prompt_tokens_seconds`).
    pub prompt_tokens_per_sec: f64,
    /// Ortalama üretim hızı (token/s; `llamacpp:predicted_tokens_seconds`).
    pub predicted_tokens_per_sec: f64,
    /// İşlenen toplam prompt token sayısı (`llamacpp:prompt_tokens_total`).
    pub prompt_tokens_total: u64,
    /// Üretilen toplam token sayısı (`llamacpp:tokens_predicted_total`).
    pub predicted_tokens_total: u64,
    /// Şu an işlenen istek sayısı (`llamacpp:requests_processing`).
    pub requests_processing: u64,
    /// Kuyrukta bekleyen istek sayısı (`llamacpp:requests_deferred`).
    pub requests_deferred: u64,
}

/// Çalışan bir `llama-server` alt sürecini ve canlı log tamponunu yönetir.
pub struct LlamaServer {
    child: Child,
    params: ServerParams,
    logs: Arc<Mutex<VecDeque<String>>>,
}

impl LlamaServer {
    /// Verilen ikili yolu ve parametrelerle `llama-server` sürecini başlatır.
    pub fn start(server_bin: &Path, params: ServerParams) -> Result<Self> {
        if !server_bin.is_file() {
            return Err(Error::Process(format!(
                "llama-server ikilisi bulunamadı: {} (config.toml içinden llama_server_path ayarlayın)",
                server_bin.display()
            )));
        }
        if !params.model_path.is_file() {
            return Err(Error::ModelNotFound(
                params.model_path.display().to_string(),
            ));
        }

        let args = params.build_args();
        let mut cmd = Command::new(server_bin);
        cmd.args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Paylaşılan .so kütüphanelerinin bulunabilmesi için ikili dizinini LD_LIBRARY_PATH'e ekle
        if let Some(bin_dir) = server_bin.parent() {
            let current_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            let new_ld = if current_ld.is_empty() {
                bin_dir.to_string_lossy().into_owned()
            } else {
                format!("{}:{current_ld}", bin_dir.display())
            };
            cmd.env("LD_LIBRARY_PATH", new_ld);
        }

        let mut child = cmd.spawn().map_err(|e| {
            Error::Process(format!(
                "llama-server başlatılamadı ({}): {e}",
                server_bin.display()
            ))
        })?;

        let logs = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_LOG_LINES)));
        push_log(
            &logs,
            format!(
                "[arclm] Başlatıldı: {} {}",
                server_bin.display(),
                args.join(" ")
            ),
        );
        if let Some(warn) = params.non_loopback_warning() {
            push_log(&logs, format!("[arclm] {warn}"));
        }

        if let Some(stdout) = child.stdout.take() {
            let logs_clone = Arc::clone(&logs);
            thread::spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines().map_while(std::result::Result::ok) {
                    push_log(&logs_clone, line);
                }
            });
        }

        if let Some(stderr) = child.stderr.take() {
            let logs_clone = Arc::clone(&logs);
            thread::spawn(move || {
                let reader = BufReader::new(stderr);
                for line in reader.lines().map_while(std::result::Result::ok) {
                    push_log(&logs_clone, line);
                }
            });
        }

        Ok(Self {
            child,
            params,
            logs,
        })
    }

    /// Süreç hala çalışıyor mu kontrol eder; çıktıysa çıkış kodunu döndürür.
    pub fn try_exit_status(&mut self) -> Option<i32> {
        match self.child.try_wait() {
            Ok(Some(status)) => Some(status.code().unwrap_or(-1)),
            _ => None,
        }
    }

    /// Alt sürecin PID değerini döndürür.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Başlatma parametrelerini döndürür.
    pub fn params(&self) -> &ServerParams {
        &self.params
    }

    /// Canlı log tamponunun kopyasını döndürür.
    pub fn log_lines(&self) -> Vec<String> {
        self.logs
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Süreci sonlandırır ve bekler.
    pub fn stop(&mut self) -> Result<()> {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
            push_log(&self.logs, "[arclm] llama-server durduruldu.".to_owned());
        }
        Ok(())
    }
}

impl Drop for LlamaServer {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn push_log(logs: &Arc<Mutex<VecDeque<String>>>, line: String) {
    if let Ok(mut q) = logs.lock() {
        if q.len() >= MAX_LOG_LINES {
            q.pop_front();
        }
        q.push_back(line);
    }
}

/// Sunucunun `/health` uç noktasını sorgular.
pub fn fetch_health(base_url: &str) -> HealthStatus {
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    let Ok(client) = Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
    else {
        return HealthStatus::Error("HTTP istemcisi hatası".to_owned());
    };
    match client.get(&url).send() {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let body = resp.text().unwrap_or_default();
            parse_health_response(code, &body)
        }
        Err(e) => HealthStatus::Error(e.to_string()),
    }
}

/// `/health` HTTP durum kodu ve gövdesini yorumlar.
pub fn parse_health_response(status_code: u16, body: &str) -> HealthStatus {
    if status_code == 200 && (body.contains("ok") || body.trim().is_empty()) {
        return HealthStatus::Ready;
    }
    if status_code == 503 {
        return HealthStatus::Loading;
    }
    HealthStatus::Error(format!("HTTP {status_code}: {}", body.trim()))
}

/// Sunucunun `/metrics` (Prometheus) uç noktasını sorgulayıp ayrıştırır.
pub fn fetch_metrics(base_url: &str) -> Result<ServerMetrics> {
    let url = format!("{}/metrics", base_url.trim_end_matches('/'));
    let client = Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
        .map_err(|e| Error::Http(e.to_string()))?;
    let resp = client
        .get(&url)
        .send()
        .map_err(|e| Error::Http(e.to_string()))?;
    if !resp.status().is_success() {
        return Err(Error::Http(format!(
            "/metrics HTTP {} döndü (--metrics açık mı?)",
            resp.status().as_u16()
        )));
    }
    let body = resp.text().map_err(|e| Error::Http(e.to_string()))?;
    Ok(parse_prometheus_metrics(&body))
}

/// Prometheus metin çıktısından `llamacpp:*` metriklerini ayrıştırır.
pub fn parse_prometheus_metrics(text: &str) -> ServerMetrics {
    let mut m = ServerMetrics::default();
    let mut prompt_sec_total: f64 = 0.0;
    let mut pred_sec_total: f64 = 0.0;

    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(metric_raw) = parts.next() else {
            continue;
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }

        // Etiket bloğunu (`{...}`) at
        let name = metric_raw.split('{').next().unwrap_or(metric_raw);
        match name {
            "llamacpp:prompt_tokens_seconds" => m.prompt_tokens_per_sec = val,
            "llamacpp:predicted_tokens_seconds" => m.predicted_tokens_per_sec = val,
            "llamacpp:prompt_tokens_total" => m.prompt_tokens_total = val.max(0.0) as u64,
            "llamacpp:tokens_predicted_total" => m.predicted_tokens_total = val.max(0.0) as u64,
            "llamacpp:prompt_seconds_total" => prompt_sec_total = val,
            "llamacpp:tokens_predicted_seconds_total" => pred_sec_total = val,
            "llamacpp:requests_processing" => m.requests_processing = val.max(0.0) as u64,
            "llamacpp:requests_deferred" => m.requests_deferred = val.max(0.0) as u64,
            _ => {}
        }
    }

    // Gauge 0 ise toplam sayaçlardan ortalama hızı hesapla
    if m.prompt_tokens_per_sec == 0.0 && prompt_sec_total > 0.0 && m.prompt_tokens_total > 0 {
        m.prompt_tokens_per_sec = m.prompt_tokens_total as f64 / prompt_sec_total;
    }
    if m.predicted_tokens_per_sec == 0.0 && pred_sec_total > 0.0 && m.predicted_tokens_total > 0 {
        m.predicted_tokens_per_sec = m.predicted_tokens_total as f64 / pred_sec_total;
    }

    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_metrik_ayristirma() {
        let sample = r#"
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 1024
llamacpp:prompt_tokens_seconds 312.45
llamacpp:tokens_predicted_total 256
llamacpp:predicted_tokens_seconds 48.75
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
"#;
        let m = parse_prometheus_metrics(sample);
        assert_eq!(m.prompt_tokens_total, 1024);
        assert!((m.prompt_tokens_per_sec - 312.45).abs() < 0.001);
        assert_eq!(m.predicted_tokens_total, 256);
        assert!((m.predicted_tokens_per_sec - 48.75).abs() < 0.001);
        assert_eq!(m.requests_processing, 1);
        assert_eq!(m.requests_deferred, 0);
    }

    #[test]
    fn prometheus_gauge_yoksa_sayaclardan_hesaplar() {
        let sample = "\
llamacpp:tokens_predicted_total 200
llamacpp:tokens_predicted_seconds_total 4.0
";
        let m = parse_prometheus_metrics(sample);
        assert!((m.predicted_tokens_per_sec - 50.0).abs() < 0.001);
    }

    #[test]
    fn health_yaniti_yorumlama() {
        assert_eq!(
            parse_health_response(200, r#"{"status":"ok"}"#),
            HealthStatus::Ready
        );
        assert_eq!(
            parse_health_response(503, r#"{"error":{"message":"Loading model"}}"#),
            HealthStatus::Loading
        );
        assert!(matches!(
            parse_health_response(500, "boom"),
            HealthStatus::Error(_)
        ));
    }

    #[test]
    fn server_arguman_olusturma() {
        let p = ServerParams {
            model_path: PathBuf::from("/models/test.gguf"),
            host: "127.0.0.1".into(),
            port: 8080,
            ngl: 32,
            ctx_size: 4096,
            threads: 8,
        };
        let args = p.build_args();
        assert!(args.contains(&"--metrics".to_owned()));
        assert!(args.contains(&"32".to_owned()));
        assert!(args.contains(&"4096".to_owned()));
        assert!(args.contains(&"8080".to_owned()));
        assert!(args.contains(&"8".to_owned()));
        assert!(p.is_loopback_host());
        assert!(p.non_loopback_warning().is_none());
    }

    #[test]
    fn loopback_disi_host_uyarisi_uretilir() {
        for safe in ["127.0.0.1", "localhost", "::1", "[::1]"] {
            assert!(is_loopback_host(safe), "{safe} loopback olmalı");
            assert!(non_loopback_host_warning(safe).is_none());
        }
        for exposed in ["0.0.0.0", "::", "192.168.1.42", "0.0.0.0 "] {
            assert!(!is_loopback_host(exposed), "{exposed} loopback olmamalı");
            let warn = non_loopback_host_warning(exposed).expect("uyarı dönmeli");
            assert!(warn.contains("kimlik doğrulamasız"));
        }
    }

    #[test]
    fn arka_uc_tespiti_lib_dosyalarindan() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let bin = tmp.path().join("llama-server");
        std::fs::write(&bin, b"").expect("yaz");
        assert_eq!(detect_backend(&bin), LlamaBackend::CpuOnly);

        std::fs::write(tmp.path().join("libggml-vulkan.so"), b"").expect("yaz");
        assert_eq!(detect_backend(&bin), LlamaBackend::Vulkan);

        std::fs::write(tmp.path().join("libggml-sycl.so"), b"").expect("yaz");
        assert_eq!(detect_backend(&bin), LlamaBackend::VulkanAndSycl);
    }

    #[test]
    fn mock_http_health_ve_metrics_sorgusu() {
        use std::io::Write;
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("addr");
        let base_url = format!("http://{addr}");

        let server = thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut reader = BufReader::new(stream.try_clone().expect("clone"));
                    let mut req_line = String::new();
                    let _ = reader.read_line(&mut req_line);
                    let path = req_line.split_whitespace().nth(1).unwrap_or("");
                    let (status, body) = if path == "/health" {
                        ("200 OK", r#"{"status":"ok"}"#)
                    } else {
                        (
                            "200 OK",
                            "llamacpp:prompt_tokens_seconds 250.5\nllamacpp:predicted_tokens_seconds 42.2\nllamacpp:tokens_predicted_total 128\n",
                        )
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });

        assert_eq!(fetch_health(&base_url), HealthStatus::Ready);
        let m = fetch_metrics(&base_url).expect("metrics");
        assert!((m.prompt_tokens_per_sec - 250.5).abs() < 0.01);
        assert!((m.predicted_tokens_per_sec - 42.2).abs() < 0.01);
        assert_eq!(m.predicted_tokens_total, 128);
        server.join().expect("server");
    }
}
