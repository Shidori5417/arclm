//! Etkileşimli Ratatui TUI uygulaması, olay döngüsü ve arka plan işleyicileri.

pub mod theme;
mod views;

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use arclm_core::{
    ArcMonitor, BenchParams, BenchRun, BenchStore, Config, DownloadRequest, GpuSnapshot,
    HealthStatus, LlamaBackend, LlamaServer, ModelEntry, ServerMetrics, ServerParams,
    detect_backend, download_gguf, fetch_health, fetch_metrics, format_bytes, scan_library,
};

/// Sparkline geçmiş uzunluğu (örnek sayısı).
const HISTORY_LEN: usize = 60;

/// Aktif TUI sekmesi.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    /// Yerel GGUF model kütüphanesi.
    Models,
    /// `llama-server` yönetimi ve canlı loglar.
    Server,
    /// `llama-bench` SQLite karşılaştırma tablosu.
    Bench,
    /// Intel Arc GPU telemetri paneli.
    Gpu,
}

impl Tab {
    fn next(self) -> Self {
        match self {
            Self::Models => Self::Server,
            Self::Server => Self::Bench,
            Self::Bench => Self::Gpu,
            Self::Gpu => Self::Models,
        }
    }
}

/// Kıyaslama tablosu sıralama ölçütü.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchSort {
    /// En son eklenen üstte.
    Newest,
    /// En yüksek üretim (tg tok/s) üstte.
    GenSpeed,
    /// En yüksek prompt (pp tok/s) üstte.
    PromptSpeed,
}

impl BenchSort {
    fn next(self) -> Self {
        match self {
            Self::Newest => Self::GenSpeed,
            Self::GenSpeed => Self::PromptSpeed,
            Self::PromptSpeed => Self::Newest,
        }
    }

    /// Türkçe kısa etiket.
    pub fn label(self) -> &'static str {
        match self {
            Self::Newest => "Tarih",
            Self::GenSpeed => "Üretim tok/s",
            Self::PromptSpeed => "Prompt tok/s",
        }
    }
}

/// Hugging Face indirme penceresindeki etkin metin alanı.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadField {
    /// Depo adı (`org/repo`).
    Repo,
    /// Dosya adı (`model.gguf`).
    Filename,
}

/// Hugging Face indirme modal durumu.
#[derive(Debug, Clone)]
pub struct DownloadModal {
    /// Modal açık mı.
    pub open: bool,
    /// Odaktaki alan.
    pub focus: DownloadField,
    /// Kullanıcının girdiği repo adı.
    pub repo: String,
    /// Kullanıcının girdiği dosya adı.
    pub filename: String,
}

impl Default for DownloadModal {
    fn default() -> Self {
        Self {
            open: false,
            focus: DownloadField::Repo,
            repo: String::new(),
            filename: String::new(),
        }
    }
}

/// Arka plan iş parçacıklarından TUI'ye gelen iletiler.
enum WorkerMsg {
    GpuSample(GpuSnapshot),
    ServerPoll {
        health: HealthStatus,
        metrics: Option<ServerMetrics>,
    },
    DownloadProgress(String),
    DownloadFinished(std::result::Result<String, String>),
    BenchFinished(std::result::Result<BenchRun, String>),
}

/// TUI uygulama durumu.
pub struct App {
    /// Kullanıcı yapılandırması.
    pub config: Config,
    /// Tespit edilen llama.cpp arka ucu.
    pub backend: LlamaBackend,
    /// Etkin sekme.
    pub tab: Tab,
    /// Yerel GGUF model listesi.
    pub models: Vec<ModelEntry>,
    /// Seçili model indeksi.
    pub selected_model: usize,
    /// Çalışan `llama-server` süreci (varsa).
    pub server: Option<LlamaServer>,
    /// Son `/health` durumu.
    pub health: HealthStatus,
    /// Son `/metrics` verileri.
    pub metrics: ServerMetrics,
    /// Sunucu parametreleri.
    pub srv_ngl: u32,
    /// Sunucu bağlam boyutu.
    pub srv_ctx: u32,
    /// Sunucu CPU iş parçacığı.
    pub srv_threads: u32,
    /// Sunucu portu.
    pub srv_port: u16,
    /// Düzenlenen parametre indeksi (0=ngl, 1=ctx, 2=threads, 3=port).
    pub active_param: usize,
    /// Canlı log kaydırma konumu.
    pub log_scroll: usize,
    /// Log sonuna otomatik kaydırma.
    pub log_auto_scroll: bool,
    /// SQLite'taki kıyaslama kayıtları.
    pub bench_runs: Vec<BenchRun>,
    /// Seçili kıyaslama satırı.
    pub selected_bench: usize,
    /// Kıyaslama sıralama ölçütü.
    pub bench_sort: BenchSort,
    /// Kıyaslama şu an çalışıyor mu.
    pub bench_running: bool,
    /// Son GPU anlık görüntüsü.
    pub gpu: GpuSnapshot,
    /// Frekans sparkline geçmişi (MHz).
    pub freq_history: Vec<u64>,
    /// Güç sparkline geçmişi (W).
    pub power_history: Vec<u64>,
    /// VRAM sparkline geçmişi (MiB).
    pub vram_history: Vec<u64>,
    /// Yardım modalı açık mı.
    pub show_help: bool,
    /// Hugging Face indirme modalı.
    pub download_modal: DownloadModal,
    /// İndirme durum metni.
    pub download_status: Option<String>,
    /// İndirme iptal bayrağı.
    download_cancel: Option<Arc<AtomicBool>>,
    /// Alt çubuk bildirim mesajı.
    pub status_message: Option<String>,
    /// Çıkış bayrağı.
    pub should_quit: bool,
    /// Arka plan kanalı.
    tx: Sender<WorkerMsg>,
    rx: Receiver<WorkerMsg>,
}

impl App {
    /// Yeni bir TUI uygulaması kurar, model kütüphanesini ve SQLite kıyaslamalarını yükler.
    pub fn new(config: Config) -> Self {
        let (tx, rx) = unbounded();
        let backend = detect_backend(&config.llama_server_path);
        let srv_ctx = config.default_ctx;
        let srv_threads = config.default_threads;
        let srv_port = config.default_port;

        let mut app = Self {
            config,
            backend,
            tab: Tab::Models,
            models: Vec::new(),
            selected_model: 0,
            server: None,
            health: HealthStatus::Stopped,
            metrics: ServerMetrics::default(),
            srv_ngl: 32,
            srv_ctx,
            srv_threads,
            srv_port,
            active_param: 0,
            log_scroll: 0,
            log_auto_scroll: true,
            bench_runs: Vec::new(),
            selected_bench: 0,
            bench_sort: BenchSort::Newest,
            bench_running: false,
            gpu: GpuSnapshot::default(),
            freq_history: Vec::with_capacity(HISTORY_LEN),
            power_history: Vec::with_capacity(HISTORY_LEN),
            vram_history: Vec::with_capacity(HISTORY_LEN),
            show_help: false,
            download_modal: DownloadModal::default(),
            download_status: None,
            download_cancel: None,
            status_message: None,
            should_quit: false,
            tx,
            rx,
        };
        app.reload_library();
        app.reload_bench();
        app
    }

    /// Seçili model girdisini döndürür.
    pub fn selected_model_entry(&self) -> Option<&ModelEntry> {
        self.models.get(self.selected_model)
    }

    /// Çalışan sunucunun canlı loglarını döndürür.
    pub fn server_logs(&self) -> Vec<String> {
        self.server
            .as_ref()
            .map(LlamaServer::log_lines)
            .unwrap_or_default()
    }

    /// Model kütüphanesini yeniden tarar ve seçili modelin önerilen `ngl` değerini günceller.
    pub fn reload_library(&mut self) {
        let scan = scan_library(&self.config);
        self.models = scan.models;
        if self.selected_model >= self.models.len() {
            self.selected_model = self.models.len().saturating_sub(1);
        }
        self.sync_ngl_from_selection();
    }

    fn sync_ngl_from_selection(&mut self) {
        if let Some(m) = self.selected_model_entry()
            && m.vram.total_layers > 0
        {
            self.srv_ngl = m.vram.recommended_ngl;
        }
    }

    /// SQLite kıyaslama kayıtlarını yükler ve geçerli sıralamaya göre dizer.
    pub fn reload_bench(&mut self) {
        match BenchStore::open(&self.config.db_path) {
            Ok(store) => {
                if let Ok(runs) = store.list_all() {
                    self.bench_runs = runs;
                    self.sort_bench();
                }
            }
            Err(e) => {
                self.status_message = Some(format!("SQLite okunamadı: {e}"));
            }
        }
        if self.selected_bench >= self.bench_runs.len() {
            self.selected_bench = self.bench_runs.len().saturating_sub(1);
        }
    }

    fn sort_bench(&mut self) {
        match self.bench_sort {
            BenchSort::Newest => self.bench_runs.sort_by_key(|a| std::cmp::Reverse(a.id)),
            BenchSort::GenSpeed => self
                .bench_runs
                .sort_by(|a, b| b.gen_ts.total_cmp(&a.gen_ts)),
            BenchSort::PromptSpeed => self
                .bench_runs
                .sort_by(|a, b| b.prompt_ts.total_cmp(&a.prompt_ts)),
        }
    }

    fn push_gpu_sample(&mut self, snap: GpuSnapshot) {
        let freq = u64::from(snap.freq_act_mhz.or(snap.freq_cur_mhz).unwrap_or(0));
        let pow = snap.power_w.unwrap_or(0.0).max(0.0) as u64;
        let vram_mib = snap.vram_used_bytes.unwrap_or(0) / (1024 * 1024);

        push_ring(&mut self.freq_history, freq);
        push_ring(&mut self.power_history, pow);
        push_ring(&mut self.vram_history, vram_mib);
        self.gpu = snap;
    }

    fn start_server(&mut self) {
        let Some(entry) = self.selected_model_entry().cloned() else {
            self.status_message = Some("Başlatmak için önce bir model seçin.".to_owned());
            return;
        };
        if let Some(mut old) = self.server.take() {
            let _ = old.stop();
        }
        let params = ServerParams {
            model_path: entry.metadata.path,
            host: self.config.default_host.clone(),
            port: self.srv_port,
            ngl: self.srv_ngl,
            ctx_size: self.srv_ctx,
            threads: self.srv_threads,
        };
        let host_warning = params.non_loopback_warning();
        match LlamaServer::start(&self.config.llama_server_path, params) {
            Ok(srv) => {
                self.server = Some(srv);
                self.health = HealthStatus::Loading;
                self.metrics = ServerMetrics::default();
                self.log_auto_scroll = true;
                self.tab = Tab::Server;
                self.status_message = Some(match host_warning {
                    Some(warn) => warn,
                    None => format!(
                        "llama-server başlatıldı: {} (port {})",
                        entry.filename, self.srv_port
                    ),
                });
            }
            Err(e) => {
                self.health = HealthStatus::Error(e.to_string());
                self.status_message = Some(format!("Başlatma hatası: {e}"));
            }
        }
    }

    fn stop_server(&mut self) {
        if let Some(mut srv) = self.server.take() {
            let _ = srv.stop();
            self.health = HealthStatus::Stopped;
            self.metrics = ServerMetrics::default();
            self.status_message = Some("llama-server durduruldu.".to_owned());
        }
    }

    fn start_benchmark(&mut self) {
        if self.bench_running {
            self.status_message = Some("Zaten çalışan bir kıyaslama var.".to_owned());
            return;
        }
        let Some(entry) = self.selected_model_entry().cloned() else {
            self.status_message = Some("Kıyaslama için önce bir model seçin.".to_owned());
            return;
        };
        let params =
            BenchParams::with_defaults(entry.metadata.path, self.srv_ngl, self.srv_threads);
        let bench_bin = self.config.llama_bench_path.clone();
        let db_path = self.config.db_path.clone();
        let tx = self.tx.clone();
        self.bench_running = true;
        self.tab = Tab::Bench;
        self.status_message = Some(format!("llama-bench başlatıldı: {}", entry.filename));

        thread::spawn(move || {
            let res =
                arclm_core::bench::run_llama_bench(&bench_bin, &params).and_then(|mut run| {
                    let store = BenchStore::open(&db_path)?;
                    run.id = store.insert(&run)?;
                    Ok(run)
                });
            let _ = tx.send(WorkerMsg::BenchFinished(res.map_err(|e| e.to_string())));
        });
    }

    fn start_download(&mut self) {
        let repo = self.download_modal.repo.trim().to_owned();
        let filename = self.download_modal.filename.trim().to_owned();
        if repo.is_empty() || filename.is_empty() {
            self.status_message = Some("Depo ve dosya adı boş bırakılamaz.".to_owned());
            return;
        }
        self.download_modal.open = false;

        let cancel = Arc::new(AtomicBool::new(false));
        self.download_cancel = Some(Arc::clone(&cancel));
        let dest_dir = self.config.primary_model_dir();
        let mut req = DownloadRequest::huggingface(&repo, &filename, dest_dir);
        req.revision = self.config.hf_revision.clone();

        let tx = self.tx.clone();
        self.download_status = Some(format!("Bağlanılıyor: {repo}/{filename}"));
        self.status_message = Some(format!("İndirme başladı: {filename}"));

        thread::spawn(move || {
            let tx_prog = tx.clone();
            let result = download_gguf(&req, Some(cancel), |p| {
                let pct = p
                    .percent()
                    .map(|v| format!("{v:.1}%"))
                    .unwrap_or_else(|| "?".to_owned());
                let total = p
                    .total_bytes
                    .map(format_bytes)
                    .unwrap_or_else(|| "?".to_owned());
                let speed = format_bytes(p.bytes_per_sec as u64);
                let msg = format!(
                    "{filename}: {pct} ({}/{total}, {speed}/s){}",
                    format_bytes(p.downloaded_bytes),
                    if p.resumed { " [devam]" } else { "" }
                );
                let _ = tx_prog.send(WorkerMsg::DownloadProgress(msg));
            });
            let msg = match result {
                Ok(r) => {
                    if let Some(warn) = r.warning {
                        Ok(format!(
                            "İndirildi: {} ({}) — {warn}",
                            r.path.display(),
                            format_bytes(r.total_bytes)
                        ))
                    } else {
                        Ok(format!(
                            "İndirildi (SHA-256 doğrulandı): {} ({})",
                            r.path.display(),
                            format_bytes(r.total_bytes)
                        ))
                    }
                }
                Err(e) => Err(e.to_string()),
            };
            let _ = tx.send(WorkerMsg::DownloadFinished(msg));
        });
    }

    fn adjust_param(&mut self, delta: i32) {
        match self.active_param {
            0 => {
                // ngl (tam offload = block_count + 1, çıkış katmanı dahil)
                let max_layers = self
                    .selected_model_entry()
                    .and_then(|m| m.metadata.block_count)
                    .map(|n| n.saturating_add(1))
                    .unwrap_or(99);
                self.srv_ngl = (self.srv_ngl as i32 + delta).clamp(0, max_layers as i32) as u32;
            }
            1 => {
                // ctx (1024 adım)
                self.srv_ctx = (self.srv_ctx as i32 + delta * 1024).clamp(512, 131_072) as u32;
            }
            2 => {
                // threads
                self.srv_threads = (self.srv_threads as i32 + delta).clamp(1, 128) as u32;
            }
            3 => {
                // port
                self.srv_port = (self.srv_port as i32 + delta).clamp(1024, 65535) as u16;
            }
            _ => {}
        }
    }

    /// Klavye olayını işler.
    pub fn handle_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.should_quit = true;
            return;
        }

        // İndirme modalı açıksa tuşları ona yönlendir
        if self.download_modal.open {
            self.handle_download_modal_key(key);
            return;
        }

        // Yardım modalı açıksa Esc/F1/?/q ile kapat
        if self.show_help {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::F(1) | KeyCode::Char('?') | KeyCode::Char('q')
            ) {
                self.show_help = false;
            }
            return;
        }

        match key.code {
            KeyCode::Char('q') => self.should_quit = true,
            KeyCode::Esc => {
                if let Some(cancel) = &self.download_cancel {
                    cancel.store(true, Ordering::Relaxed);
                    self.status_message = Some("İndirme iptal ediliyor...".to_owned());
                } else {
                    self.status_message = None;
                }
            }
            KeyCode::F(1) | KeyCode::Char('?') => self.show_help = true,
            KeyCode::Char('1') => self.tab = Tab::Models,
            KeyCode::Char('2') => self.tab = Tab::Server,
            KeyCode::Char('3') => self.tab = Tab::Bench,
            KeyCode::Char('4') => self.tab = Tab::Gpu,
            KeyCode::Tab => self.tab = self.tab.next(),
            KeyCode::Char('d') => {
                self.download_modal.open = true;
                self.download_modal.focus = DownloadField::Repo;
            }
            KeyCode::Char('r') => {
                self.reload_library();
                self.reload_bench();
                self.status_message =
                    Some("Kütüphane ve kıyaslama kayıtları yenilendi.".to_owned());
            }
            KeyCode::Char('b') => self.start_benchmark(),
            KeyCode::Char('s') => self.start_server(),
            KeyCode::Enter => {
                if self.tab == Tab::Models {
                    self.start_server();
                }
            }
            KeyCode::Char('x') => match self.tab {
                Tab::Bench => {
                    if let Some(run) = self.bench_runs.get(self.selected_bench) {
                        let id = run.id;
                        if let Ok(store) = BenchStore::open(&self.config.db_path) {
                            let _ = store.delete(id);
                            self.reload_bench();
                            self.status_message = Some(format!("Kıyaslama #{id} silindi."));
                        }
                    }
                }
                _ => self.stop_server(),
            },
            KeyCode::Char('p') if self.tab == Tab::Server => {
                self.active_param = (self.active_param + 1) % 4;
            }
            KeyCode::Char('+') | KeyCode::Char('=') if self.tab == Tab::Server => {
                self.adjust_param(1);
            }
            KeyCode::Char('-') if self.tab == Tab::Server => {
                self.adjust_param(-1);
            }
            KeyCode::Char('o') if self.tab == Tab::Bench => {
                self.bench_sort = self.bench_sort.next();
                self.sort_bench();
            }
            KeyCode::Down | KeyCode::Char('j') => match self.tab {
                Tab::Models if !self.models.is_empty() => {
                    self.selected_model = (self.selected_model + 1).min(self.models.len() - 1);
                    self.sync_ngl_from_selection();
                }
                Tab::Bench if !self.bench_runs.is_empty() => {
                    self.selected_bench = (self.selected_bench + 1).min(self.bench_runs.len() - 1);
                }
                Tab::Server => {
                    self.log_auto_scroll = false;
                    self.log_scroll = self.log_scroll.saturating_add(1);
                }
                _ => {}
            },
            KeyCode::Up | KeyCode::Char('k') => match self.tab {
                Tab::Models => {
                    self.selected_model = self.selected_model.saturating_sub(1);
                    self.sync_ngl_from_selection();
                }
                Tab::Bench => {
                    self.selected_bench = self.selected_bench.saturating_sub(1);
                }
                Tab::Server => {
                    self.log_auto_scroll = false;
                    self.log_scroll = self.log_scroll.saturating_sub(1);
                }
                _ => {}
            },
            KeyCode::End if self.tab == Tab::Server => {
                self.log_auto_scroll = true;
            }
            _ => {}
        }
    }

    fn handle_download_modal_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => self.download_modal.open = false,
            KeyCode::Tab | KeyCode::Down | KeyCode::Up => {
                self.download_modal.focus = match self.download_modal.focus {
                    DownloadField::Repo => DownloadField::Filename,
                    DownloadField::Filename => DownloadField::Repo,
                };
            }
            KeyCode::Enter => self.start_download(),
            KeyCode::Backspace => {
                let target = match self.download_modal.focus {
                    DownloadField::Repo => &mut self.download_modal.repo,
                    DownloadField::Filename => &mut self.download_modal.filename,
                };
                target.pop();
            }
            KeyCode::Char(c) => {
                let target = match self.download_modal.focus {
                    DownloadField::Repo => &mut self.download_modal.repo,
                    DownloadField::Filename => &mut self.download_modal.filename,
                };
                target.push(c);
            }
            _ => {}
        }
    }

    fn drain_worker_messages(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                WorkerMsg::GpuSample(snap) => self.push_gpu_sample(snap),
                WorkerMsg::ServerPoll { health, metrics } => {
                    if self.server.is_some() {
                        self.health = health;
                        if let Some(m) = metrics {
                            self.metrics = m;
                        }
                    }
                }
                WorkerMsg::DownloadProgress(text) => {
                    self.download_status = Some(text);
                }
                WorkerMsg::DownloadFinished(res) => {
                    self.download_cancel = None;
                    match res {
                        Ok(ok) => {
                            self.download_status = Some(ok.clone());
                            self.status_message = Some(ok);
                            self.reload_library();
                        }
                        Err(err) => {
                            self.download_status = Some(format!("Hata: {err}"));
                            self.status_message = Some(format!("İndirme hatası: {err}"));
                        }
                    }
                }
                WorkerMsg::BenchFinished(res) => {
                    self.bench_running = false;
                    match res {
                        Ok(run) => {
                            self.status_message = Some(format!(
                                "Kıyaslama tamamlandı: pp={:.1} tok/s, tg={:.1} tok/s",
                                run.prompt_ts, run.gen_ts
                            ));
                            self.reload_bench();
                        }
                        Err(err) => {
                            self.status_message = Some(format!("Kıyaslama hatası: {err}"));
                        }
                    }
                }
            }
        }
    }

    /// Tek bir çerçeveyi çizer (testlerde `TestBackend` ile doğrudan çağrılabilir).
    pub fn render(&self, f: &mut ratatui::Frame<'_>) {
        views::render(f, self);
    }
}

fn push_ring(vec: &mut Vec<u64>, val: u64) {
    if vec.len() >= HISTORY_LEN {
        vec.remove(0);
    }
    vec.push(val);
}

/// Etkileşimli Ratatui TUI döngüsünü başlatır; çıkışta ve panikte terminali güvenle geri yükler.
pub fn run(config: Config) -> Result<()> {
    theme::init(theme::detect_mode());

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        prev_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = App::new(config.clone());
    let stop_bg = Arc::new(AtomicBool::new(false));

    // GPU örnekleyici arka plan iş parçacığı (1 sn aralıkla)
    {
        let tx = app.tx.clone();
        let stop = Arc::clone(&stop_bg);
        let fallback_vram = config.vram_total_mib;
        thread::spawn(move || {
            let mut monitor = ArcMonitor::new(fallback_vram);
            while !stop.load(Ordering::Relaxed) {
                let snap = monitor.sample();
                if tx.send(WorkerMsg::GpuSample(snap)).is_err() {
                    break;
                }
                for _ in 0..10 {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        });
    }

    let mut last_server_poll = Instant::now() - Duration::from_secs(5);
    let run_res: Result<()> = (|| {
        while !app.should_quit {
            app.drain_worker_messages();

            // Çalışan sunucu beklenmedik şekilde çıktıysa algıla
            if let Some(srv) = app.server.as_mut()
                && let Some(code) = srv.try_exit_status()
            {
                app.health = HealthStatus::Error(format!("Çıkış kodu {code}"));
                app.status_message = Some(format!("llama-server kapandı (kod {code})."));
            }

            // Sunucu aktifse 1.5 sn'de bir arka planda /health ve /metrics sorgula
            if let Some(srv) = &app.server
                && last_server_poll.elapsed() >= Duration::from_millis(1500)
            {
                last_server_poll = Instant::now();
                let url = srv.params().base_url();
                let tx = app.tx.clone();
                thread::spawn(move || {
                    let health = fetch_health(&url);
                    let metrics = if health == HealthStatus::Ready {
                        fetch_metrics(&url).ok()
                    } else {
                        None
                    };
                    let _ = tx.send(WorkerMsg::ServerPoll { health, metrics });
                });
            }

            terminal.draw(|f| app.render(f))?;

            if event::poll(Duration::from_millis(100))?
                && let Event::Key(key) = event::read()?
            {
                app.handle_key(key);
            }
        }
        Ok(())
    })();

    stop_bg.store(true, Ordering::Relaxed);
    app.stop_server();

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    run_res
}

#[cfg(test)]
mod tests {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;

    #[test]
    fn tum_tui_sekmeleri_ve_modallar_paniksiz_cizilir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = Config {
            model_dirs: vec![tmp.path().to_path_buf()],
            db_path: tmp.path().join("bench.db"),
            ..Config::default()
        };
        let mut app = App::new(cfg);
        let backend = TestBackend::new(110, 32);
        let mut terminal = Terminal::new(backend).expect("term");

        for tab in [Tab::Models, Tab::Server, Tab::Bench, Tab::Gpu] {
            app.tab = tab;
            terminal.draw(|f| app.render(f)).expect("draw tab");
        }

        // Yardım modalı
        app.show_help = true;
        terminal.draw(|f| app.render(f)).expect("draw help");
        app.show_help = false;

        // HF indirme modalı
        app.download_modal.open = true;
        terminal.draw(|f| app.render(f)).expect("draw dl modal");
    }

    #[test]
    fn klavye_gecisleri_ve_parametre_duzenleme() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = Config {
            model_dirs: vec![tmp.path().to_path_buf()],
            db_path: tmp.path().join("bench.db"),
            ..Config::default()
        };
        let mut app = App::new(cfg);
        assert_eq!(app.tab, Tab::Models);

        app.handle_key(KeyEvent::from(KeyCode::Tab));
        assert_eq!(app.tab, Tab::Server);

        let before_ngl = app.srv_ngl;
        app.handle_key(KeyEvent::from(KeyCode::Char('+')));
        assert_eq!(app.srv_ngl, before_ngl + 1);

        app.handle_key(KeyEvent::from(KeyCode::Char('4')));
        assert_eq!(app.tab, Tab::Gpu);

        app.handle_key(KeyEvent::from(KeyCode::Char('q')));
        assert!(app.should_quit);
    }

    #[test]
    fn loopback_disi_host_tui_sunucu_sekmesinde_uyari_gosterir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = Config {
            model_dirs: vec![tmp.path().to_path_buf()],
            db_path: tmp.path().join("bench.db"),
            default_host: "0.0.0.0".to_owned(),
            ..Config::default()
        };
        let mut app = App::new(cfg);
        app.tab = Tab::Server;
        let backend = TestBackend::new(110, 32);
        let mut terminal = Terminal::new(backend).expect("term");
        terminal.draw(|f| app.render(f)).expect("draw server tab");

        let rendered: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(
            rendered.contains("kimlik doğrulamasız"),
            "0.0.0.0 için TUI güvenlik uyarısı görünmeli"
        );
    }
}
