//! TUI görünüm çizicileri: Üst çubuk, 4 ana sekme, alt çubuk ve modallar.

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, Cell, Clear, Gauge, Paragraph, Row, Sparkline, Table, Wrap,
};

use arclm_core::{FitStatus, HealthStatus, format_bytes, non_loopback_host_warning};

use super::theme::{self, Tok};
use super::{App, DownloadField, Tab};

/// Ana arayüzü çizer.
pub fn render(f: &mut Frame<'_>, app: &App) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Üst sekme & GPU özet çubuğu
            Constraint::Min(10),   // Aktif sekme içeriği
            Constraint::Length(1), // Durum & kısayol alt çubuğu
        ])
        .split(f.area());

    render_header(f, chunks[0], app);

    match app.tab {
        Tab::Models => render_models_tab(f, chunks[1], app),
        Tab::Server => render_server_tab(f, chunks[1], app),
        Tab::Bench => render_bench_tab(f, chunks[1], app),
        Tab::Gpu => render_gpu_tab(f, chunks[1], app),
    }

    render_footer(f, chunks[2], app);

    if app.download_modal.open {
        render_download_modal(f, app);
    } else if app.show_help {
        render_help_modal(f);
    }
}

fn render_header(f: &mut Frame<'_>, area: Rect, app: &App) {
    let mut spans = vec![Span::styled(" ◆ arclm  ", theme::bold(Tok::Accent))];

    for (idx, (tab, label)) in [
        (Tab::Models, "1 Modeller"),
        (Tab::Server, "2 Sunucu"),
        (Tab::Bench, "3 Kıyaslama"),
        (Tab::Gpu, "4 GPU"),
    ]
    .into_iter()
    .enumerate()
    {
        if idx > 0 {
            spans.push(Span::raw(" "));
        }
        let style = if app.tab == tab {
            theme::selected()
        } else {
            theme::fg(Tok::Muted)
        };
        spans.push(Span::styled(format!(" {label} "), style));
    }

    // Sağ tarafta kompakt Intel Arc + sunucu özet rozeti
    let gpu = &app.gpu;
    let gpu_name = gpu
        .device
        .as_ref()
        .map(|d| d.name.as_str())
        .unwrap_or("Arc GPU yok");
    let freq_str = gpu
        .freq_act_mhz
        .or(gpu.freq_cur_mhz)
        .map(|m| format!("{m} MHz"))
        .unwrap_or_else(|| "—".to_owned());
    let pow_str = gpu
        .power_w
        .map(|w| format!("{w:.0}W"))
        .unwrap_or_else(|| "—".to_owned());
    let vram_str = match (gpu.vram_used_bytes, gpu.vram_total_bytes) {
        (Some(u), Some(t)) => format!("{}/{}", format_bytes(u), format_bytes(t)),
        (Some(u), None) => format_bytes(u),
        _ => "—".to_owned(),
    };

    let srv_dot = match &app.health {
        HealthStatus::Ready => Span::styled(" ● HAZIR ", theme::bold(Tok::Ok)),
        HealthStatus::Loading => Span::styled(" ◐ YÜKLÜYOR ", theme::bold(Tok::Warn)),
        HealthStatus::Stopped => Span::styled(" ○ KAPALI ", theme::fg(Tok::Muted)),
        HealthStatus::Error(_) => Span::styled(" ● HATA ", theme::bold(Tok::Crit)),
    };

    spans.push(Span::raw("   "));
    spans.push(srv_dot);
    spans.push(Span::styled(
        format!(" │ {gpu_name} · {freq_str} · {pow_str} · VRAM {vram_str}"),
        theme::fg(Tok::Muted),
    ));

    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn render_models_tab(f: &mut Frame<'_>, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
        .split(area);

    // Sol: Model tablosu
    let header = Row::new(["Model", "Mimari", "Param", "Kuant", "Boyut", "8GB NGL"])
        .style(theme::bold(Tok::Accent));

    let rows: Vec<Row<'_>> = app
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let ngl_str = if m.vram.total_layers > 0 {
                format!("{}/{}", m.vram.recommended_ngl, m.vram.max_ngl())
            } else {
                "—".to_owned()
            };
            let style = if i == app.selected_model {
                theme::selected()
            } else {
                Style::default()
            };
            Row::new([
                Cell::from(m.metadata.name.clone()),
                Cell::from(m.metadata.architecture.clone()),
                Cell::from(m.metadata.human_params()),
                Cell::from(m.metadata.quantization.clone()),
                Cell::from(m.metadata.human_size()),
                Cell::from(ngl_str),
            ])
            .style(style)
        })
        .collect();

    let title = format!(" Yerel GGUF Kütüphanesi ({} model) ", app.models.len());
    let table_block = rounded_block(&title, true);

    if app.models.is_empty() {
        let empty = Paragraph::new(vec![
            Line::from(""),
            Line::from(Span::styled(
                "  Yerel GGUF modeli bulunamadı.",
                theme::bold(Tok::Warn),
            )),
            Line::from(""),
            Line::from("  Taranan dizinler:"),
            Line::from(format!(
                "    {}",
                app.config
                    .model_dirs
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
            Line::from(""),
            Line::from("  [d] Hugging Face'ten GGUF indir   [r] Yeniden tara"),
        ])
        .block(table_block)
        .wrap(Wrap { trim: false });
        f.render_widget(empty, cols[0]);
    } else {
        let table = Table::new(
            rows,
            [
                Constraint::Percentage(34),
                Constraint::Percentage(14),
                Constraint::Percentage(12),
                Constraint::Percentage(12),
                Constraint::Percentage(14),
                Constraint::Percentage(14),
            ],
        )
        .header(header)
        .block(table_block);
        f.render_widget(table, cols[0]);
    }

    // Sağ: Seçili model ayrıntıları + 8 GB VRAM offload göstergesi
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(10),
            Constraint::Length(7),
            Constraint::Length(5),
        ])
        .split(cols[1]);

    if let Some(m) = app.selected_model_entry() {
        let meta = &m.metadata;
        let info_lines = vec![
            kv_line("Ad", &meta.name, Tok::Text),
            kv_line("Dosya", &m.filename, Tok::Muted),
            kv_line(
                "Mimari",
                &format!("{} (GGUF v{})", meta.architecture, meta.version),
                Tok::Accent,
            ),
            kv_line(
                "Parametre",
                &format!("{} ({} tensör)", meta.human_params(), meta.tensor_count),
                Tok::Text,
            ),
            kv_line("Kuantizasyon", &meta.quantization, Tok::Power),
            kv_line(
                "Bağlam",
                &meta
                    .context_length
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "—".to_owned()),
                Tok::Text,
            ),
            kv_line(
                "Katman / Gömme",
                &format!(
                    "{} katman · d={}",
                    meta.block_count
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "—".to_owned()),
                    meta.embedding_length
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "—".to_owned())
                ),
                Tok::Text,
            ),
            kv_line(
                "Başlık (Q / KV)",
                &format!(
                    "{} / {}",
                    meta.head_count
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "—".to_owned()),
                    meta.head_count_kv
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "—".to_owned())
                ),
                Tok::Muted,
            ),
        ];
        f.render_widget(
            Paragraph::new(info_lines)
                .block(rounded_block(" GGUF Üstveri ", false))
                .wrap(Wrap { trim: true }),
            right_chunks[0],
        );

        // VRAM offload gauge
        let vram = &m.vram;
        let ratio = if vram.budget_mib > 0 {
            (vram.estimated_used_mib / vram.budget_mib as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let status_tok = match vram.status {
            FitStatus::FullOffload => Tok::Ok,
            FitStatus::PartialOffload => Tok::Warn,
            FitStatus::CpuOnly => Tok::Crit,
        };
        let vram_inner = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(3), Constraint::Min(2)])
            .margin(1)
            .split(right_chunks[1]);

        f.render_widget(
            rounded_block(
                &format!(
                    " {} GiB VRAM Offload ({}) ",
                    app.config.vram_total_mib / 1024,
                    vram.status.label()
                ),
                false,
            ),
            right_chunks[1],
        );

        let gauge = Gauge::default()
            .gauge_style(theme::fg(status_tok))
            .ratio(ratio)
            .label(format!(
                "ngl {}/{} · {:.0}/{:.0} MiB",
                vram.recommended_ngl,
                vram.max_ngl(),
                vram.estimated_used_mib,
                vram.budget_mib as f64
            ));
        f.render_widget(gauge, vram_inner[0]);

        let breakdown = Paragraph::new(Line::from(vec![
            Span::styled("Ağırlık: ", theme::fg(Tok::Muted)),
            Span::raw(format!("{:.0}M  ", vram.weights_vram_mib)),
            Span::styled("KV: ", theme::fg(Tok::Muted)),
            Span::raw(format!("{:.0}M  ", vram.kv_cache_vram_mib)),
            Span::styled("Tampon: ", theme::fg(Tok::Muted)),
            Span::raw(format!("{:.0}M", vram.compute_overhead_mib)),
        ]));
        f.render_widget(breakdown, vram_inner[1]);
    } else {
        f.render_widget(
            Paragraph::new(" Ayrıntı görmek için bir model seçin.")
                .block(rounded_block(" GGUF Üstveri ", false)),
            right_chunks[0],
        );
    }

    // Aktif indirme durumu kutusu veya hızlı eylemler
    let dl_widget = if let Some(ref st) = app.download_status {
        Paragraph::new(st.clone())
            .style(theme::fg(Tok::Accent))
            .block(rounded_block(" İndirme Durumu ", false))
            .wrap(Wrap { trim: true })
    } else {
        Paragraph::new(vec![
            Line::from("  [s/Enter] Seçili modeli llama-server ile başlat"),
            Line::from("  [b] llama-bench çalıştır   [d] HF'ten indir   [r] Tara"),
        ])
        .style(theme::fg(Tok::Muted))
        .block(rounded_block(" Eylemler ", false))
    };
    f.render_widget(dl_widget, right_chunks[2]);
}

fn render_server_tab(f: &mut Frame<'_>, area: Rect, app: &App) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(6), // Parametre & Durum kartları
            Constraint::Length(4), // Token/s metrik şeridi
            Constraint::Min(8),    // Canlı log paneli
        ])
        .split(area);

    // Üst: Sunucu ayarları & kontrol
    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(rows[0]);

    let model_label = app
        .selected_model_entry()
        .map(|m| m.filename.as_str())
        .unwrap_or("(model seçili değil)");
    let param_lines = vec![
        kv_line("Model", model_label, Tok::Accent),
        kv_line(
            "Arka Uç",
            &format!(
                "{} ({})",
                app.backend.label(),
                app.config.llama_server_path.display()
            ),
            Tok::Vram,
        ),
        Line::from(vec![
            Span::styled("Parametre: ", theme::fg(Tok::Muted)),
            param_chip("ngl", &app.srv_ngl.to_string(), app.active_param == 0),
            Span::raw("  "),
            param_chip("ctx", &app.srv_ctx.to_string(), app.active_param == 1),
            Span::raw("  "),
            param_chip(
                "threads",
                &app.srv_threads.to_string(),
                app.active_param == 2,
            ),
            Span::raw("  "),
            param_chip("port", &app.srv_port.to_string(), app.active_param == 3),
        ]),
        Line::from(Span::styled(
            " [p] parametre seç  [+/-] değiştir  [s] başlat  [x] durdur",
            theme::fg(Tok::Muted),
        )),
    ];
    f.render_widget(
        Paragraph::new(param_lines).block(rounded_block(" llama-server Ayarları ", true)),
        top_cols[0],
    );

    let health_tok = match &app.health {
        HealthStatus::Ready => Tok::Ok,
        HealthStatus::Loading => Tok::Warn,
        HealthStatus::Stopped => Tok::Muted,
        HealthStatus::Error(_) => Tok::Crit,
    };
    let pid_str = app
        .server
        .as_ref()
        .map(|s| format!("PID {}", s.pid()))
        .unwrap_or_else(|| "—".to_owned());
    let mut status_lines = vec![
        kv_line("Durum (/health)", app.health.label(), health_tok),
        kv_line("Süreç", &pid_str, Tok::Text),
        kv_line(
            "Uç Nokta",
            &format!("http://{}:{}", app.config.default_host, app.srv_port),
            Tok::Accent,
        ),
    ];
    if non_loopback_host_warning(&app.config.default_host).is_some() {
        status_lines.push(Line::from(Span::styled(
            "⚠ Ağa açık — kimlik doğrulamasız!",
            theme::bold(Tok::Crit),
        )));
    }
    f.render_widget(
        Paragraph::new(status_lines).block(rounded_block(" Sunucu Durumu ", false)),
        top_cols[1],
    );

    // Orta: /metrics token/s kartları
    let metric_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
        ])
        .split(rows[1]);

    let m = &app.metrics;
    render_stat_box(
        f,
        metric_cols[0],
        "Prompt Hızı",
        &format!("{:.1} tok/s", m.prompt_tokens_per_sec),
        Tok::Freq,
    );
    render_stat_box(
        f,
        metric_cols[1],
        "Üretim Hızı",
        &format!("{:.1} tok/s", m.predicted_tokens_per_sec),
        Tok::Ok,
    );
    render_stat_box(
        f,
        metric_cols[2],
        "Toplam Token",
        &format!(
            "{} pr / {} gen",
            m.prompt_tokens_total, m.predicted_tokens_total
        ),
        Tok::Vram,
    );
    render_stat_box(
        f,
        metric_cols[3],
        "İstekler",
        &format!(
            "{} aktif / {} kuyruk",
            m.requests_processing, m.requests_deferred
        ),
        Tok::Power,
    );

    // Alt: Canlı log paneli
    let logs = app.server_logs();
    let visible_height = rows[2].height.saturating_sub(2) as usize;
    let total = logs.len();
    let max_scroll = total.saturating_sub(visible_height);
    let scroll = if app.log_auto_scroll {
        max_scroll
    } else {
        app.log_scroll.min(max_scroll)
    };
    let slice = &logs[scroll..total.min(scroll + visible_height)];
    let log_lines: Vec<Line<'_>> = if slice.is_empty() {
        vec![Line::from(Span::styled(
            "  Henüz log yok. Sunucuyu başlatmak için [s] tuşuna basın.",
            theme::fg(Tok::Muted),
        ))]
    } else {
        slice.iter().map(|l| Line::from(l.as_str())).collect()
    };

    let log_title = format!(
        " Canlı Log ({total} satır{}) ",
        if app.log_auto_scroll {
            " · otomatik kaydırma"
        } else {
            ""
        }
    );
    f.render_widget(
        Paragraph::new(log_lines)
            .block(rounded_block(&log_title, false))
            .wrap(Wrap { trim: false }),
        rows[2],
    );
}

fn render_bench_tab(f: &mut Frame<'_>, area: Rect, app: &App) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(8)])
        .split(area);

    let bench_state = if app.bench_running {
        Span::styled(
            " ◐ llama-bench çalışıyor... lütfen bekleyin ",
            theme::bold(Tok::Warn),
        )
    } else {
        Span::styled(
            " [b] seçili modelde llama-bench çalıştır   [o] sıralama (TG / PP / Tarih)   [x] kaydı sil ",
            theme::fg(Tok::Muted),
        )
    };
    f.render_widget(
        Paragraph::new(Line::from(bench_state)).block(rounded_block(" Kıyaslama Kontrolü ", false)),
        rows[0],
    );

    let header = Row::new([
        "ID",
        "Model",
        "Arka Uç",
        "NGL",
        "T",
        "PP (tok/s)",
        "TG (tok/s)",
        "Tarih",
    ])
    .style(theme::bold(Tok::Accent));

    let table_rows: Vec<Row<'_>> = app
        .bench_runs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let style = if i == app.selected_bench {
                theme::selected()
            } else {
                Style::default()
            };
            let date = r.created_at.get(..16).unwrap_or(&r.created_at).to_owned();
            Row::new([
                Cell::from(r.id.to_string()),
                Cell::from(r.model_name.clone()),
                Cell::from(r.backends.clone()),
                Cell::from(r.n_gpu_layers.to_string()),
                Cell::from(r.n_threads.to_string()),
                Cell::from(format!("{:.1}", r.prompt_ts)),
                Cell::from(format!("{:.1}", r.gen_ts)),
                Cell::from(date),
            ])
            .style(style)
        })
        .collect();

    let title = format!(
        " SQLite Kıyaslama Karşılaştırma Tablosu ({} kayıt · sıra: {}) ",
        app.bench_runs.len(),
        app.bench_sort.label()
    );

    if app.bench_runs.is_empty() {
        f.render_widget(
            Paragraph::new(vec![
                Line::from(""),
                Line::from("  Henüz kayıtlı kıyaslama sonucu yok."),
                Line::from(format!("  Veritabanı: {}", app.config.db_path.display())),
                Line::from("  [b] ile seçili model üzerinde llama-bench çalıştırabilirsiniz."),
            ])
            .block(rounded_block(&title, true)),
            rows[1],
        );
    } else {
        let table = Table::new(
            table_rows,
            [
                Constraint::Length(5),
                Constraint::Percentage(30),
                Constraint::Length(10),
                Constraint::Length(5),
                Constraint::Length(4),
                Constraint::Length(12),
                Constraint::Length(12),
                Constraint::Min(16),
            ],
        )
        .header(header)
        .block(rounded_block(&title, true));
        f.render_widget(table, rows[1]);
    }
}

fn render_gpu_tab(f: &mut Frame<'_>, area: Rect, app: &App) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(5), // Kart özeti
            Constraint::Length(8), // Frekans + Güç sparkline
            Constraint::Min(8),    // VRAM gauge + sparkline
        ])
        .split(area);

    let gpu = &app.gpu;
    let dev_line = match &gpu.device {
        Some(d) => format!(
            "{}  (card{}, PCI {}, aygıt {:#06x}, sürücü: {})",
            d.name,
            d.card,
            if d.pci_slot.is_empty() {
                "—"
            } else {
                &d.pci_slot
            },
            d.device_id,
            d.driver.as_str()
        ),
        None => "Intel Arc / Xe GPU tespit edilemedi".to_owned(),
    };
    let temp_str = gpu
        .temp_c
        .map(|t| format!("{t:.0} °C"))
        .unwrap_or_else(|| "—".to_owned());
    let fan_str = gpu
        .fan_rpm
        .map(|r| format!("{r} RPM"))
        .unwrap_or_else(|| "—".to_owned());

    let summary = Paragraph::new(vec![
        kv_line("Aygıt", &dev_line, Tok::Accent),
        kv_line(
            "Sensörler",
            &format!("Sıcaklık: {temp_str}   Fan: {fan_str}"),
            Tok::Text,
        ),
        kv_line(
            "llama.cpp Arka Uç",
            &format!(
                "{} ({})",
                app.backend.label(),
                app.config.llama_server_path.display()
            ),
            Tok::Ok,
        ),
    ])
    .block(rounded_block(
        " Intel Arc GPU Bilgisi (arctop uyarlaması) ",
        true,
    ));
    f.render_widget(summary, rows[0]);

    // Orta satır: Frekans ve Güç sparkline
    let mid_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(rows[1]);

    let freq_title = format!(
        " Frekans: {} MHz (maks {}) ",
        gpu.freq_act_mhz
            .or(gpu.freq_cur_mhz)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".to_owned()),
        gpu.freq_max_mhz
            .map(|v| v.to_string())
            .unwrap_or_else(|| "—".to_owned())
    );
    let freq_spark = Sparkline::default()
        .block(rounded_block(&freq_title, false))
        .style(theme::fg(Tok::Freq))
        .max(u64::from(gpu.freq_max_mhz.unwrap_or(2400).max(100)))
        .data(&app.freq_history);
    f.render_widget(freq_spark, mid_cols[0]);

    let pow_title = format!(
        " Güç: {} / limit {} ",
        gpu.power_w
            .map(|w| format!("{w:.1} W"))
            .unwrap_or_else(|| "—".to_owned()),
        gpu.power_limit_w
            .map(|w| format!("{w:.0} W"))
            .unwrap_or_else(|| "—".to_owned())
    );
    let pow_spark = Sparkline::default()
        .block(rounded_block(&pow_title, false))
        .style(theme::fg(Tok::Power))
        .max(gpu.power_limit_w.unwrap_or(225.0).max(10.0) as u64)
        .data(&app.power_history);
    f.render_widget(pow_spark, mid_cols[1]);

    // Alt satır: VRAM çubuğu ve geçmişi
    let vram_inner = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(3)])
        .margin(1)
        .split(rows[2]);

    let used_b = gpu.vram_used_bytes.unwrap_or(0);
    let total_b = gpu
        .vram_total_bytes
        .unwrap_or(app.config.vram_total_mib * 1024 * 1024);
    let vram_ratio = if total_b > 0 {
        (used_b as f64 / total_b as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vram_title = format!(
        " VRAM (fdinfo): {} / {} ({:.1}%) ",
        gpu.vram_used_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "—".to_owned()),
        format_bytes(total_b),
        vram_ratio * 100.0
    );
    f.render_widget(rounded_block(&vram_title, false), rows[2]);

    let vram_gauge = Gauge::default()
        .gauge_style(theme::fg(Tok::Vram))
        .ratio(vram_ratio)
        .label(format!(
            "{} / {}",
            format_bytes(used_b),
            format_bytes(total_b)
        ));
    f.render_widget(vram_gauge, vram_inner[0]);

    let vram_spark = Sparkline::default()
        .style(theme::fg(Tok::Vram))
        .max((total_b / (1024 * 1024)).max(1))
        .data(&app.vram_history);
    f.render_widget(vram_spark, vram_inner[1]);
}

fn render_footer(f: &mut Frame<'_>, area: Rect, app: &App) {
    let left = " 1-4 sekme  Tab sonraki  ↑↓/jk seçim  s başlat  x durdur  d HF indir  b bench  F1 yardım  q çıkış";
    let line = if let Some(msg) = &app.status_message {
        Line::from(vec![
            Span::styled(format!(" {msg} "), theme::bold(Tok::Warn)),
            Span::styled(" │ ", theme::fg(Tok::Surface)),
            Span::styled("F1 yardım  q çıkış", theme::fg(Tok::Muted)),
        ])
    } else {
        Line::from(Span::styled(left, theme::fg(Tok::Muted)))
    };
    f.render_widget(Paragraph::new(line), area);
}

fn render_download_modal(f: &mut Frame<'_>, app: &App) {
    let area = centered_rect(64, 12, f.area());
    f.render_widget(Clear, area);
    let m = &app.download_modal;

    let repo_style = if m.focus == DownloadField::Repo {
        theme::bold(Tok::Accent)
    } else {
        theme::fg(Tok::Text)
    };
    let file_style = if m.focus == DownloadField::Filename {
        theme::bold(Tok::Accent)
    } else {
        theme::fg(Tok::Text)
    };

    let lines = vec![
        Line::from(Span::styled(
            "Hugging Face Hub'dan GGUF İndir (devam ettirme destekli)",
            theme::bold(Tok::Accent),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled("Depo (org/repo): ", theme::fg(Tok::Muted)),
            Span::styled(
                format!(
                    "{}{}",
                    m.repo,
                    if m.focus == DownloadField::Repo {
                        "▏"
                    } else {
                        ""
                    }
                ),
                repo_style,
            ),
        ]),
        Line::from(vec![
            Span::styled("Dosya (.gguf)  : ", theme::fg(Tok::Muted)),
            Span::styled(
                format!(
                    "{}{}",
                    m.filename,
                    if m.focus == DownloadField::Filename {
                        "▏"
                    } else {
                        ""
                    }
                ),
                file_style,
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            format!("Hedef: {}", app.config.primary_model_dir().display()),
            theme::fg(Tok::Muted),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "[Tab] Alan değiştir   [Enter] İndirmeyi başlat   [Esc] İptal",
            theme::fg(Tok::Muted),
        )),
    ];

    let widget = Paragraph::new(lines)
        .block(rounded_block(" Hugging Face İndirme ", true))
        .wrap(Wrap { trim: false });
    f.render_widget(widget, area);
}

fn render_help_modal(f: &mut Frame<'_>) {
    let area = centered_rect(66, 17, f.area());
    f.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("arclm — Kısayollar", theme::bold(Tok::Accent))),
        Line::from(""),
        Line::from("  1 - 4 / Tab       Görünümler arası geçiş (Modeller, Sunucu, Kıyaslama, GPU)"),
        Line::from("  ↑↓ / j k          Listede hareket (Sunucu sekmesinde log kaydır)"),
        Line::from("  s / Enter         Seçili modelde llama-server başlat"),
        Line::from("  x                 Çalışan llama-server'ı durdur (Kıyaslama'da kaydı sil)"),
        Line::from("  p / + -           Sunucu sekmesinde parametre seç ve değerini değiştir"),
        Line::from("  d                 Hugging Face GGUF indirme penceresini aç"),
        Line::from("  b                 Seçili modelde llama-bench çalıştır ve SQLite'a kaydet"),
        Line::from("  o                 Kıyaslama tablosu sıralamasını değiştir"),
        Line::from("  r                 Model kütüphanesini ve kıyaslama tablosunu yenile"),
        Line::from("  F1 / ?            Bu yardım ekranını aç / kapat"),
        Line::from("  q / Esc           Çıkış (çalışan llama-server temizce kapatılır)"),
        Line::from(""),
        Line::from(Span::styled(
            "  GPU telemetrisi arctop projesinin sysfs/hwmon/fdinfo yönteminden uyarlanmıştır.",
            theme::fg(Tok::Muted),
        )),
    ];
    f.render_widget(
        Paragraph::new(lines)
            .block(rounded_block(" Yardım ", true))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn rounded_block(title: &str, focused: bool) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(if focused {
            theme::border_focus()
        } else {
            theme::border()
        })
        .title(Span::styled(
            title.to_owned(),
            if focused {
                theme::bold(Tok::Accent)
            } else {
                theme::fg(Tok::Muted)
            },
        ))
}

fn kv_line<'a>(key: &'a str, value: &str, val_tok: Tok) -> Line<'a> {
    Line::from(vec![
        Span::styled(format!(" {key:<15}: "), theme::fg(Tok::Muted)),
        Span::styled(value.to_owned(), theme::fg(val_tok)),
    ])
}

fn param_chip<'a>(name: &'a str, val: &str, active: bool) -> Span<'a> {
    let style = if active {
        theme::selected()
    } else {
        theme::fg(Tok::Text)
    };
    Span::styled(format!(" {name}={val} "), style)
}

fn render_stat_box(f: &mut Frame<'_>, area: Rect, title: &str, value: &str, tok: Tok) {
    let widget = Paragraph::new(Line::from(Span::styled(
        format!(" {value}"),
        theme::bold(tok),
    )))
    .block(rounded_block(&format!(" {title} "), false));
    f.render_widget(widget, area);
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    let w = width.min(area.width.saturating_sub(2));
    let h = height.min(area.height.saturating_sub(2));
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect::new(x, y, w, h)
}
