# AGENTS.md — Geliştirici ve ajan kuralları

Bu dosya, `arclm` deposunda çalışan ajanlar ve geliştiriciler için ortak teknik kuralları tanımlar (`arctop` deposunun çalışma disiplini temel alınmıştır).

## Genel ilkeler
- Tüm geliştirme `arclm` çalışma alanında yürütülür. Harici depolar (`/home/noelbaba/src/llama.cpp`, `/home/noelbaba/Projeler/arctop`) yalnızca salt okunur referanstır; değiştirilmez ve yeniden derlenmez.
- Sistem paketi kurma veya `sudo` gerektiren adımlar otomasyona alınmaz.
- Testlerde gerçek dış ağa çıkılmaz ve büyük model dosyaları indirilmez; Hugging Face indirmeleri yerel `TcpListener` mock sunucusuyla, `llama-bench` sahte ikili/JSON çıktısıyla, GPU okumaları kök enjeksiyonlu `SysFs` fixture'larıyla test edilir.

## Rust kuralları
- **Edition:** Rust 2024 (`workspace.package.edition = "2024"`).
- **Kalite kapısı:** Her anlamlı değişiklik sonunda şu üç komut temiz geçmelidir:
  ```bash
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test
  ```
- **Hata yönetimi:** `arclm-core` içinde `thiserror`, `arclm` ikilisinde `anyhow` kullanılır.
- **`unwrap()` / `expect()`:** Üretim kodunda kullanılmaz; yalnızca testlerde veya açıkça yorumla belgelenmiş değişmezlerde izin verilir.
- **`unsafe`:** Varsayılan olarak yasaktır; mutlak zorunluluk varsa `// SAFETY:` gerekçesi eklenir.
- **Belgeleme ve test:** Her `pub` öğenin kısa Türkçe doc yorumu ve her çekirdek modülün en az bir birim testi bulunur.
- **Tema kuralı:** TUI görünümlerinde doğrudan `Color::Rgb` / `Color::Indexed` kullanılmaz; tüm renkler `tui::theme::Tok` üzerinden alınır (`NO_COLOR` uyumluluğu için).

## Mimari sınırlar
- `arclm-core` hiçbir terminal veya Ratatui bağımlılığı içermez.
- `llama-server` alt süreçleri çıkışta ve `Drop` sırasında güvenle sonlandırılır; yetim süreç bırakılmaz.
- `arctop`'tan uyarlanan donanım okuma mantığında kaynak atfı modül üst yorumunda korunur.

## Git kuralları
- Commit mesajları kısa, anlamlı ve Türkçe yazılır (örn. `feat: GGUF v2/v3 ayrıştırıcı ve 8 GB VRAM tahmini`).
- Kullanıcı açıkça istemedikçe uzak depo (`remote`) eklenmez ve `git push` yapılmaz.
