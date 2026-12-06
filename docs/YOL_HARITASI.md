# arclm — Yol Haritası

Intel Arc (birincil hedef: Arc A750 8 GB VRAM, Arch / CachyOS) üzerinde `llama.cpp` yerel LLM yönetim aracı geliştirme planı.

## Faz 1 — Çekirdek ve Model Kütüphanesi (v0.1)
- [x] Cargo workspace (`arclm-core` + `arclm`), Rust edition 2024, MIT/Apache-2.0 çift lisans
- [x] `~/.config/arclm/config.toml` yapılandırma yönetimi ve varsayılan yollar
- [x] Saf Rust akışlı GGUF v2/v3 başlık, üstveri ve tensör bilgisi ayrıştırıcısı (`gguf.rs`)
- [x] 8 GB VRAM katman offload tahmini: katman ağırlıkları, KV önbelleği (`f16`/`q8_0`/`q4_0`) ve hesaplama tamponu (`vram.rs`)
- [x] Yerel GGUF dizin tarayıcısı ve ad/yol model çözümleyici (`library.rs`)

## Faz 2 — Süreç, İndirme, Kıyaslama ve GPU Telemetrisi (v0.1)
- [x] Hugging Face Hub GGUF indirici: ilerleme bildirimi, `.part` + HTTP `Range` devam ettirme, mock sunucu testleri (`hf.rs`)
- [x] `llama-server` süreç başlatma/durdurma, Vulkan/SYCL arka uç tespiti, canlı log tamponu, `/health` ve `/metrics` (Prometheus `tok/s`) ayrıştırıcı (`server.rs`)
- [x] `llama-bench` JSON çıktı ayrıştırıcısı ve SQLite (`rusqlite`) kıyaslama deposu (`bench.rs`)
- [x] Intel Arc frekans/güç/sıcaklık/fan/VRAM okuyucusu (`arctop` sysfs/hwmon/fdinfo mantığından uyarlandı; `gpu.rs`)

## Faz 3 — Başsız CLI ve Ratatui TUI (v0.1)
- [x] Başsız CLI: `arclm list`, `arclm info <model>`, `arclm serve <model>`, `arclm bench <model>`, `arclm pull <repo> <dosya>`
- [x] Ratatui TUI: 4 sekme (Modeller, Sunucu, Kıyaslama, GPU), canlı Arc başlık rozeti, Hugging Face indirme modalı, yardım ekranı, truecolor/256/`NO_COLOR` paleti
- [x] Gerçek yerel GGUF dosyalarıyla `arclm info` doğrulaması

## Faz 4 — Gelişmiş Sunucu ve Kıyaslama Özellikleri (Planlanan)
- [ ] TUI içinden hızlı sohbet / prompt test paneli (`/v1/chat/completions` akışlı yanıt)
- [ ] `llama-server` router modu (`--models-dir`) desteği ile birden fazla model arasında geçiş
- [ ] `llama-bench` için çoklu parametre taraması (örn. `-ngl 20,24,28,32` otomatik süpürme) ve grafik karşılaştırma
- [ ] Hugging Face depo arama / dosya listeleme (GGUF kuantizasyon seçici)

## Faz 5 — Donanım ve Dağıtım (Planlanan)
- [ ] Intel Arc Battlemage (`xe` sürücüsü) gerçek donanım doğrulaması ve çoklu GPU seçimi
- [ ] `llama-server` canlı `/slots` izleme ve KV önbellek doluluk çubuğu
- [ ] AUR `PKGBUILD` ve GitHub Actions CI iş akışı
