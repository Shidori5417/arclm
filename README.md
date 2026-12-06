# arclm

[![License: MIT/Apache-2.0](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#lisans)

Intel Arc GPU'lar üzerinde `llama.cpp` ile yerel LLM çalıştırmayı yöneten terminal arayüzü (TUI) ve başsız CLI aracı. Rust (edition 2024) ve ratatui ile yazılmıştır.

- **Model kütüphanesi:** Yerel GGUF dosyalarını tarar (`~/.local/share/arclm/models` + yapılandırma dizinleri), saf Rust GGUF v2/v3 ayrıştırıcısı ile mimari, parametre, kuantizasyon, katman ve bağlam bilgisini milisaniyeler içinde okur.
- **8 GB VRAM katman tahmini:** Ağırlık boyutları, KV önbelleği (`f16` / `q8_0` / `q4_0`) ve Vulkan/SYCL hesaplama tamponunu hesaba katarak Intel Arc A750 (8 GB VRAM) için önerilen `--n-gpu-layers` değerini verir.
- **Hugging Face indirme:** Depo ve dosya adıyla GGUF indirir; `.part` dosyası ve HTTP `Range` başlığı ile kaldığı yerden devam eder, ilerleme ve hız gösterir.
- **`llama-server` yönetimi:** Süreci başlatır/durdurur (`ngl`, `ctx`, `threads`, `port`), canlı log paneli sunar, `/health` ve `/metrics` (Prometheus) uç noktalarından anlık prompt ve üretim `tok/s` değerlerini gösterir.
- **Kıyaslama (benchmark) ve SQLite:** `llama-bench` çalıştırır, sonuçları SQLite veritabanına kaydeder ve model/ayar karşılaştırma tablosu sunar.
- **Canlı Intel Arc GPU paneli:** Frekans (MHz), güç (W / limit), sıcaklık (°C), fan (RPM) ve `fdinfo` tabanlı VRAM kullanımını izler. Root gerektirmez.
- **Başsız CLI:** `arclm list`, `arclm info`, `arclm serve`, `arclm bench`, `arclm pull` komutlarıyla scriptlerden ve SSH oturumlarından doğrudan kullanılabilir.

**Birincil hedef:** Intel Arc A750 (DG2, 8 GB VRAM, `i915` sürücüsü, Arch / CachyOS) ve `llama.cpp` Vulkan arka ucu.
**Durum:** v0.1 — kullanılabilir

## Kurulum

### Gereksinimler
- Rust 1.85+ (edition 2024)
- Derlenmiş `llama.cpp` (`llama-server`; kıyaslama için ayrıca `llama-bench`)
- Linux 6.8+ ve `i915` veya `xe` sürücülü Intel Arc GPU (GPU izleme için root gerekmez)

### Kaynaktan derleme

```bash
cd /home/noelbaba/Projeler/arclm
cargo build --release
./target/release/arclm
```

İsteğe bağlı olarak `~/.local/bin` içine kurulum:

```bash
cargo install --path crates/arclm
```

## Yapılandırma

Yapılandırma dosyası `~/.config/arclm/config.toml` konumunda aranır (yoksa varsayılanlar kullanılır):

```toml
model_dirs = [
  "/home/noelbaba/.local/share/arclm/models",
  "/home/noelbaba/Projeler/BasicShorts/models",
]
llama_server_path = "/home/noelbaba/src/llama.cpp/build/bin/llama-server"
llama_bench_path = "/home/noelbaba/src/llama.cpp/build/bin/llama-bench"
db_path = "/home/noelbaba/.local/share/arclm/arclm.db"
default_host = "127.0.0.1"
default_port = 8080
default_ctx = 4096
default_threads = 8
vram_total_mib = 8192
vram_reserve_mib = 512
hf_revision = "main"
```

> **Not (`llama.cpp` arka ucu):** `arclm`, `llama-server` ikilisinin bulunduğu dizindeki `libggml-vulkan.so` / `libggml-sycl.so` kütüphanelerini (veya üst dizindeki `CMakeCache.txt` dosyasını) okuyarak etkin arka ucu otomatik tespit eder. `llama-bench` henüz derlenmediyse `llama.cpp` derleme dizininde `cmake --build build --target llama-bench` ile derleyip yolunu `llama_bench_path` olarak gösterebilirsiniz.

## Kullanım

### Etkileşimli TUI

```bash
arclm
# veya
arclm tui
```

#### Kısayollar

| Tuş | İşlev |
|---|---|
| `1-4` / `Tab` | Sekme değiştir (Modeller, Sunucu, Kıyaslama, GPU) |
| `↑↓` / `j k` | Liste seçimi (Sunucu sekmesinde log kaydırma) |
| `s` / `Enter` | Seçili modelde `llama-server` başlat |
| `x` | Çalışan `llama-server`'ı durdur (Kıyaslama sekmesinde seçili kaydı sil) |
| `p` | Sunucu sekmesinde düzenlenecek parametreyi seç (`ngl`, `ctx`, `threads`, `port`) |
| `+` / `-` | Seçili sunucu parametresini artır / azalt |
| `d` | Hugging Face GGUF indirme penceresini aç |
| `b` | Seçili modelde `llama-bench` çalıştır ve SQLite'a kaydet |
| `o` | Kıyaslama tablosu sıralamasını değiştir (Tarih / Üretim tok/s / Prompt tok/s) |
| `r` | Model kütüphanesini ve kıyaslama tablosunu yenile |
| `F1` / `?` | Yardım penceresi |
| `Esc` | Modalı kapat veya etkin indirmeyi iptal et |
| `q` | Çıkış (çalışan `llama-server` güvenle sonlandırılır) |

Renkler: truecolor, 256 renk ve `NO_COLOR` desteklenir.

### Başsız CLI

```bash
# Yerel GGUF modellerini listele
arclm list
arclm list --json

# GGUF üstverisini ve 8 GB VRAM offload tahminini incele (kütüphane adı veya doğrudan dosya yolu)
arclm info /home/noelbaba/Projeler/BasicShorts/models/llm.gguf
arclm info llm --ctx 8192 --kv q8-0 --json

# llama-server'ı başsız başlat (ngl verilmezse 8 GB VRAM tahmini kullanılır)
arclm serve llm --ctx 4096 --port 8080

# llama-bench çalıştır ve SQLite'a kaydet
arclm bench llm --ngl 28 --threads 8 --prompt 512 --gen 128 --reps 3

# Kayıtlı kıyaslama sonuçlarını karşılaştır
arclm bench --compare
arclm bench qwen --compare --json

# Hugging Face'ten GGUF indir (yarım kalırsa aynı komutla devam eder)
arclm pull Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf
```

## Mimari

Çalışma alanı iki crate olarak ayrılmıştır:

```text
arclm/
├── crates/
│   ├── arclm-core/          # TUI'den bağımsız çekirdek kütüphane
│   │   └── src/
│   │       ├── config.rs    # TOML yapılandırma ve varsayılan yollar
│   │       ├── gguf.rs      # Saf Rust akışlı GGUF v2/v3 başlık ve tensör ayrıştırıcı
│   │       ├── vram.rs      # Katman + KV önbelleği + tampon VRAM offload tahmini
│   │       ├── library.rs   # Dizin tarama ve model çözümleyici
│   │       ├── hf.rs        # Hugging Face indirici (HTTP Range devam ettirme)
│   │       ├── server.rs    # llama-server süreç yönetimi, canlı log, /health & /metrics
│   │       ├── bench.rs     # llama-bench JSON ayrıştırıcı ve SQLite (rusqlite) deposu
│   │       └── gpu.rs       # Intel Arc sysfs/hwmon/fdinfo telemetrisi (arctop uyarlaması)
│   └── arclm/               # CLI + Ratatui TUI ikilisi
│       └── src/
│           ├── cli.rs       # clap komut tanımları
│           ├── headless.rs  # Başsız alt komut çıktıları
│           └── tui/         # Ratatui uygulama döngüsü, 4 görünüm, modallar ve tema
└── docs/
    └── YOL_HARITASI.md      # Aşama bazlı geliştirme yol haritası
```

## Kaynak atfı

Intel Arc GPU keşfi, `SysFs` kök enjeksiyonu, `hwmon` etiket seçimi / `energyK_input` Δ güç hesabı, `/proc/<pid>/fdinfo` istemci-tekilleştirmeli VRAM okuma mantığı ve Arc mavi TUI renk paleti aynı geliştiricinin **`arctop`** projesinden (MIT OR Apache-2.0) uyarlanmıştır.

## Geliştirme

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

Ajan ve katkı kuralları [AGENTS.md](AGENTS.md), geliştirme planı [docs/YOL_HARITASI.md](docs/YOL_HARITASI.md) dosyasındadır.

## Lisans

MIT veya Apache-2.0, seçiminize bağlı. Bkz. [LICENSE-MIT](LICENSE-MIT) ve [LICENSE-APACHE](LICENSE-APACHE).
