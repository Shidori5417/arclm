# arclm

[![License: MIT/Apache-2.0](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](#lisans)

Intel Arc GPU'lar üzerinde `llama.cpp` ile yerel LLM çalıştırmayı yöneten terminal arayüzü (TUI) ve başsız CLI aracı. Rust (edition 2024) ve ratatui ile yazılmıştır.

- **Model kütüphanesi:** Yerel GGUF dosyalarını tarar (`~/.local/share/arclm/models` + yapılandırma dizinleri), saf Rust GGUF v2/v3 ayrıştırıcısı ile mimari, parametre, kuantizasyon, katman ve bağlam bilgisini milisaniyeler içinde okur.
- **8 GB VRAM katman tahmini:** Ağırlık boyutları (`output.weight` / bağlı `token_embd.weight` dahil, `token_embd` girişi CPU'da kalacak şekilde), KV önbelleği (`f16` / `q8_0` / `q4_0`) ve Vulkan/SYCL hesaplama tamponunu hesaba katarak Intel Arc A750 (8 GB VRAM) için önerilen `--n-gpu-layers` değerini verir (`llama.cpp` tam offload için `n_layer + 1` kuralı uygulanır).
- **Hugging Face indirme:** Depo ve dosya adıyla GGUF indirir; `.part` dosyası ve HTTP `Range` (`Content-Range` ofset doğrulamalı) ile kaldığı yerden devam eder, indirme sonunda SHA-256 bütünlüğünü doğrular, ilerleme ve hız gösterir.
- **`llama-server` yönetimi:** Süreci başlatır/durdurur (`ngl`, `ctx`, `threads`, `port`), canlı log paneli sunar, `/health` ve `/metrics` (Prometheus) uç noktalarından anlık prompt ve üretim `tok/s` değerlerini gösterir.
- **Kıyaslama (benchmark) ve SQLite:** `llama-bench` çalıştırır, sonuçları SQLite veritabanına kaydeder ve model/ayar karşılaştırma tablosu sunar *(not: bu makinede `llama-bench` derli değildir; akış yalnızca mock ikiliyle test edilmiştir)*.
- **Canlı Intel Arc GPU paneli:** Frekans (MHz), güç (W / limit), sıcaklık (°C), fan (RPM) ve `fdinfo` tabanlı VRAM kullanımını izler. Root gerektirmez.
- **Başsız CLI:** `arclm list`, `arclm info`, `arclm serve`, `arclm bench`, `arclm pull` komutlarıyla scriptlerden ve SSH oturumlarından doğrudan kullanılabilir.

**Birincil hedef:** Intel Arc A750 (DG2, 8 GB VRAM, `i915` sürücüsü, Arch / CachyOS) ve `llama.cpp` Vulkan arka ucu.
**Durum:** v0.1 — erken sürüm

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
# Ayrı derlenmesi gerekir (bu makinede varsayılan olarak mevcut değildir):
# llama.cpp kök dizininde: `cmake --build build --target llama-bench`
llama_bench_path = "/home/noelbaba/src/llama.cpp/build/bin/llama-bench"
db_path = "/home/noelbaba/.local/share/arclm/arclm.db"
default_host = "127.0.0.1" # DİKKAT: llama-server kimlik doğrulamasızdır; 0.0.0.0 ağa açar
default_port = 8080
default_ctx = 4096
default_threads = 8
vram_total_mib = 8192
vram_reserve_mib = 512
hf_revision = "main"
```

> **Not (`llama.cpp` arka ucu ve `llama-bench`):** `arclm`, `llama-server` ikilisinin bulunduğu dizindeki `libggml-vulkan.so` / `libggml-sycl.so` kütüphanelerini (veya üst dizindeki `CMakeCache.txt` dosyasını) okuyarak etkin arka ucu otomatik tespit eder. Bu makinede `/home/noelbaba/src/llama.cpp/build/bin/llama-bench` derli değildir; kıyaslama akışı şu ana kadar yalnızca mock ikiliyle test edilmiştir. Gerçek kıyaslama için `llama.cpp` kök dizininde `cmake --build build --target llama-bench` komutuyla ayrıca derleyip `llama_bench_path` değerini doğrulayın.
>
> **Güvenlik notu (`llama-server`):** `llama-server` kimlik doğrulamasızdır. Varsayılan `default_host = "127.0.0.1"` yalnızca bu makineden erişime izin verir. `--host 0.0.0.0` veya ağ arayüzü adresi verildiğinde yerel ağdaki diğer cihazlar doğrudan erişebilir; `arclm` bu durumda hem CLI hem TUI'de uyarı gösterir.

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

## Bilinen sınırlamalar

- **`llama-bench` doğrulaması:** Geliştirme ortamında `/home/noelbaba/src/llama.cpp/build/bin/llama-bench` derli değildir; kıyaslama (`bench`) çalıştırma ve JSON ayrıştırma akışı yalnızca mock ikili ve örnek çıktıyla test edilmiştir. Gerçek kullanım için `llama.cpp` kök dizininde `cmake --build build --target llama-bench` ile derlenmesi gerekir.
- **TUI testi:** Ratatui arayüzü yalnızca `ratatui::backend::TestBackend` ile otomatik test edilmiştir; gerçek bir TTY oturumunda uzun süreli etkileşimli kullanım, terminal yeniden boyutlandırma ve yoğun log akışı altında henüz doğrulanmamıştır.
- **`llama-server` güvenliği:** `llama-server` kimlik doğrulamasızdır; `127.0.0.1` dışındaki dinleme adreslerinde (`0.0.0.0` vb.) erişim denetimi için ters vekil veya güvenlik duvarı kullanılmalıdır.
- **İndirme doğrulaması:** Beklenen SHA-256 Hugging Face'ten (`X-Linked-Etag` / `ETag` başlığı veya tree API `lfs.oid`) alınamazsa bütünlük doğrulaması atlanır ve kullanıcıya uyarı gösterilir; bu durumda indirilen dosya hash ile karşılaştırılmamış olur. SHA-256 uyuşmazlığında ise bozuk `.part` dosyası silinir ve yeniden indirme gerekir.
- **VRAM tahmini:** `-ngl` ve MiB tahmini GGUF tensör boyutlarına, KV önbellek hesabına ve sabit hesaplama tamponu yaklaşımına dayanır; sürücü sürümüne, bağlam uzunluğuna ve paralel slot sayısına göre gerçek VRAM tüketimi farklılık gösterebilir.

## Kaynak atfı

Intel Arc GPU keşfi, `SysFs` kök enjeksiyonu, `hwmon` etiket seçimi / `energyK_input` Δ güç hesabı, `/proc/<pid>/fdinfo` istemci-tekilleştirmeli VRAM okuma mantığı ve Arc mavi TUI renk paleti aynı geliştiricinin **`arctop`** projesinden (MIT OR Apache-2.0) uyarlanmıştır.

## Geliştirme

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

Ajan ve katkı kuralları [AGENTS.md](AGENTS.md), geliştirme planı [docs/YOL_HARITASI.md](docs/YOL_HARITASI.md) dosyasındadır.

## Lisans

MIT veya Apache-2.0, seçiminize bağlı. Bkz. [LICENSE-MIT](LICENSE-MIT) ve [LICENSE-APACHE](LICENSE-APACHE).
