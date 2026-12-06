//! Gerçek sistemde Intel Arc GPU telemetrisini ve `llama-server` arka ucunu yoklar.
//!
//! Kullanım: `cargo run -p arclm-core --example probe`

use std::path::Path;
use std::thread;
use std::time::Duration;

use arclm_core::config::{DEFAULT_LLAMA_SERVER_PATH, DEFAULT_VRAM_TOTAL_MIB};
use arclm_core::{ArcMonitor, detect_backend, format_bytes};

fn main() {
    let server_path = Path::new(DEFAULT_LLAMA_SERVER_PATH);
    let backend = detect_backend(server_path);
    println!(
        "llama-server : {} (mevcut: {}, arka uç: {})",
        server_path.display(),
        server_path.is_file(),
        backend.label()
    );

    let mut mon = ArcMonitor::new(DEFAULT_VRAM_TOTAL_MIB);
    let _first = mon.sample();
    thread::sleep(Duration::from_millis(500));
    let snap = mon.sample();

    match &snap.device {
        Some(dev) => {
            println!(
                "GPU          : {} (card{}, PCI {}, sürücü: {})",
                dev.name,
                dev.card,
                dev.pci_slot,
                dev.driver.as_str()
            );
            println!(
                "Frekans      : act={:?} MHz, cur={:?} MHz, maks={:?} MHz",
                snap.freq_act_mhz, snap.freq_cur_mhz, snap.freq_max_mhz
            );
            println!(
                "Güç          : {:?} W / limit {:?} W",
                snap.power_w.map(|w| (w * 10.0).round() / 10.0),
                snap.power_limit_w
            );
            println!(
                "Sıcaklık/Fan : {:?} °C / {:?} RPM",
                snap.temp_c, snap.fan_rpm
            );
            println!(
                "VRAM         : {} / {}",
                snap.vram_used_bytes
                    .map(format_bytes)
                    .unwrap_or_else(|| "—".to_owned()),
                snap.vram_total_bytes
                    .map(format_bytes)
                    .unwrap_or_else(|| "—".to_owned())
            );
        }
        None => println!("GPU          : Intel Arc/Xe aygıtı bulunamadı"),
    }
}
