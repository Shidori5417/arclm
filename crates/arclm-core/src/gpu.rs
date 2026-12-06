//! Intel Arc GPU telemetri okuyucusu (frekans, güç, sıcaklık, fan, VRAM).
//!
//! # Kaynak Atfı
//! Bu modüldeki sysfs/hwmon/DRM keşif yolları, `SysFs` kök enjeksiyonu,
//! `energyK_input` Δ güç hesabı, `*_label` seçimi ve `/proc/<pid>/fdinfo`
//! tabanlı istemci-tekilleştirmeli VRAM okuma mantığı, aynı geliştiricinin
//! **`arctop`** projesinden (`/home/noelbaba/Projeler/arctop`, MIT OR Apache-2.0)
//! uyarlanmıştır (`discover.rs`, `pci_ids.rs`, `sysfs.rs`, `source/freq.rs`,
//! `source/hwmon.rs`, `source/fdinfo.rs`).

use std::collections::HashMap;
use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::ReadError;

/// Desteklenen Intel DRM çekirdek sürücüleri.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuDriver {
    /// Klasik Intel DRM sürücüsü (Alchemist / DG2 için birincil).
    I915,
    /// Yeni Intel Xe DRM sürücüsü (Battlemage ve yeni çekirdekler).
    Xe,
}

impl GpuDriver {
    /// Sürücü adı.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::I915 => "i915",
            Self::Xe => "xe",
        }
    }
}

/// Keşfedilen Intel Arc GPU aygıtı.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArcDevice {
    /// `/sys/class/drm/cardN` numarası.
    pub card: u32,
    /// PCI yuvası (örn. `0000:03:00.0`).
    pub pci_slot: String,
    /// PCI aygıt kimliği (örn. `0x56a1` = Arc A750).
    pub device_id: u16,
    /// Okunabilir model adı (örn. `Intel Arc A750`).
    pub name: String,
    /// Etkin çekirdek sürücüsü.
    pub driver: GpuDriver,
    /// Bilinen varsayılan toplam VRAM (MiB); i915 sysfs'de toplam olmadığında yedek.
    pub known_vram_mib: Option<u64>,
}

/// Bir örnekleme anındaki GPU telemetri özeti.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GpuSnapshot {
    /// Aygıt bilgisi (bulunamadıysa `None`).
    pub device: Option<ArcDevice>,
    /// Gerçekleşen GT frekansı (MHz).
    pub freq_act_mhz: Option<u32>,
    /// İstenen GT frekansı (MHz).
    pub freq_cur_mhz: Option<u32>,
    /// Alt sınır frekans (MHz).
    pub freq_min_mhz: Option<u32>,
    /// Üst sınır frekans (MHz).
    pub freq_max_mhz: Option<u32>,
    /// Anlık güç tüketimi (W).
    pub power_w: Option<f32>,
    /// Güç limiti (W).
    pub power_limit_w: Option<f32>,
    /// Paket sıcaklığı (°C).
    pub temp_c: Option<f32>,
    /// Fan hızı (RPM).
    pub fan_rpm: Option<u32>,
    /// Kullanılan VRAM (bayt, fdinfo resident toplamı).
    pub vram_used_bytes: Option<u64>,
    /// Toplam VRAM (bayt, bilinen kart kapasitesi veya yapılandırmadan).
    pub vram_total_bytes: Option<u64>,
    /// Okunamayan metrikler için kısa açıklama notu.
    pub notes: Vec<String>,
}

/// Kök dizini enjekte edilebilen sysfs/proc okuyucusu (arctop `sysfs.rs`'ten uyarlandı).
#[derive(Debug, Clone)]
pub struct SysFs {
    root: PathBuf,
}

impl SysFs {
    /// Gerçek dosya sistemi (`/`).
    pub fn real() -> Self {
        Self {
            root: PathBuf::from("/"),
        }
    }

    /// Test fixture dizini için özel kök.
    pub fn with_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn full(&self, p: &Path) -> PathBuf {
        let rel: PathBuf = p
            .components()
            .filter(|c| !matches!(c, Component::RootDir | Component::Prefix(_)))
            .collect();
        self.root.join(rel)
    }

    fn map_io(p: &Path, e: std::io::Error) -> ReadError {
        match e.kind() {
            ErrorKind::NotFound => ReadError::NotFound(p.to_path_buf()),
            ErrorKind::PermissionDenied => ReadError::PermissionDenied(p.to_path_buf()),
            _ => ReadError::Io {
                path: p.to_path_buf(),
                source: e,
            },
        }
    }

    /// Dosyayı metin olarak okur, sondaki yeni satırları kırpar.
    pub fn read_string(&self, p: impl AsRef<Path>) -> Result<String, ReadError> {
        let p = p.as_ref();
        let mut s = std::fs::read_to_string(self.full(p)).map_err(|e| Self::map_io(p, e))?;
        while s.ends_with('\n') || s.ends_with('\r') {
            s.pop();
        }
        Ok(s)
    }

    /// Dosyayı `u64` olarak okur.
    pub fn read_u64(&self, p: impl AsRef<Path>) -> Result<u64, ReadError> {
        let p = p.as_ref();
        let s = self.read_string(p)?;
        s.trim().parse::<u64>().map_err(|_| ReadError::Parse {
            path: p.to_path_buf(),
            value: s,
        })
    }

    /// Dizin girdilerini kök içermeyen sıralı mutlak yollar olarak döndürür.
    pub fn read_dir(&self, p: impl AsRef<Path>) -> Result<Vec<PathBuf>, ReadError> {
        let p = p.as_ref();
        let rd = std::fs::read_dir(self.full(p)).map_err(|e| Self::map_io(p, e))?;
        let mut out = Vec::new();
        for entry in rd {
            let entry = entry.map_err(|e| Self::map_io(p, e))?;
            out.push(p.join(entry.file_name()));
        }
        out.sort();
        Ok(out)
    }

    /// Sembolik bağın hedef son bileşenini okur; test fixture'ları için `<p>.name` yedeğine düşer.
    pub fn read_link_name(&self, p: impl AsRef<Path>) -> Result<String, ReadError> {
        let p = p.as_ref();
        match std::fs::read_link(self.full(p)) {
            Ok(target) => target
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .ok_or_else(|| ReadError::Parse {
                    path: p.to_path_buf(),
                    value: target.to_string_lossy().into_owned(),
                }),
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::InvalidInput) => {
                let mut name = p.as_os_str().to_os_string();
                name.push(".name");
                match self.read_string(PathBuf::from(name)) {
                    Ok(s) => Ok(s.trim().to_owned()),
                    Err(ReadError::NotFound(_)) => Err(ReadError::NotFound(p.to_path_buf())),
                    Err(other) => Err(other),
                }
            }
            Err(e) => Err(Self::map_io(p, e)),
        }
    }
}

/// Bilinen Intel Arc/Xe PCI aygıt kimlikleri: `(device_id, ad, bilinen_vram_mib)`.
/// Kaynak: `arctop/crates/arctop-core/src/pci_ids.rs`.
pub fn lookup_arc_pci(device_id: u16) -> Option<(&'static str, Option<u64>)> {
    static TABLE: &[(u16, &str, Option<u64>)] = &[
        // DG2 (Alchemist), masaüstü
        (0x56a0, "Intel Arc A770", Some(16384)),
        (0x56a1, "Intel Arc A750", Some(8192)),
        (0x56a2, "Intel Arc A580", Some(8192)),
        (0x56a5, "Intel Arc A380", Some(6144)),
        (0x56a6, "Intel Arc A310", Some(4096)),
        // DG2 (Alchemist), mobil
        (0x5690, "Intel Arc A770M", Some(16384)),
        (0x5691, "Intel Arc A730M", Some(12288)),
        (0x5692, "Intel Arc A550M", Some(8192)),
        (0x5693, "Intel Arc A370M", Some(4096)),
        (0x5694, "Intel Arc A350M", Some(4096)),
        // DG2 (Alchemist), profesyonel & E-serisi
        (0x56b1, "Intel Arc Pro A40/A50", Some(6144)),
        (0x56b3, "Intel Arc Pro A60", Some(12288)),
        (0x56be, "Intel Arc A750E", Some(8192)),
        (0x56bf, "Intel Arc A580E", Some(8192)),
        // Battlemage
        (0xe20b, "Intel Arc B580", Some(12288)),
        (0xe20c, "Intel Arc B570", Some(10240)),
        (0xe211, "Intel Arc Pro B60", Some(24576)),
        (0xe212, "Intel Arc Pro B50", Some(16384)),
    ];
    TABLE
        .iter()
        .find(|(id, _, _)| *id == device_id)
        .map(|(_, name, vram)| (*name, *vram))
}

/// `/sys/class/drm` altında Intel (`0x8086`) Arc/Xe GPU'ları keşfeder.
/// Kaynak: `arctop/crates/arctop-core/src/discover.rs`.
pub fn discover_arc_devices(fs: &SysFs) -> Result<Vec<ArcDevice>, ReadError> {
    let mut devices = Vec::new();
    for entry in fs.read_dir("/sys/class/drm")? {
        let Some(card_name) = entry.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        let Some(card) = parse_card_number(card_name) else {
            continue;
        };
        if let Some(dev) = probe_card(fs, card_name, card) {
            devices.push(dev);
        }
    }
    devices.sort_by_key(|d| d.card);
    Ok(devices)
}

fn parse_card_number(name: &str) -> Option<u32> {
    let digits = name.strip_prefix("card")?;
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        digits.parse().ok()
    } else {
        None
    }
}

fn probe_card(fs: &SysFs, card_name: &str, card: u32) -> Option<ArcDevice> {
    let base = format!("/sys/class/drm/{card_name}/device");
    if !matches!(
        fs.read_string(format!("{base}/vendor")).as_deref(),
        Ok("0x8086")
    ) {
        return None;
    }
    let raw_id = fs.read_string(format!("{base}/device")).ok()?;
    let device_id = u16::from_str_radix(raw_id.strip_prefix("0x").unwrap_or(&raw_id), 16).ok()?;
    let driver_str = fs.read_link_name(format!("{base}/driver")).ok()?;
    let driver = match driver_str.as_str() {
        "i915" => GpuDriver::I915,
        "xe" => GpuDriver::Xe,
        _ => return None,
    };
    let pci_slot = fs.read_link_name(&base).unwrap_or_default();
    let (name, known_vram_mib) = match lookup_arc_pci(device_id) {
        Some((n, vram)) => (n.to_owned(), vram),
        None => (format!("Intel GPU {device_id:#06x}"), None),
    };
    Some(ArcDevice {
        card,
        pci_slot,
        device_id,
        name,
        driver,
        known_vram_mib,
    })
}

/// Durumlu Intel Arc GPU örnekleyicisi (`energyK_input` Δ gücü için önceki örneği saklar).
#[derive(Debug)]
pub struct ArcMonitor {
    fs: SysFs,
    device: Option<ArcDevice>,
    hwmon_dir: Option<PathBuf>,
    power_input: Option<u32>,
    energy_input: Option<u32>,
    temp_input: Option<u32>,
    last_energy: Option<(Instant, u64)>,
    fallback_vram_mib: u64,
}

impl ArcMonitor {
    /// Gerçek sistem üzerinde ilk uygun Intel Arc GPU'yu bularak izleyici oluşturur.
    pub fn new(fallback_vram_mib: u64) -> Self {
        Self::with_sysfs(SysFs::real(), fallback_vram_mib)
    }

    /// Enjekte edilen `SysFs` kökü ile izleyici oluşturur (testler için).
    pub fn with_sysfs(fs: SysFs, fallback_vram_mib: u64) -> Self {
        let devices = discover_arc_devices(&fs).unwrap_or_default();
        // Bilinen ayrık Arc kartlarını (known_vram_mib.is_some()) önceliklendir
        let device = devices
            .iter()
            .find(|d| d.known_vram_mib.is_some())
            .or_else(|| devices.first())
            .cloned();

        let mut monitor = Self {
            fs,
            device,
            hwmon_dir: None,
            power_input: None,
            energy_input: None,
            temp_input: None,
            last_energy: None,
            fallback_vram_mib,
        };
        monitor.probe_hwmon();
        monitor
    }

    /// Keşfedilen aygıtı döndürür.
    pub fn device(&self) -> Option<&ArcDevice> {
        self.device.as_ref()
    }

    fn probe_hwmon(&mut self) {
        let Some(dev) = &self.device else {
            return;
        };
        let base = PathBuf::from(format!("/sys/class/drm/card{}/device/hwmon", dev.card));
        let Some(dir) = find_hwmon_dir(&self.fs, &base) else {
            return;
        };
        self.power_input = select_index(&scan_inputs(&self.fs, &dir, "power"), "card");
        self.energy_input = select_index(&scan_inputs(&self.fs, &dir, "energy"), "card");
        self.temp_input = select_index(&scan_inputs(&self.fs, &dir, "temp"), "pkg");
        self.hwmon_dir = Some(dir);
    }

    /// Yeni bir telemetri anlık görüntüsü okur.
    pub fn sample(&mut self) -> GpuSnapshot {
        self.sample_at(Instant::now())
    }

    /// Belirli bir zaman damgasıyla anlık görüntü okur (deterministik testler için).
    pub fn sample_at(&mut self, now: Instant) -> GpuSnapshot {
        let Some(dev) = self.device.clone() else {
            return GpuSnapshot {
                notes: vec!["Intel Arc/Xe GPU bulunamadı".to_owned()],
                ..GpuSnapshot::default()
            };
        };

        let mut snap = GpuSnapshot {
            device: Some(dev.clone()),
            ..GpuSnapshot::default()
        };

        // 1) Frekans (arctop source/freq.rs)
        snap.freq_act_mhz = read_freq_field(&self.fs, &dev, "act");
        snap.freq_cur_mhz = read_freq_field(&self.fs, &dev, "cur");
        snap.freq_min_mhz = read_freq_field(&self.fs, &dev, "min");
        snap.freq_max_mhz = read_freq_field(&self.fs, &dev, "max");

        // 2) hwmon: güç, limit, sıcaklık, fan (arctop source/hwmon.rs)
        if let Some(dir) = self.hwmon_dir.clone() {
            snap.power_w = match self.power_input {
                Some(k) => self
                    .fs
                    .read_u64(dir.join(format!("power{k}_input")))
                    .ok()
                    .map(|uw| uw as f32 / 1e6),
                None => self.sample_energy_power(&dir, now),
            };
            snap.power_limit_w = read_power_limit(&self.fs, &dir);
            snap.temp_c = self.temp_input.and_then(|k| {
                self.fs
                    .read_u64(dir.join(format!("temp{k}_input")))
                    .ok()
                    .map(|mc| mc as f32 / 1000.0)
            });
            snap.fan_rpm = self
                .fs
                .read_u64(dir.join("fan1_input"))
                .ok()
                .and_then(|v| u32::try_from(v).ok());
        } else {
            snap.notes.push("hwmon dizini bulunamadı".to_owned());
        }

        // 3) VRAM kullanımı: /proc/<pid>/fdinfo (arctop source/fdinfo.rs)
        snap.vram_used_bytes = scan_fdinfo_vram(&self.fs, &dev);
        let total_mib = dev.known_vram_mib.unwrap_or(self.fallback_vram_mib);
        snap.vram_total_bytes = Some(total_mib * 1024 * 1024);

        snap
    }

    fn sample_energy_power(&mut self, dir: &Path, now: Instant) -> Option<f32> {
        let k = self.energy_input?;
        let uj = match self.fs.read_u64(dir.join(format!("energy{k}_input"))) {
            Ok(v) => v,
            Err(_) => {
                self.last_energy = None;
                return None;
            }
        };
        let power = match self.last_energy {
            Some((prev_t, prev_uj)) if uj >= prev_uj => {
                now.checked_duration_since(prev_t).and_then(|dt| {
                    if dt.is_zero() {
                        None
                    } else {
                        Some(((uj - prev_uj) as f64 / 1e6 / dt.as_secs_f64()) as f32)
                    }
                })
            }
            _ => None,
        };
        self.last_energy = Some((now, uj));
        power
    }
}

fn read_freq_field(fs: &SysFs, dev: &ArcDevice, field: &str) -> Option<u32> {
    let path = match dev.driver {
        GpuDriver::I915 => format!("/sys/class/drm/card{}/gt_{field}_freq_mhz", dev.card),
        GpuDriver::Xe => format!(
            "/sys/class/drm/card{}/device/tile0/gt0/freq0/{field}_freq",
            dev.card
        ),
    };
    fs.read_u64(path).ok().and_then(|v| u32::try_from(v).ok())
}

fn find_hwmon_dir(fs: &SysFs, base: &Path) -> Option<PathBuf> {
    for entry in fs.read_dir(base).ok()? {
        if let Ok(name) = fs.read_string(entry.join("name"))
            && (name == "i915" || name == "xe")
        {
            return Some(entry);
        }
    }
    None
}

fn scan_inputs(fs: &SysFs, dir: &Path, prefix: &str) -> Vec<(u32, Option<String>)> {
    let mut out = Vec::new();
    for entry in fs.read_dir(dir).unwrap_or_default() {
        let Some(name) = entry.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        let Some(k) = name
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_suffix("_input"))
            .and_then(|k| k.parse::<u32>().ok())
        else {
            continue;
        };
        let label = fs.read_string(dir.join(format!("{prefix}{k}_label"))).ok();
        out.push((k, label));
    }
    out.sort();
    out
}

fn select_index(entries: &[(u32, Option<String>)], preferred_label: &str) -> Option<u32> {
    entries
        .iter()
        .filter(|(_, label)| label.as_deref() == Some(preferred_label))
        .map(|(k, _)| *k)
        .min()
        .or_else(|| entries.iter().map(|(k, _)| *k).min())
}

fn read_power_limit(fs: &SysFs, dir: &Path) -> Option<f32> {
    for file in ["power1_max", "power1_crit"] {
        if let Ok(uw) = fs.read_u64(dir.join(file))
            && uw > 0
        {
            return Some(uw as f32 / 1e6);
        }
    }
    None
}

/// `/proc/<pid>/fdinfo` dosyalarından `(drm-pdev, drm-client-id)` tekilleştirmesiyle
/// toplam yerleşik (resident) VRAM kullanımını okur.
/// Kaynak: `arctop/crates/arctop-core/src/source/fdinfo.rs`.
fn scan_fdinfo_vram(fs: &SysFs, dev: &ArcDevice) -> Option<u64> {
    let Ok(proc_entries) = fs.read_dir("/proc") else {
        return None;
    };
    let mut clients: HashMap<(String, u64), u64> = HashMap::new();
    let mut saw_any = false;

    for proc_dir in proc_entries {
        let Some(pid_name) = proc_dir.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if !pid_name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let fd_dir = proc_dir.join("fd");
        let Ok(fds) = fs.read_dir(&fd_dir) else {
            continue;
        };
        for fd_path in fds {
            let Some(fd_name) = fd_path.file_name().and_then(OsStr::to_str) else {
                continue;
            };
            // Yalnızca DRM düğümlerine işaret eden fd'leri oku (performans için)
            if let Ok(target) = std::fs::read_link(fs.full(&fd_path)) {
                let t = target.to_string_lossy();
                if !t.starts_with("/dev/dri/") {
                    continue;
                }
            }
            let fdinfo_path = proc_dir.join("fdinfo").join(fd_name);
            let Ok(text) = fs.read_string(&fdinfo_path) else {
                continue;
            };
            if let Some((pdev, client_id, resident)) = parse_fdinfo_vram(&text, dev.driver) {
                if !dev.pci_slot.is_empty() && !pdev.is_empty() && pdev != dev.pci_slot {
                    continue;
                }
                saw_any = true;
                clients
                    .entry((pdev, client_id))
                    .and_modify(|v| *v = (*v).max(resident))
                    .or_insert(resident);
            }
        }
    }

    if saw_any {
        Some(clients.values().copied().sum())
    } else {
        None
    }
}

/// Tek bir fdinfo metninden `(pdev, client_id, resident_bytes)` ayıklar.
pub fn parse_fdinfo_vram(text: &str, expected_driver: GpuDriver) -> Option<(String, u64, u64)> {
    let mut driver_ok = false;
    let mut client_id: Option<u64> = None;
    let mut pdev = String::new();
    let mut resident: Option<u64> = None;

    let vram_key = match expected_driver {
        GpuDriver::I915 => "drm-resident-local0",
        GpuDriver::Xe => "drm-resident-vram0",
    };

    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        match k {
            "drm-driver" => {
                if v == expected_driver.as_str() {
                    driver_ok = true;
                } else {
                    return None;
                }
            }
            "drm-client-id" => client_id = v.parse().ok(),
            "drm-pdev" => pdev = v.to_owned(),
            key if key == vram_key => resident = parse_mem_value(v),
            _ => {}
        }
    }

    if !driver_ok {
        return None;
    }
    Some((pdev, client_id?, resident?))
}

fn parse_mem_value(v: &str) -> Option<u64> {
    let v = v.trim();
    let (num, unit) = match v.split_once(char::is_whitespace) {
        Some((n, u)) => (n, u.trim()),
        None => (v, ""),
    };
    let n: u64 = num.parse().ok()?;
    let shift = match unit {
        "" => 0,
        "KiB" => 10,
        "MiB" => 20,
        "GiB" => 30,
        _ => return None,
    };
    n.checked_mul(1u64 << shift)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn write(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel.trim_start_matches('/'));
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).expect("mkdir");
        }
        std::fs::write(p, content).expect("write");
    }

    #[test]
    fn sentetik_a750_sysfs_okuma_ve_enerji_gucu() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let r = tmp.path();

        // DRM kart keşfi
        write(r, "/sys/class/drm/card1/device/vendor", "0x8086\n");
        write(r, "/sys/class/drm/card1/device/device", "0x56a1\n");
        write(r, "/sys/class/drm/card1/device/driver.name", "i915\n");
        write(r, "/sys/class/drm/card1/device.name", "0000:03:00.0\n");

        // Frekans
        write(r, "/sys/class/drm/card1/gt_act_freq_mhz", "2100\n");
        write(r, "/sys/class/drm/card1/gt_cur_freq_mhz", "2150\n");
        write(r, "/sys/class/drm/card1/gt_min_freq_mhz", "300\n");
        write(r, "/sys/class/drm/card1/gt_max_freq_mhz", "2400\n");

        // hwmon (enerji sayacı + limit + sıcaklık + fan)
        let hw = "/sys/class/drm/card1/device/hwmon/hwmon2";
        write(r, &format!("{hw}/name"), "i915\n");
        write(r, &format!("{hw}/energy1_input"), "100000000\n");
        write(r, &format!("{hw}/energy1_label"), "card\n");
        write(r, &format!("{hw}/power1_max"), "190000000\n");
        write(r, &format!("{hw}/temp1_input"), "62000\n");
        write(r, &format!("{hw}/temp1_label"), "pkg\n");
        write(r, &format!("{hw}/fan1_input"), "1450\n");

        // fdinfo (aynı client-id iki PID'de paylaşılsın -> tekilleştirilmeli)
        write(r, "/proc/100/fd/3", "");
        write(
            r,
            "/proc/100/fdinfo/3",
            "drm-driver:\ti915\ndrm-client-id:\t42\ndrm-pdev:\t0000:03:00.0\ndrm-resident-local0:\t1024 MiB\n",
        );
        write(r, "/proc/101/fd/4", "");
        write(
            r,
            "/proc/101/fdinfo/4",
            "drm-driver:\ti915\ndrm-client-id:\t42\ndrm-pdev:\t0000:03:00.0\ndrm-resident-local0:\t1024 MiB\n",
        );

        let mut mon = ArcMonitor::with_sysfs(SysFs::with_root(r), 8192);
        let dev = mon.device().expect("Arc A750 bulunmalı");
        assert_eq!(dev.name, "Intel Arc A750");
        assert_eq!(dev.driver, GpuDriver::I915);

        let t0 = Instant::now();
        let s0 = mon.sample_at(t0);
        assert_eq!(s0.freq_act_mhz, Some(2100));
        assert_eq!(s0.power_w, None); // İlk örnekte enerji Δ yok
        assert_eq!(s0.power_limit_w, Some(190.0));
        assert_eq!(s0.temp_c, Some(62.0));
        assert_eq!(s0.fan_rpm, Some(1450));
        assert_eq!(s0.vram_used_bytes, Some(1024 * 1024 * 1024)); // Tekilleştirilmiş 1 GiB

        // 1 saniye sonra +75 J = 75 W
        write(r, &format!("{hw}/energy1_input"), "175000000\n");
        let s1 = mon.sample_at(t0 + Duration::from_secs(1));
        let w = s1.power_w.expect("ikinci örnekte güç hesaplanmalı");
        assert!((w - 75.0).abs() < 0.1, "beklenen ~75W, gelen {w}");
    }

    #[test]
    fn fdinfo_vram_ayristirma_i915_ve_xe() {
        let i915 = "drm-driver:\ti915\ndrm-client-id:\t7\ndrm-pdev:\t0000:03:00.0\ndrm-resident-local0:\t512 MiB\n";
        assert_eq!(
            parse_fdinfo_vram(i915, GpuDriver::I915),
            Some(("0000:03:00.0".into(), 7, 512 * 1024 * 1024))
        );
        let xe = "drm-driver:\txe\ndrm-client-id:\t9\ndrm-pdev:\t0000:03:00.0\ndrm-resident-vram0:\t2 GiB\n";
        assert_eq!(
            parse_fdinfo_vram(xe, GpuDriver::Xe),
            Some(("0000:03:00.0".into(), 9, 2 * 1024 * 1024 * 1024))
        );
    }
}
