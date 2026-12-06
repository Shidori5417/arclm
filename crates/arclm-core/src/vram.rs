//! Intel Arc 8 GB VRAM (veya yapılandırılan kapasite) katman offload tahmini.
//!
//! Bir GGUF modelinin ağırlık boyutları, bağlam uzunluğu (KV önbelleği) ve
//! Vulkan/SYCL hesaplama tamponu dikkate alınarak kaç katmanın VRAM'e
//! sığacağını hesaplar.

use serde::{Deserialize, Serialize};

use crate::gguf::GgufMetadata;

/// KV önbellek veri tipi (bayt/eleman).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum KvCacheType {
    /// 16-bit kayan nokta (llama.cpp varsayılanı, 2 bayt/eleman).
    #[default]
    F16,
    /// 8-bit kuantize KV önbellek (~1.06 bayt/eleman).
    Q8_0,
    /// 4-bit kuantize KV önbellek (~0.56 bayt/eleman).
    Q4_0,
}

impl KvCacheType {
    /// Eleman başına ortalama bayt tüketimi.
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4_0 => 18.0 / 32.0,
        }
    }

    /// Okunabilir ad.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

/// VRAM tahmini girdi parametreleri.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct VramBudget {
    /// Toplam GPU VRAM (MiB). Intel Arc A750 için varsayılan 8192 MiB.
    pub total_mib: u64,
    /// Masaüstü / kompozitör / sürücü emniyet payı (MiB).
    pub reserve_mib: u64,
    /// Hedef bağlam uzunluğu (`--ctx-size`).
    pub ctx_size: u32,
    /// KV önbellek tipi.
    pub kv_type: KvCacheType,
}

impl Default for VramBudget {
    fn default() -> Self {
        Self {
            total_mib: 8192,
            reserve_mib: 512,
            ctx_size: 4096,
            kv_type: KvCacheType::F16,
        }
    }
}

/// Modelin VRAM'e sığma durumu.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FitStatus {
    /// Tüm katmanlar + çıkış başlığı VRAM'e sığıyor.
    FullOffload,
    /// Katmanların bir kısmı VRAM'de, kalanı CPU'da çalışır.
    PartialOffload,
    /// Tek bir katman bile emniyet payı içinde VRAM'e sığmıyor.
    CpuOnly,
}

impl FitStatus {
    /// Türkçe kısa durum etiketi.
    pub fn label(self) -> &'static str {
        match self {
            Self::FullOffload => "Tam Offload",
            Self::PartialOffload => "Kısmi Offload",
            Self::CpuOnly => "Yalnızca CPU",
        }
    }
}

/// VRAM offload tahmin sonucu.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VramEstimate {
    /// Kullanılabilir VRAM bütçesi (MiB).
    pub budget_mib: u64,
    /// Toplam model katman sayısı (`block_count`).
    pub total_layers: u32,
    /// Önerilen `--n-gpu-layers` (`0..=total_layers` veya tam offload için `total_layers` / `99`).
    pub recommended_ngl: u32,
    /// Sığma durumu.
    pub status: FitStatus,
    /// Katman başına ağırlık + KV önbellek maliyeti (MiB).
    pub per_layer_mib: f64,
    /// Önerilen `ngl` ile tahmini ağırlık VRAM kullanımı (MiB).
    pub weights_vram_mib: f64,
    /// Önerilen `ngl` ile tahmini KV önbellek VRAM kullanımı (MiB).
    pub kv_cache_vram_mib: f64,
    /// Vulkan/SYCL hesaplama tamponu + sabit ek yük tahmini (MiB).
    pub compute_overhead_mib: f64,
    /// Toplam tahmini VRAM kullanımı (MiB).
    pub estimated_used_mib: f64,
    /// Kullanılan etkili bağlam boyutu.
    pub effective_ctx: u32,
}

/// Bir GGUF modeli için VRAM offload katman tahmini yapar.
pub fn estimate_vram_offload(meta: &GgufMetadata, budget: VramBudget) -> VramEstimate {
    const MIB: f64 = 1024.0 * 1024.0;

    let usable_mib = budget.total_mib.saturating_sub(budget.reserve_mib);
    let total_layers = meta.block_count.unwrap_or(0);

    // Etkili bağlam: modelin eğitim bağlamını aşmıyorsa istenen ctx, yoksa modelin ctx'i
    let effective_ctx = match meta.context_length {
        Some(model_ctx) if model_ctx > 0 && budget.ctx_size > model_ctx => model_ctx,
        _ => budget.ctx_size.max(512),
    };

    if total_layers == 0 {
        // Katman bilgisi yoksa (ör. yalnızca sözlük GGUF'u) dosya boyutuna göre kaba kontrol
        let size_mib = meta.file_size_bytes as f64 / MIB;
        let overhead = 128.0;
        let fits = size_mib + overhead <= usable_mib as f64;
        return VramEstimate {
            budget_mib: usable_mib,
            total_layers: 0,
            recommended_ngl: 0,
            status: if fits {
                FitStatus::FullOffload
            } else {
                FitStatus::CpuOnly
            },
            per_layer_mib: 0.0,
            weights_vram_mib: if fits { size_mib } else { 0.0 },
            kv_cache_vram_mib: 0.0,
            compute_overhead_mib: if fits { overhead } else { 0.0 },
            estimated_used_mib: if fits { size_mib + overhead } else { 0.0 },
            effective_ctx,
        };
    }

    // Katman başına ağırlık (MiB): tensör başlıklarından kesin değer varsa onu, yoksa dosya boyutundan tahmin
    let layer_weight_mib = match meta.per_layer_bytes {
        Some(b) if b > 0 => b as f64 / MIB,
        _ => {
            // Dosya boyutunun ~%90'ı transformer bloklarına dağılır
            (meta.file_size_bytes as f64 * 0.90) / f64::from(total_layers) / MIB
        }
    };

    // Çıkış başlığı (output.weight) tam offload'da GPU'ya taşınır (~non_layer / 2)
    let output_head_mib = match meta.non_layer_bytes {
        Some(b) if b > 0 => (b as f64 * 0.5) / MIB,
        _ => (meta.file_size_bytes as f64 * 0.05) / MIB,
    };

    // Katman başına KV önbellek boyutu:
    // n_ctx * n_head_kv * (key_dim + value_dim) * bytes_per_element
    let kv_heads = f64::from(meta.effective_head_count_kv());
    let k_dim = f64::from(meta.effective_key_dim());
    let v_dim = f64::from(meta.effective_value_dim());
    let layer_kv_mib = (f64::from(effective_ctx)
        * kv_heads
        * (k_dim + v_dim)
        * budget.kv_type.bytes_per_element())
        / MIB;

    // Vulkan/SYCL hesaplama tamponu: bağlam ve gömme boyutuna bağlı (200..650 MiB arası)
    let emb = f64::from(meta.embedding_length.unwrap_or(4096));
    let compute_overhead_mib =
        (192.0 + (emb / 4096.0) * 96.0 + (f64::from(effective_ctx) / 4096.0) * 64.0)
            .clamp(192.0, 768.0);

    let per_layer_mib = layer_weight_mib + layer_kv_mib;
    let usable_f = usable_mib as f64;

    if per_layer_mib <= 0.0 || usable_f <= compute_overhead_mib {
        return VramEstimate {
            budget_mib: usable_mib,
            total_layers,
            recommended_ngl: 0,
            status: FitStatus::CpuOnly,
            per_layer_mib,
            weights_vram_mib: 0.0,
            kv_cache_vram_mib: 0.0,
            compute_overhead_mib: 0.0,
            estimated_used_mib: 0.0,
            effective_ctx,
        };
    }

    // Önce tüm katmanlar + çıkış başlığı sığıyor mu kontrol et
    let full_weights_mib = layer_weight_mib * f64::from(total_layers) + output_head_mib;
    let full_kv_mib = layer_kv_mib * f64::from(total_layers);
    let full_total_mib = full_weights_mib + full_kv_mib + compute_overhead_mib;

    if full_total_mib <= usable_f {
        return VramEstimate {
            budget_mib: usable_mib,
            total_layers,
            recommended_ngl: total_layers,
            status: FitStatus::FullOffload,
            per_layer_mib,
            weights_vram_mib: full_weights_mib,
            kv_cache_vram_mib: full_kv_mib,
            compute_overhead_mib,
            estimated_used_mib: full_total_mib,
            effective_ctx,
        };
    }

    // Kısmi offload: kullanılabilir alandan hesaplama tamponunu düş, katman başına böl
    let remaining_for_layers = (usable_f - compute_overhead_mib).max(0.0);
    let fit_layers = (remaining_for_layers / per_layer_mib).floor() as u32;
    let recommended_ngl = fit_layers.min(total_layers);

    if recommended_ngl == 0 {
        VramEstimate {
            budget_mib: usable_mib,
            total_layers,
            recommended_ngl: 0,
            status: FitStatus::CpuOnly,
            per_layer_mib,
            weights_vram_mib: 0.0,
            kv_cache_vram_mib: 0.0,
            compute_overhead_mib: 0.0,
            estimated_used_mib: 0.0,
            effective_ctx,
        }
    } else {
        let weights_vram_mib = layer_weight_mib * f64::from(recommended_ngl);
        let kv_cache_vram_mib = layer_kv_mib * f64::from(recommended_ngl);
        let estimated_used_mib = weights_vram_mib + kv_cache_vram_mib + compute_overhead_mib;
        let status = if recommended_ngl >= total_layers {
            FitStatus::FullOffload
        } else {
            FitStatus::PartialOffload
        };
        VramEstimate {
            budget_mib: usable_mib,
            total_layers,
            recommended_ngl,
            status,
            per_layer_mib,
            weights_vram_mib,
            kv_cache_vram_mib,
            compute_overhead_mib,
            estimated_used_mib,
            effective_ctx,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn sample_meta(
        layers: u32,
        per_layer_mib: u64,
        non_layer_mib: u64,
        heads: u32,
        heads_kv: u32,
        emb: u32,
        ctx: u32,
    ) -> GgufMetadata {
        let per_layer_bytes = per_layer_mib * 1024 * 1024;
        let non_layer_bytes = non_layer_mib * 1024 * 1024;
        let file_size = per_layer_bytes * u64::from(layers) + non_layer_bytes;
        GgufMetadata {
            path: PathBuf::from("test.gguf"),
            file_size_bytes: file_size,
            version: 3,
            tensor_count: u64::from(layers) * 9,
            metadata_kv_count: 20,
            name: "TestModel".into(),
            architecture: "llama".into(),
            size_label: Some("8B".into()),
            file_type_id: Some(15),
            quantization: "Q4_K_M".into(),
            block_count: Some(layers),
            context_length: Some(ctx),
            embedding_length: Some(emb),
            head_count: Some(heads),
            head_count_kv: Some(heads_kv),
            key_length: None,
            value_length: None,
            feed_forward_length: Some(emb * 3),
            vocab_size: Some(128256),
            parameter_count: 8_000_000_000,
            per_layer_bytes: Some(per_layer_bytes),
            non_layer_bytes: Some(non_layer_bytes),
            total_tensor_bytes: file_size,
        }
    }

    #[test]
    fn kucuk_8b_q4_model_arc_a750_tam_offload() {
        // ~4.7 GiB 8B Q4_K_M model: 32 katman x 135 MiB = 4320 MiB + ~400 MiB çıkış/emb
        let meta = sample_meta(32, 135, 400, 32, 8, 4096, 8192);
        let est = estimate_vram_offload(&meta, VramBudget::default());
        assert_eq!(est.status, FitStatus::FullOffload);
        assert_eq!(est.recommended_ngl, 32);
        assert!(est.estimated_used_mib <= est.budget_mib as f64);
    }

    #[test]
    fn buyuk_14b_q4_model_kismi_offload() {
        // ~9.0 GiB 14B Q4_K_M model: 40 katman x 215 MiB = 8600 MiB
        let meta = sample_meta(40, 215, 600, 40, 8, 5120, 32768);
        let est = estimate_vram_offload(&meta, VramBudget::default());
        assert_eq!(est.status, FitStatus::PartialOffload);
        assert!(est.recommended_ngl > 20 && est.recommended_ngl < 40);
        assert!(est.estimated_used_mib <= est.budget_mib as f64);
    }

    #[test]
    fn devasa_model_cpu_only_veya_az_katman() {
        // 80 katman x 9000 MiB/katman: tek katman bile 8 GB VRAM'e sığmaz
        let meta = sample_meta(80, 9000, 1024, 64, 8, 8192, 8192);
        let est = estimate_vram_offload(&meta, VramBudget::default());
        assert_eq!(est.status, FitStatus::CpuOnly);
        assert_eq!(est.recommended_ngl, 0);
    }

    #[test]
    fn yuksek_baglam_kv_maliyetini_artirir() {
        let meta = sample_meta(32, 180, 400, 32, 8, 4096, 65536);
        let est_4k = estimate_vram_offload(
            &meta,
            VramBudget {
                ctx_size: 4096,
                ..VramBudget::default()
            },
        );
        let est_32k = estimate_vram_offload(
            &meta,
            VramBudget {
                ctx_size: 32768,
                ..VramBudget::default()
            },
        );
        assert!(est_32k.per_layer_mib > est_4k.per_layer_mib);
        assert!(est_32k.recommended_ngl <= est_4k.recommended_ngl);
    }

    #[test]
    fn q8_kv_cache_f16_dan_az_yer_kaplar() {
        let meta = sample_meta(32, 135, 400, 32, 8, 4096, 16384);
        let f16 = estimate_vram_offload(
            &meta,
            VramBudget {
                ctx_size: 8192,
                kv_type: KvCacheType::F16,
                ..VramBudget::default()
            },
        );
        let q8 = estimate_vram_offload(
            &meta,
            VramBudget {
                ctx_size: 8192,
                kv_type: KvCacheType::Q8_0,
                ..VramBudget::default()
            },
        );
        assert!(q8.kv_cache_vram_mib < f16.kv_cache_vram_mib);
    }
}
