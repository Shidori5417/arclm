//! Saf Rust GGUF (v2 / v3) başlık, üstveri ve tensör bilgisi ayrıştırıcısı.
//!
//! Dosyanın ağırlık (tensor data) gövdesini okumadan yalnızca başlık, üstveri
//! anahtar-değer çiftleri ve tensör tanımlayıcılarını akışlı olarak okur; bu
//! sayede çok GB'lık modeller birkaç milisaniye içinde çözümlenir.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// GGUF dosya başlangıç imzası.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Güvenlik sınırı: tek bir üstveri dizgesinin en fazla uzunluğu (16 MiB).
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;

/// Güvenlik sınırı: tek bir tensörün en fazla boyut sayısı.
const MAX_TENSOR_DIMS: u32 = 8;

/// GGUF dosyası hakkında ayrıştırılmış özet üstveri.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GgufMetadata {
    /// GGUF dosya yolu.
    pub path: PathBuf,
    /// Dosya boyutu (bayt).
    pub file_size_bytes: u64,
    /// GGUF biçim sürümü (2 veya 3).
    pub version: u32,
    /// Dosyadaki tensör sayısı.
    pub tensor_count: u64,
    /// Üstveri anahtar-değer çifti sayısı.
    pub metadata_kv_count: u64,
    /// `general.name` (yoksa dosya kök adı).
    pub name: String,
    /// `general.architecture` (örn. `llama`, `qwen2`, `gemma2`, `mistral`).
    pub architecture: String,
    /// `general.size_label` (varsa; örn. `8B`, `3.2B`).
    pub size_label: Option<String>,
    /// `general.file_type` sayısal kodu.
    pub file_type_id: Option<u32>,
    /// Kuantizasyon adı (örn. `Q4_K_M`, `Q8_0`, `F16`).
    pub quantization: String,
    /// Katman sayısı (`<arch>.block_count`).
    pub block_count: Option<u32>,
    /// Eğitim bağlam uzunluğu (`<arch>.context_length`).
    pub context_length: Option<u32>,
    /// Gömme boyutu (`<arch>.embedding_length`).
    pub embedding_length: Option<u32>,
    /// Dikkat başlığı sayısı (`<arch>.attention.head_count`).
    pub head_count: Option<u32>,
    /// KV dikkat başlığı sayısı (`<arch>.attention.head_count_kv`).
    pub head_count_kv: Option<u32>,
    /// Anahtar başlık boyutu (`<arch>.attention.key_length`).
    pub key_length: Option<u32>,
    /// Değer başlık boyutu (`<arch>.attention.value_length`).
    pub value_length: Option<u32>,
    /// FFN gizli boyutu (`<arch>.feed_forward_length`).
    pub feed_forward_length: Option<u32>,
    /// Sözlük boyutu (vocab size).
    pub vocab_size: Option<u32>,
    /// Tensör boyutlarından hesaplanan toplam parametre sayısı.
    pub parameter_count: u64,
    /// Katman başına ortalama ağırlık boyutu (bayt; `blk.*` tensörlerinden).
    pub per_layer_bytes: Option<u64>,
    /// Katman dışı ağırlık boyutu (gömme + çıkış katmanı, bayt).
    pub non_layer_bytes: Option<u64>,
    /// Çıkış katmanı ağırlık boyutu (`output.weight` ve varsa bias/norm, bayt; bağlı/tied modellerde `None`).
    #[serde(default)]
    pub output_weight_bytes: Option<u64>,
    /// Giriş gömme katmanı boyutu (`token_embd.weight`, bayt; llama.cpp'de giriş CPU'da kalır,
    /// ancak `output.weight` yoksa tied çıkış olarak GPU'ya kopyalanır).
    #[serde(default)]
    pub token_embd_bytes: Option<u64>,
    /// Tensör verilerinin toplam tahmini boyutu (bayt).
    pub total_tensor_bytes: u64,
}

impl GgufMetadata {
    /// Okunabilir parametre sayısı biçimi (örn. `8.03B`, `1.52B`, `494M`).
    pub fn human_params(&self) -> String {
        if self.parameter_count == 0 {
            return self
                .size_label
                .clone()
                .unwrap_or_else(|| "bilinmiyor".to_owned());
        }
        format_params(self.parameter_count)
    }

    /// Okunabilir dosya boyutu (örn. `4.68 GiB`).
    pub fn human_size(&self) -> String {
        format_bytes(self.file_size_bytes)
    }

    /// KV başlık başına anahtar boyutu (`key_length`, yoksa `embedding_length / head_count`).
    pub fn effective_key_dim(&self) -> u32 {
        if let Some(kl) = self.key_length
            && kl > 0
        {
            return kl;
        }
        match (self.embedding_length, self.head_count) {
            (Some(emb), Some(h)) if h > 0 => emb / h,
            _ => 128,
        }
    }

    /// KV başlık başına değer boyutu (`value_length`, yoksa `effective_key_dim`).
    pub fn effective_value_dim(&self) -> u32 {
        if let Some(vl) = self.value_length
            && vl > 0
        {
            return vl;
        }
        self.effective_key_dim()
    }

    /// Etkili KV başlık sayısı (`head_count_kv`, yoksa `head_count`).
    pub fn effective_head_count_kv(&self) -> u32 {
        self.head_count_kv
            .or(self.head_count)
            .filter(|&v| v > 0)
            .unwrap_or(8)
    }

    /// Çıkış katmanının GPU'ya aktarılacak bayt boyutu.
    ///
    /// Ayrı `output.weight` varsa onun boyutunu, yoksa (tied embedding)
    /// `llama.cpp`'nin `TENSOR_DUPLICATED` ile çıkış katmanına kopyaladığı
    /// `token_embd.weight` boyutunu döndürür.
    pub fn effective_output_bytes(&self) -> Option<u64> {
        self.output_weight_bytes
            .filter(|&b| b > 0)
            .or_else(|| self.token_embd_bytes.filter(|&b| b > 0))
    }
}

/// Bir GGUF dosyasını diskten okuyup üstverisini ayrıştırır.
pub fn parse_gguf_file(path: &Path) -> Result<GgufMetadata> {
    let file = File::open(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_size_bytes = file
        .metadata()
        .map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    let mut reader = BufReader::new(file);
    parse_gguf_reader(&mut reader, path, file_size_bytes)
}

/// Herhangi bir `Read + Seek` kaynağından GGUF başlık, üstveri ve tensör bilgilerini okur.
pub fn parse_gguf_reader<R: Read + Seek>(
    reader: &mut R,
    path: &Path,
    file_size_bytes: u64,
) -> Result<GgufMetadata> {
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| gguf_err(path, format!("imza okunamadı: {e}")))?;
    if &magic != GGUF_MAGIC {
        return Err(gguf_err(path, "geçersiz GGUF imzası (GGUF bekleniyordu)"));
    }

    let version = read_u32(reader, path)?;
    if !(2..=3).contains(&version) {
        return Err(gguf_err(
            path,
            format!("desteklenmeyen GGUF sürümü: {version} (yalnızca v2 ve v3 desteklenir)"),
        ));
    }

    let tensor_count = read_u64(reader, path)?;
    let metadata_kv_count = read_u64(reader, path)?;

    let mut kv: HashMap<String, ScalarValue> = HashMap::new();
    let mut tokenizer_tokens_len: Option<u32> = None;

    for _ in 0..metadata_kv_count {
        let key = read_string(reader, path)?;
        let value_type = read_u32(reader, path)?;
        if value_type == 9 {
            // Dizi: büyük tokenizer dizilerini belleğe almadan atla.
            let arr_len = skip_array(reader, path)?;
            if key == "tokenizer.ggml.tokens" {
                tokenizer_tokens_len = u32::try_from(arr_len).ok();
            }
        } else {
            let val = read_scalar(reader, value_type, path)?;
            if is_interesting_key(&key) {
                kv.insert(key, val);
            }
        }
    }

    let architecture =
        kv_string(&kv, "general.architecture").unwrap_or_else(|| "bilinmiyor".into());
    let fallback_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_owned();
    let name = kv_string(&kv, "general.name").unwrap_or(fallback_name);
    let size_label = kv_string(&kv, "general.size_label");
    let file_type_id = kv_u32(&kv, "general.file_type");

    let arch_key = |suffix: &str| format!("{architecture}.{suffix}");
    let block_count = kv_u32(&kv, &arch_key("block_count"));
    let context_length = kv_u32(&kv, &arch_key("context_length"));
    let embedding_length = kv_u32(&kv, &arch_key("embedding_length"));
    let head_count = kv_u32(&kv, &arch_key("attention.head_count"));
    let head_count_kv = kv_u32(&kv, &arch_key("attention.head_count_kv"));
    let key_length = kv_u32(&kv, &arch_key("attention.key_length"));
    let value_length = kv_u32(&kv, &arch_key("attention.value_length"));
    let feed_forward_length = kv_u32(&kv, &arch_key("feed_forward_length"));
    let vocab_size = kv_u32(&kv, &arch_key("vocab_size")).or(tokenizer_tokens_len);

    // Tensör başlıklarını okuyarak kesin parametre sayısı ve katman başı bayt hesabını çıkar.
    let mut parameter_count: u64 = 0;
    let mut total_tensor_bytes: u64 = 0;
    let mut layer_bytes_map: HashMap<u32, u64> = HashMap::new();
    let mut non_layer_bytes_acc: u64 = 0;
    let mut has_output_weight = false;
    let mut output_weight_acc: u64 = 0;
    let mut output_norm_acc: u64 = 0;
    let mut has_token_embd = false;
    let mut token_embd_acc: u64 = 0;
    let mut quant_byte_counts: HashMap<u32, u64> = HashMap::new();

    for _ in 0..tensor_count {
        let t_name = read_string(reader, path)?;
        let n_dims = read_u32(reader, path)?;
        if n_dims > MAX_TENSOR_DIMS {
            return Err(gguf_err(
                path,
                format!("tensör boyutu aşırı büyük ({t_name}: {n_dims})"),
            ));
        }
        let mut elems: u64 = if n_dims == 0 { 0 } else { 1 };
        for _ in 0..n_dims {
            let d = read_u64(reader, path)?;
            elems = elems.saturating_mul(d);
        }
        let ggml_type = read_u32(reader, path)?;
        let _offset = read_u64(reader, path)?;

        parameter_count = parameter_count.saturating_add(elems);
        let t_bytes = ggml_tensor_bytes(elems, ggml_type);
        total_tensor_bytes = total_tensor_bytes.saturating_add(t_bytes);

        if let Some(layer_idx) = extract_layer_index(&t_name) {
            *layer_bytes_map.entry(layer_idx).or_insert(0) += t_bytes;
            *quant_byte_counts.entry(ggml_type).or_insert(0) += t_bytes;
        } else {
            non_layer_bytes_acc = non_layer_bytes_acc.saturating_add(t_bytes);
            match t_name.as_str() {
                "output.weight" => {
                    has_output_weight = true;
                    output_weight_acc = output_weight_acc.saturating_add(t_bytes);
                }
                "output.bias" => {
                    output_weight_acc = output_weight_acc.saturating_add(t_bytes);
                }
                "output_norm.weight" | "output_norm.bias" => {
                    output_norm_acc = output_norm_acc.saturating_add(t_bytes);
                }
                "token_embd.weight" => {
                    has_token_embd = true;
                    token_embd_acc = token_embd_acc.saturating_add(t_bytes);
                }
                _ => {}
            }
            if quant_byte_counts.is_empty() {
                *quant_byte_counts.entry(ggml_type).or_insert(0) += t_bytes;
            }
        }
    }

    let per_layer_bytes = if !layer_bytes_map.is_empty() {
        let total_layers_bytes: u64 = layer_bytes_map.values().copied().sum();
        Some(total_layers_bytes / layer_bytes_map.len() as u64)
    } else {
        None
    };

    let non_layer_bytes = if total_tensor_bytes > 0 {
        Some(non_layer_bytes_acc)
    } else {
        None
    };
    let output_weight_bytes = if has_output_weight {
        Some(output_weight_acc.saturating_add(output_norm_acc))
    } else {
        None
    };
    let token_embd_bytes = if has_token_embd {
        Some(token_embd_acc)
    } else {
        None
    };

    let quantization = file_type_id
        .and_then(file_type_name)
        .map(str::to_owned)
        .or_else(|| {
            quant_byte_counts
                .into_iter()
                .max_by_key(|(_, bytes)| *bytes)
                .and_then(|(ty, _)| ggml_type_name(ty).map(str::to_owned))
        })
        .or_else(|| infer_quant_from_filename(path))
        .unwrap_or_else(|| "bilinmiyor".to_owned());

    // Eğer block_count üstveride yoksa tensör adlarındaki blk.N sayısından çıkar.
    let block_count = block_count.or(if !layer_bytes_map.is_empty() {
        Some(layer_bytes_map.len() as u32)
    } else {
        None
    });

    Ok(GgufMetadata {
        path: path.to_path_buf(),
        file_size_bytes,
        version,
        tensor_count,
        metadata_kv_count,
        name,
        architecture,
        size_label,
        file_type_id,
        quantization,
        block_count,
        context_length,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        value_length,
        feed_forward_length,
        vocab_size,
        parameter_count,
        per_layer_bytes,
        non_layer_bytes,
        output_weight_bytes,
        token_embd_bytes,
        total_tensor_bytes,
    })
}

/// Yalnızca ilgilendiğimiz anahtarları bellekte tutar.
fn is_interesting_key(key: &str) -> bool {
    key.starts_with("general.")
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".attention.key_length")
        || key.ends_with(".attention.value_length")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".vocab_size")
}

/// `blk.12.attn_q.weight` biçimindeki tensör adından katman indeksini (`12`) çıkarır.
fn extract_layer_index(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let idx_str = rest.split('.').next()?;
    idx_str.parse().ok()
}

#[derive(Debug, Clone)]
enum ScalarValue {
    Uint(u64),
    Int(i64),
    Other,
    Str(String),
}

fn kv_string(map: &HashMap<String, ScalarValue>, key: &str) -> Option<String> {
    match map.get(key) {
        Some(ScalarValue::Str(s)) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    }
}

fn kv_u32(map: &HashMap<String, ScalarValue>, key: &str) -> Option<u32> {
    match map.get(key) {
        Some(ScalarValue::Uint(v)) => u32::try_from(*v).ok(),
        Some(ScalarValue::Int(v)) if *v >= 0 => u32::try_from(*v).ok(),
        _ => None,
    }
}

fn gguf_err(path: &Path, reason: impl Into<String>) -> Error {
    Error::Gguf {
        path: path.to_path_buf(),
        reason: reason.into(),
    }
}

fn read_u8<R: Read>(r: &mut R, path: &Path) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)
        .map_err(|e| gguf_err(path, format!("u8 okunamadı: {e}")))?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R, path: &Path) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)
        .map_err(|e| gguf_err(path, format!("u16 okunamadı: {e}")))?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R, path: &Path) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| gguf_err(path, format!("u32 okunamadı: {e}")))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R, path: &Path) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| gguf_err(path, format!("u64 okunamadı: {e}")))?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R, path: &Path) -> Result<String> {
    let len = read_u64(r, path)?;
    if len > MAX_STRING_LEN {
        return Err(gguf_err(path, format!("dize uzunluğu aşırı büyük: {len}")));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)
        .map_err(|e| gguf_err(path, format!("dize okunamadı: {e}")))?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn skip_string<R: Read + Seek>(r: &mut R, path: &Path) -> Result<()> {
    let len = read_u64(r, path)?;
    if len > MAX_STRING_LEN {
        return Err(gguf_err(path, format!("dize uzunluğu aşırı büyük: {len}")));
    }
    skip_bytes(r, len, path)
}

fn skip_bytes<R: Seek>(r: &mut R, n: u64, path: &Path) -> Result<()> {
    let offset = i64::try_from(n).map_err(|_| gguf_err(path, "atlama boyutu taştı"))?;
    r.seek(SeekFrom::Current(offset))
        .map_err(|e| gguf_err(path, format!("akış ilerletilemedi: {e}")))?;
    Ok(())
}

fn read_scalar<R: Read>(r: &mut R, ty: u32, path: &Path) -> Result<ScalarValue> {
    match ty {
        0 => Ok(ScalarValue::Uint(u64::from(read_u8(r, path)?))),
        1 => Ok(ScalarValue::Int(i64::from(read_u8(r, path)? as i8))),
        2 => Ok(ScalarValue::Uint(u64::from(read_u16(r, path)?))),
        3 => Ok(ScalarValue::Int(i64::from(read_u16(r, path)? as i16))),
        4 => Ok(ScalarValue::Uint(u64::from(read_u32(r, path)?))),
        5 => Ok(ScalarValue::Int(i64::from(read_u32(r, path)? as i32))),
        6 => {
            let _ = read_u32(r, path)?;
            Ok(ScalarValue::Other)
        }
        7 => {
            let _ = read_u8(r, path)?;
            Ok(ScalarValue::Other)
        }
        8 => Ok(ScalarValue::Str(read_string(r, path)?)),
        10 => Ok(ScalarValue::Uint(read_u64(r, path)?)),
        11 => Ok(ScalarValue::Int(read_u64(r, path)? as i64)),
        12 => {
            let _ = read_u64(r, path)?;
            Ok(ScalarValue::Other)
        }
        other => Err(gguf_err(
            path,
            format!("bilinmeyen GGUF değer tipi: {other}"),
        )),
    }
}

/// Sabit boyutlu GGUF skaler değerlerinin bayt uzunluğu.
fn fixed_type_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Bir GGUF dizisini belleğe almadan atlar ve eleman sayısını döndürür.
fn skip_array<R: Read + Seek>(r: &mut R, path: &Path) -> Result<u64> {
    let elem_type = read_u32(r, path)?;
    let len = read_u64(r, path)?;
    if let Some(sz) = fixed_type_size(elem_type) {
        let total = len
            .checked_mul(sz)
            .ok_or_else(|| gguf_err(path, "dizi boyutu taştı"))?;
        skip_bytes(r, total, path)?;
    } else if elem_type == 8 {
        for _ in 0..len {
            skip_string(r, path)?;
        }
    } else if elem_type == 9 {
        for _ in 0..len {
            skip_array(r, path)?;
        }
    } else {
        return Err(gguf_err(
            path,
            format!("bilinmeyen GGUF dizi eleman tipi: {elem_type}"),
        ));
    }
    Ok(len)
}

/// `general.file_type` (`llama_ftype`) kimliğinden kuantizasyon etiketi.
pub fn file_type_name(ft: u32) -> Option<&'static str> {
    match ft {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        36 => Some("TQ1_0"),
        37 => Some("TQ2_0"),
        38 => Some("MXFP4"),
        _ => None,
    }
}

/// GGML tensör tipi adı (`ggml_type`).
pub fn ggml_type_name(ty: u32) -> Option<&'static str> {
    match ty {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        6 => Some("Q5_0"),
        7 => Some("Q5_1"),
        8 => Some("Q8_0"),
        9 => Some("Q8_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K"),
        12 => Some("Q4_K"),
        13 => Some("Q5_K"),
        14 => Some("Q6_K"),
        15 => Some("Q8_K"),
        16 => Some("IQ2_XXS"),
        17 => Some("IQ2_XS"),
        18 => Some("IQ3_XXS"),
        19 => Some("IQ1_S"),
        20 => Some("IQ4_NL"),
        21 => Some("IQ3_S"),
        22 => Some("IQ2_S"),
        23 => Some("IQ4_XS"),
        24 => Some("I8"),
        25 => Some("I16"),
        26 => Some("I32"),
        27 => Some("I64"),
        28 => Some("F64"),
        29 => Some("IQ1_M"),
        30 => Some("BF16"),
        34 => Some("TQ1_0"),
        35 => Some("TQ2_0"),
        39 => Some("MXFP4"),
        _ => None,
    }
}

/// GGML tensör tipine göre (blok eleman sayısı, blok bayt boyutu).
fn ggml_block_layout(ty: u32) -> (u64, u64) {
    match ty {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        // Bilinmeyen tiplerde güvenli F16 yaklaşımı (2 bayt/eleman)
        _ => (1, 2),
    }
}

/// Eleman sayısı ve `ggml_type` değerinden tensör bayt boyutunu hesaplar.
pub fn ggml_tensor_bytes(elems: u64, ggml_type: u32) -> u64 {
    let (block_elems, block_bytes) = ggml_block_layout(ggml_type);
    let blocks = elems.div_ceil(block_elems);
    blocks.saturating_mul(block_bytes)
}

/// Dosya adından kuantizasyon etiketi tahmin etmeye çalışır (son çare).
fn infer_quant_from_filename(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?.to_ascii_uppercase();
    for tag in [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K",
        "Q8_0", "Q4_0", "Q5_0", "IQ4_XS", "IQ4_NL", "IQ3_XS", "IQ3_S", "IQ2_XS", "BF16", "F16",
        "F32",
    ] {
        if stem.contains(tag) {
            return Some(tag.to_owned());
        }
    }
    None
}

/// Parametre sayısını insan tarafından okunabilir biçime çevirir.
pub fn format_params(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1e3)
    } else {
        format!("{n}")
    }
}

/// Bayt miktarını okunabilir GiB / MiB / KiB biçimine çevirir.
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::Cursor;

    use super::*;

    /// Testler için geçerli bir ikili GGUF v3 tamponu oluşturur.
    #[allow(clippy::too_many_arguments)]
    pub fn build_test_gguf(
        name: &str,
        arch: &str,
        blocks: u32,
        ctx: u32,
        emb: u32,
        heads: u32,
        heads_kv: u32,
        file_type: u32,
        vocab: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3

        // Tensörler: token_embd + her katman için 2 ağırlık + output
        let tensor_count = 2 + u64::from(blocks) * 2;
        buf.extend_from_slice(&tensor_count.to_le_bytes());

        // Üstveri sayısı: 9 anahtar (1'i string array tokenizer.ggml.tokens)
        let kv_count = 9u64;
        buf.extend_from_slice(&kv_count.to_le_bytes());

        push_kv_str(&mut buf, "general.architecture", arch);
        push_kv_str(&mut buf, "general.name", name);
        push_kv_u32(&mut buf, "general.file_type", file_type);
        push_kv_u32(&mut buf, &format!("{arch}.block_count"), blocks);
        push_kv_u32(&mut buf, &format!("{arch}.context_length"), ctx);
        push_kv_u32(&mut buf, &format!("{arch}.embedding_length"), emb);
        push_kv_u32(&mut buf, &format!("{arch}.attention.head_count"), heads);
        push_kv_u32(
            &mut buf,
            &format!("{arch}.attention.head_count_kv"),
            heads_kv,
        );

        // tokenizer.ggml.tokens string dizisi
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(vocab as u64).to_le_bytes());
        for i in 0..vocab {
            push_str(&mut buf, &format!("tok_{i}"));
        }

        // Tensör başlıkları (Q4_K = 12)
        let mut offset = 0u64;
        push_tensor(
            &mut buf,
            "token_embd.weight",
            &[u64::from(emb), vocab as u64],
            12,
            offset,
        );
        offset += ggml_tensor_bytes(u64::from(emb) * vocab as u64, 12);

        for b in 0..blocks {
            push_tensor(
                &mut buf,
                &format!("blk.{b}.attn_q.weight"),
                &[u64::from(emb), u64::from(emb)],
                12,
                offset,
            );
            offset += ggml_tensor_bytes(u64::from(emb) * u64::from(emb), 12);
            push_tensor(
                &mut buf,
                &format!("blk.{b}.ffn_gate.weight"),
                &[u64::from(emb), u64::from(emb) * 2],
                12,
                offset,
            );
            offset += ggml_tensor_bytes(u64::from(emb) * u64::from(emb) * 2, 12);
        }

        push_tensor(
            &mut buf,
            "output.weight",
            &[u64::from(emb), vocab as u64],
            14,
            offset,
        );
        buf
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_tensor(buf: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, offset: u64) {
        push_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    #[test]
    fn sentetik_gguf_v3_ayristirma() {
        let data = build_test_gguf(
            "Qwen2.5-7B-Instruct",
            "qwen2",
            28,
            32768,
            3584,
            28,
            4,
            15,
            64,
        );
        let mut cursor = Cursor::new(&data);
        let meta = parse_gguf_reader(&mut cursor, Path::new("qwen2.5-7b.gguf"), 4_680_000_000)
            .expect("gguf ayrıştırılmalı");

        assert_eq!(meta.version, 3);
        assert_eq!(meta.name, "Qwen2.5-7B-Instruct");
        assert_eq!(meta.architecture, "qwen2");
        assert_eq!(meta.quantization, "Q4_K_M");
        assert_eq!(meta.block_count, Some(28));
        assert_eq!(meta.context_length, Some(32768));
        assert_eq!(meta.embedding_length, Some(3584));
        assert_eq!(meta.head_count, Some(28));
        assert_eq!(meta.head_count_kv, Some(4));
        assert_eq!(meta.vocab_size, Some(64));
        assert_eq!(meta.effective_key_dim(), 128);
        assert!(meta.parameter_count > 0);
        assert!(meta.per_layer_bytes.is_some());
        assert!(meta.non_layer_bytes.is_some());
        assert_eq!(
            meta.output_weight_bytes,
            Some(ggml_tensor_bytes(3584 * 64, 14))
        );
        assert_eq!(
            meta.token_embd_bytes,
            Some(ggml_tensor_bytes(3584 * 64, 12))
        );
        assert_eq!(meta.effective_output_bytes(), meta.output_weight_bytes);
    }

    #[test]
    fn tied_output_yoksa_token_embd_kullanilir() {
        let mut buf = Vec::new();
        buf.extend_from_slice(GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // token_embd + blk.0 + output_norm (output.weight yok)
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_kv_str(&mut buf, "general.architecture", "qwen2");
        push_kv_u32(&mut buf, "qwen2.block_count", 1);

        push_tensor(&mut buf, "token_embd.weight", &[2048, 1024], 12, 0);
        push_tensor(&mut buf, "blk.0.attn_q.weight", &[2048, 2048], 12, 0);
        push_tensor(&mut buf, "output_norm.weight", &[2048], 0, 0);

        let mut cursor = Cursor::new(&buf);
        let meta = parse_gguf_reader(&mut cursor, Path::new("tied.gguf"), 100_000_000)
            .expect("tied gguf ayrıştırılmalı");
        assert_eq!(meta.output_weight_bytes, None);
        let expected_embd = ggml_tensor_bytes(2048 * 1024, 12);
        assert_eq!(meta.token_embd_bytes, Some(expected_embd));
        assert_eq!(meta.effective_output_bytes(), Some(expected_embd));
    }

    #[test]
    fn gecersiz_imza_reddedilir() {
        let mut cursor = Cursor::new(b"NOT_GGUF_DATA");
        let err =
            parse_gguf_reader(&mut cursor, Path::new("bad.gguf"), 13).expect_err("hata dönmeli");
        assert!(err.to_string().contains("geçersiz GGUF imzası"));
    }

    #[test]
    fn desteklenmeyen_surum_reddedilir() {
        let mut raw = Vec::new();
        raw.extend_from_slice(GGUF_MAGIC);
        raw.extend_from_slice(&1u32.to_le_bytes());
        let mut cursor = Cursor::new(raw);
        let err =
            parse_gguf_reader(&mut cursor, Path::new("v1.gguf"), 8).expect_err("v1 reddedilmeli");
        assert!(err.to_string().contains("desteklenmeyen GGUF sürümü"));
    }

    #[test]
    fn ggml_tensor_boyut_hesabi_dogru() {
        // 32 eleman Q4_0 = 1 blok = 18 bayt
        assert_eq!(ggml_tensor_bytes(32, 2), 18);
        // 256 eleman Q4_K = 1 blok = 144 bayt
        assert_eq!(ggml_tensor_bytes(256, 12), 144);
        // 1024 eleman F16 = 2048 bayt
        assert_eq!(ggml_tensor_bytes(1024, 1), 2048);
    }

    #[test]
    fn dosya_adindan_kuantizasyon_cikarimi() {
        assert_eq!(
            infer_quant_from_filename(Path::new("Llama-3.1-8B-Instruct-Q4_K_M.gguf")).as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            infer_quant_from_filename(Path::new("whisper-base-Q8_0.gguf")).as_deref(),
            Some("Q8_0")
        );
    }

    #[test]
    fn gguf_v2_basligi_kabul_edilir() {
        let mut data = build_test_gguf("Llama-v2-Test", "llama", 16, 4096, 2048, 16, 8, 14, 16);
        data[4..8].copy_from_slice(&2u32.to_le_bytes()); // v2
        let mut cursor = Cursor::new(&data);
        let meta = parse_gguf_reader(&mut cursor, Path::new("v2.gguf"), 1_000_000_000)
            .expect("v2 ayrıştırılmalı");
        assert_eq!(meta.version, 2);
        assert_eq!(meta.block_count, Some(16));
        assert_eq!(meta.quantization, "Q4_K_S");
    }
}
