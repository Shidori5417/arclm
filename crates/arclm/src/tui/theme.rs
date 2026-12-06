//! Semantik renk paleti (truecolor, 256 renk, `NO_COLOR`).
//!
//! Renk tokenı yaklaşımı ve Arc mavi paleti `arctop` (`crates/arctop/src/ui/theme.rs`,
//! MIT OR Apache-2.0) stilinden uyarlanmıştır.

use std::sync::OnceLock;

use ratatui::style::{Color, Modifier, Style};

/// Terminal renk yeteneği.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// 24-bit RGB.
    TrueColor,
    /// 256 renkli indeksli palet.
    Ansi256,
    /// Renksiz (`NO_COLOR`).
    NoColor,
}

static MODE: OnceLock<ColorMode> = OnceLock::new();

/// Renk modunu süreç başında bir kez belirler.
pub fn init(mode: ColorMode) {
    let _ = MODE.set(mode);
}

fn mode() -> ColorMode {
    MODE.get().copied().unwrap_or(ColorMode::TrueColor)
}

/// `NO_COLOR` ve `COLORTERM` ortam değişkenlerinden renk modunu seçer.
pub fn detect_mode() -> ColorMode {
    let no_color = std::env::var("NO_COLOR").ok();
    let colorterm = std::env::var("COLORTERM").ok();
    if no_color.as_deref().is_some_and(|v| !v.is_empty()) {
        return ColorMode::NoColor;
    }
    match colorterm.as_deref() {
        Some(c) if c.eq_ignore_ascii_case("truecolor") || c.eq_ignore_ascii_case("24bit") => {
            ColorMode::TrueColor
        }
        _ => ColorMode::Ansi256,
    }
}

/// Semantik renk tokenları.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tok {
    /// Açık Arc mavisi vurgu.
    Accent,
    /// Aktif sekme / seçili satır zemini.
    AccentBg,
    /// Ana metin.
    Text,
    /// İkincil / sönük metin.
    Muted,
    /// Çerçeve ve boş çubuk.
    Surface,
    /// Olumlu / hazır / düşük yük.
    Ok,
    /// Uyarı / kısmi offload / orta yük.
    Warn,
    /// Hata / yüksek yük.
    Crit,
    /// Frekans vurgusu.
    Freq,
    /// Güç vurgusu.
    Power,
    /// VRAM vurgusu.
    Vram,
}

/// Geçerli moddaki renk değeri.
pub fn color(t: Tok) -> Color {
    use Tok::*;
    match mode() {
        ColorMode::NoColor => Color::Reset,
        ColorMode::TrueColor => match t {
            Accent => Color::Rgb(0x3D, 0x9B, 0xFF),
            AccentBg => Color::Rgb(0x00, 0x71, 0xC5),
            Text => Color::Reset,
            Muted => Color::Rgb(0x8B, 0x93, 0xA7),
            Surface => Color::Rgb(0x3A, 0x40, 0x50),
            Ok => Color::Rgb(0x4A, 0xDE, 0x80),
            Warn => Color::Rgb(0xFB, 0xBF, 0x24),
            Crit => Color::Rgb(0xF8, 0x71, 0x71),
            Freq => Color::Rgb(0x60, 0xA5, 0xFA),
            Power => Color::Rgb(0xFB, 0xBF, 0x24),
            Vram => Color::Rgb(0x2D, 0xD4, 0xBF),
        },
        ColorMode::Ansi256 => match t {
            Accent => Color::Indexed(75),
            AccentBg => Color::Indexed(25),
            Text => Color::Reset,
            Muted => Color::Indexed(246),
            Surface => Color::Indexed(238),
            Ok => Color::Indexed(114),
            Warn => Color::Indexed(220),
            Crit => Color::Indexed(203),
            Freq => Color::Indexed(75),
            Power => Color::Indexed(220),
            Vram => Color::Indexed(79),
        },
    }
}

/// Ön plan stili.
pub fn fg(t: Tok) -> Style {
    Style::default().fg(color(t))
}

/// Kalın ön plan stili.
pub fn bold(t: Tok) -> Style {
    fg(t).add_modifier(Modifier::BOLD)
}

/// Seçili satır veya etkin sekme stili.
pub fn selected() -> Style {
    if mode() == ColorMode::NoColor {
        Style::default().add_modifier(Modifier::REVERSED | Modifier::BOLD)
    } else {
        Style::default()
            .bg(color(Tok::AccentBg))
            .add_modifier(Modifier::BOLD)
    }
}

/// Normal panel kenarlığı.
pub fn border() -> Style {
    fg(Tok::Surface)
}

/// Odaktaki panel kenarlığı.
pub fn border_focus() -> Style {
    fg(Tok::Accent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tema_renkleri_olusturulur() {
        assert_eq!(color(Tok::Accent), Color::Rgb(0x3D, 0x9B, 0xFF));
        assert!(bold(Tok::Ok).add_modifier.contains(Modifier::BOLD));
        assert!(selected().add_modifier.contains(Modifier::BOLD));
    }
}
