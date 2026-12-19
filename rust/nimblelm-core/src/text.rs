//! Text hot paths shared by the package and the gateway.
//!
//! Every function here mirrors a pure-Python reference in `nimblelm/persian.py`
//! and `llm_gateway/optimize.py`; tests compare both implementations.

use unicode_normalization::UnicodeNormalization;

/// Arabic forms and digits that Persian text should use instead.
fn map_persian_char(c: char) -> char {
    match c {
        '\u{0643}' => '\u{06A9}', // ك -> ک
        '\u{064A}' => '\u{06CC}', // ي -> ی
        '\u{0664}' => '\u{06F4}', // ٤ -> ۴
        '\u{0665}' => '\u{06F5}', // ٥ -> ۵
        '\u{0666}' => '\u{06F6}', // ٦ -> ۶
        '\u{0660}' => '\u{06F0}', // ٠ -> ۰
        '\u{0661}' => '\u{06F1}', // ١ -> ۱
        '\u{0662}' => '\u{06F2}', // ٢ -> ۲
        '\u{0663}' => '\u{06F3}', // ٣ -> ۳
        '\u{0667}' => '\u{06F7}', // ٧ -> ۷
        '\u{0668}' => '\u{06F8}', // ٨ -> ۸
        '\u{0669}' => '\u{06F9}', // ٩ -> ۹
        other => other,
    }
}

/// Translate Arabic characters, apply NFC, collapse whitespace and trim.
pub fn normalize_persian(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mapped: String = text.chars().map(map_persian_char).collect();
    let nfc: String = mapped.nfc().collect();
    let mut out = String::with_capacity(nfc.len());
    let mut pending_space = false;
    for c in nfc.chars() {
        if c.is_whitespace() {
            pending_space = !out.is_empty();
        } else {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(c);
        }
    }
    out
}

/// True when any character is in the Arabic/Persian block (U+0600..=U+06FF).
pub fn has_persian(text: &str) -> bool {
    text.chars().any(|c| ('\u{0600}'..='\u{06FF}').contains(&c))
}

fn is_persian_char(c: char) -> bool {
    ('\u{0600}'..='\u{06FF}').contains(&c)
}

fn is_latin_char(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// (chars, words, persian_chars, latin_chars, has_rtl)
pub fn char_stats(text: &str) -> (usize, usize, usize, usize, bool) {
    let mut persian_chars = 0usize;
    let mut latin_chars = 0usize;
    for c in text.chars() {
        if is_persian_char(c) {
            persian_chars += 1;
        } else if is_latin_char(c) {
            latin_chars += 1;
        }
    }
    (
        text.chars().count(),
        text.split_whitespace().count(),
        persian_chars,
        latin_chars,
        persian_chars > 0,
    )
}

/// Any right-to-left script used by Persian, Arabic or Hebrew text.
pub fn has_rtl(text: &str) -> bool {
    text.chars().any(|c| {
        ('\u{0590}'..='\u{05FF}').contains(&c)
            || ('\u{0600}'..='\u{06FF}').contains(&c)
            || ('\u{0750}'..='\u{077F}').contains(&c)
            || ('\u{08A0}'..='\u{08FF}').contains(&c)
    })
}

/// Glyphs from scripts a Persian/English answer must never contain.
fn is_foreign_script(c: char) -> bool {
    ('\u{3400}'..='\u{9FFF}').contains(&c)
        || ('\u{F900}'..='\u{FAFF}').contains(&c)
        || ('\u{3040}'..='\u{30FF}').contains(&c)
        || ('\u{AC00}'..='\u{D7AF}').contains(&c)
        || ('\u{0400}'..='\u{04FF}').contains(&c)
}

/// Remove foreign-script glyphs the small model leaks into answers, then
/// collapse runs of ASCII spaces (the Python reference does this only when a
/// glyph was removed).
pub fn clean_generated_text(text: &str) -> String {
    if text.is_empty() || !text.chars().any(is_foreign_script) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut last_space = false;
    for c in text.chars() {
        if is_foreign_script(c) {
            continue;
        }
        if c == ' ' {
            if last_space {
                continue;
            }
            last_space = true;
        } else {
            last_space = false;
        }
        out.push(c);
    }
    out
}

/// Script blocks that decide which script a prompt is written in.
/// Order matches `_SCRIPT_BLOCKS` in `llm_gateway/optimize.py`.
const SCRIPT_RANGES: &[(&str, &[(u32, u32)])] = &[
    ("arabic", &[(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("hebrew", &[(0x0590, 0x05FF)]),
    ("cyrillic", &[(0x0400, 0x04FF), (0x0500, 0x052F)]),
    ("greek", &[(0x0370, 0x03FF), (0x1F00, 0x1FFF)]),
    ("devanagari", &[(0x0900, 0x097F)]),
    ("bengali", &[(0x0980, 0x09FF)]),
    ("tamil", &[(0x0B80, 0x0BFF)]),
    ("telugu", &[(0x0C00, 0x0C7F)]),
    ("kannada", &[(0x0C80, 0x0CFF)]),
    ("malayalam", &[(0x0D00, 0x0D7F)]),
    ("gujarati", &[(0x0A80, 0x0AFF)]),
    ("gurmukhi", &[(0x0A00, 0x0A7F)]),
    ("thai", &[(0x0E00, 0x0E7F)]),
    ("lao", &[(0x0E80, 0x0EFF)]),
    ("khmer", &[(0x1780, 0x17FF)]),
    ("myanmar", &[(0x1000, 0x109F)]),
    ("georgian", &[(0x10A0, 0x10FF)]),
    ("armenian", &[(0x0530, 0x058F)]),
    ("ethiopic", &[(0x1200, 0x137F)]),
    ("mongolian", &[(0x1800, 0x18AF)]),
    ("tibetan", &[(0x0F00, 0x0FFF)]),
    ("sinhala", &[(0x0D80, 0x0DFF)]),
    ("han", &[(0x3400, 0x9FFF), (0xF900, 0xFAFF)]),
    ("hiragana", &[(0x3040, 0x309F)]),
    ("katakana", &[(0x30A0, 0x30FF)]),
    ("hangul", &[(0xAC00, 0xD7AF), (0x1100, 0x11FF)]),
];

fn script_index(cp: u32) -> Option<usize> {
    for (index, (_, ranges)) in SCRIPT_RANGES.iter().enumerate() {
        for &(lo, hi) in *ranges {
            if cp >= lo && cp <= hi {
                return Some(index);
            }
        }
    }
    None
}

/// Non-Latin scripts present in `text`, strongest (most characters) first.
pub fn detect_scripts(text: &str) -> Vec<String> {
    let mut counts = [0usize; SCRIPT_RANGES.len()];
    for c in text.chars() {
        if let Some(index) = script_index(c as u32) {
            counts[index] += 1;
        }
    }
    let mut found: Vec<(usize, usize)> = counts
        .iter()
        .enumerate()
        .filter(|(_, &count)| count > 0)
        .map(|(index, &count)| (index, count))
        .collect();
    // Python sorts (count, name) tuples with reverse=True, so equal counts are
    // ordered by name, descending. Match that exactly.
    found.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| SCRIPT_RANGES[b.0].0.cmp(SCRIPT_RANGES[a.0].0))
    });
    found
        .into_iter()
        .map(|(index, _)| SCRIPT_RANGES[index].0.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_arabic_forms_and_spaces() {
        assert_eq!(normalize_persian("  كتاب   دنيا  "), "کتاب دنیا");
        assert_eq!(normalize_persian(""), "");
    }

    #[test]
    fn cleans_foreign_glyphs() {
        assert_eq!(clean_generated_text("سلام 世界 دنیا"), "سلام دنیا");
        assert_eq!(clean_generated_text("hello world"), "hello world");
    }

    #[test]
    fn detects_the_dominant_script() {
        assert_eq!(detect_scripts("سلام دنيا hello"), vec!["arabic".to_string()]);
        assert_eq!(detect_scripts("hello only"), Vec::<String>::new());
    }
}
