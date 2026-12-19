use unicode_normalization::UnicodeNormalization;

/// Normalize input: NFC normalization + strip control and format chars (keep \n, \t)
pub fn normalize_input(text: &str) -> String {
    let normalized: String = text.nfc().collect();
    let mut result = String::with_capacity(normalized.len());
    
    for ch in normalized.chars() {
        if ch == '\n' || ch == '\t' {
            result.push(ch);
        } else if !ch.is_control() && ch as u32 != 0x200B && ch as u32 != 0xFEFF {  // Not control, not ZWSP, not BOM
            result.push(ch);
        }
    }
    
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_normalize_basic() {
        assert_eq!(normalize_input("hello world"), "hello world");
    }
    
    #[test]
    fn test_normalize_strips_control() {
        assert_eq!(normalize_input("hello\u{0000}world"), "helloworld");
        assert_eq!(normalize_input("hello\u{200B}world"), "helloworld"); // ZWSP
    }
    
    #[test]
    fn test_normalize_keeps_newline_tab() {
        assert_eq!(normalize_input("hello\nworld"), "hello\nworld");
        assert_eq!(normalize_input("hello\tworld"), "hello\tworld");
    }
    
    #[test]
    fn test_normalize_nfc() {
        // é can be represented as single code point or e + combining acute
        let composed = "café"; // é = U+00E9
        let decomposed = "cafe\u{0301}"; // e + combining acute
        assert_eq!(normalize_input(composed), normalize_input(decomposed));
    }
}