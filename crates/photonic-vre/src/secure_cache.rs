use blake2::{Blake2b, Digest};
use typenum::U32;
use crate::tokenize::TokenizeResult;

/// Generate keyed BLAKE2b cache key from FULL token sequence
/// Uses BLAKE2b's native keyed hashing (simpler than HMAC)
pub fn blake2b_cache_key(tokens: &[u32], secret: &[u8]) -> String {
    // Serialize tokens as big-endian u32
    let mut data = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        data.extend_from_slice(&t.to_be_bytes());
    }
    
    // Keyed BLAKE2b (256-bit output)
    let mut hasher = Blake2b::<U32>::new_with_prefix(secret);
    hasher.update(&data);
    let result = hasher.finalize();
    
    // Hex encode
    hex::encode(result)
}

/// Generate keyed BLAKE2b cache key from text (tokenizes internally)
pub fn blake2b_cache_key_from_text(text: &str, secret: &[u8]) -> String {
    let result = crate::tokenize::tokenize(text);
    blake2b_cache_key(&result.tokens, secret)
}

/// Generate legacy cache key (prefix join) for backward compatibility
pub fn legacy_cache_key(tokens: &[u32], prefix_length: Option<usize>) -> String {
    let prefix_len = prefix_length.unwrap_or(10).min(tokens.len());
    tokens[..prefix_len]
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenize::tokenize;
    
    #[test]
    fn test_blake2b_cache_key_deterministic() {
        let secret = b"test-secret";
        let tokens = vec![8, 5, 30, 30, 60, 0, 23, 60, 90, 30, 4];
        
        let key1 = blake2b_cache_key(&tokens, secret);
        let key2 = blake2b_cache_key(&tokens, secret);
        assert_eq!(key1, key2);
    }
    
    #[test]
    fn test_blake2b_cache_key_different_secrets() {
        let tokens = vec![8, 5, 30, 30, 60, 0, 23, 60, 90, 30, 4];
        
        let key1 = blake2b_cache_key(&tokens, b"secret1");
        let key2 = blake2b_cache_key(&tokens, b"secret2");
        assert_ne!(key1, key2);
    }
    
    #[test]
    fn test_blake2b_cache_key_different_tokens() {
        let secret = b"test-secret";
        let tokens1 = vec![8, 5, 30, 30, 60, 0, 23, 60, 90, 30, 4];
        let tokens2 = vec![8, 5, 30, 30, 60, 0, 23, 60, 90, 30, 5]; // last token different
        
        let key1 = blake2b_cache_key(&tokens1, secret);
        let key2 = blake2b_cache_key(&tokens2, secret);
        assert_ne!(key1, key2);
    }
    
    #[test]
    fn test_blake2b_vs_legacy() {
        let secret = b"test-secret";
        let tokens = vec![8, 5, 30, 30, 60, 0, 23, 60, 90, 30, 4];
        
        let blake2b_key = blake2b_cache_key(&tokens, secret);
        let legacy_key = legacy_cache_key(&tokens, Some(10));
        
        // BLAKE2b key should be 64 hex chars (32 bytes)
        assert_eq!(blake2b_key.len(), 64);
        // Legacy key should be dot-joined numbers
        assert_eq!(legacy_key, "8.5.30.30.60.0.23.60.90.30");
        assert_ne!(blake2b_key, legacy_key);
    }
}