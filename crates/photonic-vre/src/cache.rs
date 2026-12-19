use crate::tokenize::{tokenize, TokenizeResult};

/// Generate deterministic cache key from raw tokens (join with '.')
pub fn cache_key(text: &str, prefix_length: Option<usize>) -> String {
    let result = tokenize(text);
    let prefix_len = prefix_length.unwrap_or(10).min(result.tokens.len());
    result.tokens[..prefix_len]
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(".")
}

/// Generate cache key from token list
pub fn cache_key_from_tokens(tokens: &[u32], prefix_length: Option<usize>) -> String {
    let prefix_len = prefix_length.unwrap_or(10).min(tokens.len());
    tokens[..prefix_len]
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(".")
}

/// Cache key builder for more complex scenarios
#[derive(Debug, Clone)]
pub struct CacheKeyBuilder {
    tokens: Vec<u32>,
    prefix_length: usize,
    separator: String,
}

impl CacheKeyBuilder {
    pub fn new(tokens: Vec<u32>) -> Self {
        Self {
            tokens,
            prefix_length: 10,
            separator: ".".to_string(),
        }
    }

    pub fn prefix_length(mut self, len: usize) -> Self {
        self.prefix_length = len;
        self
    }

    pub fn separator(mut self, sep: &str) -> Self {
        self.separator = sep.to_string();
        self
    }

    pub fn build(&self) -> String {
        let len = self.prefix_length.min(self.tokens.len());
        self.tokens[..len]
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(&self.separator)
    }
}