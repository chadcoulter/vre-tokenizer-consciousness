use crate::tokenize::tokenize;
use serde::{Deserialize, Serialize};

/// SplitMix64 pseudo-random number generator
/// Returns next 64-bit value in sequence
pub fn splitmix64(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Q-Minsky register parameters derived from gematria tokens
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QMinskyParams {
    pub text: String,
    pub n_levels: usize,
    pub k: u32,  // cinc increment
    pub m: u32,  // prep state
    pub first_tokens: Vec<u32>,
}

/// Derive Q-Minsky register parameters from gematria tokens (legacy: first 2 tokens)
/// k = tokens[0] % n_levels (cinc increment)
/// m = tokens[1] % n_levels (prep state)
pub fn qminsky_params(text: &str, n_levels: usize) -> QMinskyParams {
    let result = tokenize(text);
    let raw = result.tokens;

    let k = raw.get(0).copied().unwrap_or(0) % n_levels as u32;
    let m = raw.get(1).copied().unwrap_or(1) % n_levels as u32;

    QMinskyParams {
        text: text.to_string(),
        n_levels,
        k,
        m,
        first_tokens: raw.into_iter().take(5).collect(),
    }
}

/// Derive Q-Minsky params from pre-computed tokens (legacy: first 2 tokens)
pub fn qminsky_params_from_tokens(tokens: &[u32], n_levels: usize) -> QMinskyParams {
    let k = tokens.get(0).copied().unwrap_or(0) % n_levels as u32;
    let m = tokens.get(1).copied().unwrap_or(1) % n_levels as u32;

    QMinskyParams {
        text: "from_tokens".to_string(),
        n_levels,
        k,
        m,
        first_tokens: tokens.iter().take(5).copied().collect(),
    }
}

/// Q-Minsky parameters using SplitMix64 over ALL tokens (not just first 2)
/// k = first 32 bits of splitmix64(seed) % n_levels
/// m = second 32 bits of splitmix64(seed) % n_levels
/// where seed = sum of all tokens
pub fn qminsky_params_full(tokens: &[u32], n_levels: usize) -> (u32, u32) {
    if tokens.is_empty() {
        return (0, 1 % n_levels as u32);
    }

    // Seed from all tokens
    let seed = tokens.iter().fold(0u64, |acc, &t| acc.wrapping_add(t as u64));

    // First SplitMix64 output
    let rng1 = splitmix64(seed);
    let k = (rng1 as u32) % n_levels as u32;

    // Second SplitMix64 output
    let rng2 = splitmix64(seed.wrapping_add(1));
    let m = (rng2 as u32) % n_levels as u32;

    (k, m)
}

/// Q-Minsky params with full token sequence (returns full struct)
pub fn qminsky_params_full_struct(text: &str, n_levels: usize) -> QMinskyParams {
    let result = tokenize(text);
    let raw = &result.tokens;
    let (k, m) = qminsky_params_full(raw, n_levels);

    QMinskyParams {
        text: text.to_string(),
        n_levels,
        k,
        m,
        first_tokens: raw.iter().take(5).copied().collect(),
    }
}

/// Q-Minsky params from pre-computed tokens (full sequence)
pub fn qminsky_params_from_tokens_full(tokens: &[u32], n_levels: usize) -> QMinskyParams {
    let (k, m) = qminsky_params_full(tokens, n_levels);

    QMinskyParams {
        text: "from_tokens".to_string(),
        n_levels,
        k,
        m,
        first_tokens: tokens.iter().take(5).copied().collect(),
    }
}