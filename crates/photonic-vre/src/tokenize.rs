use crate::gematria::{GEMATRIA_MAP, GEMATRIA_HASH, GematriaMap};
use serde::{Deserialize, Serialize};

/// CRT modulus levels for dynamic resolution
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrtLevel {
    /// [3, 5] - Semantic axis + verification only
    Semantic = 2,
    /// [3, 5, 7] - +Hexagonal/heptatonic symmetry
    Lightweight = 3,
    /// [3, 5, 7, 13] - Standard with error correction
    Standard = 4,
    /// [3, 5, 7, 13, 17] - Astronomical (nodal precession)
    Astronomical = 5,
    /// [3, 5, 7, 13, 17, 19] - Crypto-light (Metonic cycle)
    CryptoLight = 6,
    /// [3, 5, 7, 13, 17, 19, 23] - Crypto (3-error correction)
    Crypto = 7,
    /// +29 - Extended crypto
    Crypto29 = 8,
    /// +31 - Mersenne prime ceiling
    Crypto31 = 9,
}

impl CrtLevel {
    /// All CRT moduli in order: 3, 5, 7, 13, 17, 19, 23, 29, 31
    pub const MODULI: [u32; 9] = [3, 5, 7, 13, 17, 19, 23, 29, 31];

    /// Get moduli up to this level
    pub fn moduli(&self) -> &'static [u32] {
        &Self::MODULI[..*self as usize]
    }

    /// Product of moduli up to this level
    pub fn product(&self) -> u64 {
        self.moduli().iter().map(|&m| m as u64).product()
    }

    /// Bit length of the product space
    pub fn bit_length(&self) -> u32 {
        self.product().ilog2() + 1
    }
}

/// Result of tokenization with raw tokens and multi-modulus residues
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizeResult {
    pub tokens: Vec<u32>,
    /// Residues for each modulus level: residues[level][token_index]
    /// Level 0 = mod 3, Level 1 = mod 5, Level 2 = mod 7, etc.
    pub residues: Vec<Vec<u8>>,
    pub count: usize,
}

impl TokenizeResult {
    /// Get residues for a specific CRT level
    pub fn residues_at(&self, level: CrtLevel) -> Vec<Vec<u8>> {
        let n_moduli = level as usize;
        self.residues[..n_moduli].to_vec()
    }

    /// Get reduced (mod 5) buckets for backward compatibility
    pub fn reduced(&self) -> Vec<u8> {
        self.residues.get(1).cloned().unwrap_or_default()
    }

    /// Get mod 3 semantic axis tokens
    pub fn mod3(&self) -> Vec<u8> {
        self.residues.get(0).cloned().unwrap_or_default()
    }

    /// Get mod 7 hexagonal symmetry tokens
    pub fn mod7(&self) -> Vec<u8> {
        self.residues.get(2).cloned().unwrap_or_default()
    }
}

/// Result of tokenization with just reduced buckets (mod-5)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReducedResult {
    pub reduced: Vec<u8>,
    pub count: usize,
}

/// Tokenize text using English gematria mapping
/// Returns raw tokens and multi-modulus residues
pub fn tokenize(text: &str) -> TokenizeResult {
    tokenize_with_map(text, &GEMATRIA_MAP)
}

/// Tokenize with a custom gematria map
pub fn tokenize_with_map<M: crate::gematria::GematriaMap>(text: &str, map: &M) -> TokenizeResult {
    let mut tokens = Vec::with_capacity(text.len());
    // 9 moduli max: 3, 5, 7, 13, 17, 19, 23, 29, 31
    let mut residues: Vec<Vec<u8>> = (0..9).map(|_| Vec::with_capacity(text.len())).collect();

    for ch in text.chars() {
        let val = map.get(ch);
        tokens.push(val);
        for (i, &modulus) in CrtLevel::MODULI.iter().enumerate() {
            residues[i].push((val % modulus) as u8);
        }
    }

    TokenizeResult {
        count: tokens.len(),
        tokens,
        residues,
    }
}

/// Tokenize at a specific CRT level (only computes needed moduli)
pub fn tokenize_at_level(text: &str, level: CrtLevel) -> TokenizeResult {
    tokenize_at_level_with_map(text, level, &GEMATRIA_MAP)
}

/// Tokenize with custom map at specific CRT level
pub fn tokenize_at_level_with_map<M: crate::gematria::GematriaMap>(
    text: &str,
    level: CrtLevel,
    map: &M,
) -> TokenizeResult {
    let mut tokens = Vec::with_capacity(text.len());
    let moduli = level.moduli();
    let mut residues: Vec<Vec<u8>> = (0..moduli.len()).map(|_| Vec::with_capacity(text.len())).collect();

    for ch in text.chars() {
        let val = map.get(ch);
        tokens.push(val);
        for (i, &modulus) in moduli.iter().enumerate() {
            residues[i].push((val % modulus) as u8);
        }
    }

    TokenizeResult {
        count: tokens.len(),
        tokens,
        residues,
    }
}

/// Quick standalone fallback tokenization (no caching)
pub fn tokenize_fallback(text: &str) -> Vec<u32> {
    text.chars()
        .map(|ch| GEMATRIA_HASH.get(&ch.to_ascii_lowercase()).copied().unwrap_or(0))
        .collect()
}

/// Reduced-only tokenization (mod-5 buckets only) for backward compatibility
pub fn tokenize_reduced(text: &str) -> ReducedResult {
    let result = tokenize(text);
    ReducedResult {
        reduced: result.reduced(),
        count: result.count,
    }
}