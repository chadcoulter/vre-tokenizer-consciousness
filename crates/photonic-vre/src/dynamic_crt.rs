//! Dynamic CRT (Chinese Remainder Theorem) Modulus Selection
//!
//! Allows selecting any combination of moduli to enable specific capabilities:
//! - Semantic axes (mod 3)
//! - Verification (mod 5)
//! - Hexagonal/heptatonic symmetry (mod 7)
//! - Solar cycle (mod 11)
//! - Lunation cycles (mod 13)
//! - Nodal precession (mod 17)
//! - Metonic cycle (mod 19)
//! - Extended crypto/error correction (mod 23, 29, 31)
//! - Hexagonal symmetry/Saturn cycle (mod 37)
//! - Pentagonal/decimal harmonic (mod 41)
//! - Hex-heptagonal bridge (mod 43)
//! - Safe prime chain (mod 47)

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Available moduli with their semantic meanings and capabilities
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Modulus {
    /// Semantic axis: Stasis(0)/Flux(1)/Synthesis(2)
    Mod3 = 3,
    /// Verification buckets (base-6 mod-5)
    Mod5 = 5,
    /// Hexagonal symmetry, heptatonic, chakra (6+1), 7-EDO
    Mod7 = 7,
    /// Solar cycle (11-year), 11-EDO, decimal harmonic (10+1), safe prime
    Mod11 = 11,
    /// Lunation cycles (13 months), 13-EDO, zodiac
    Mod13 = 13,
    /// Nodal precession (18.6 yr ≈ 17.3), Fermat prime (2^4+1)
    Mod17 = 17,
    /// Metonic cycle (19 years = 235 lunations), 19-EDO
    Mod19 = 19,
    /// Extended crypto, 3-error correction
    Mod23 = 23,
    /// Lunar month (29.5 days), 29-EDO
    Mod29 = 29,
    /// Mersenne prime (2^5-1), fast binary mod, 31-EDO
    Mod31 = 31,
    /// Hexagonal symmetry (6^2+1), Saturn cycle, 37-EDO
    Mod37 = 37,
    /// Pentagonal symmetry (5×8+1), decimal harmonic (40+1), 41-EDO
    Mod41 = 41,
    /// Hex-heptagonal bridge (6×7+1), bridges 6-fold and 7-fold, 43-EDO
    Mod43 = 43,
    /// Safe prime chain (2×23+1), q=23 already in ladder, 47-EDO
    Mod47 = 47,
}

impl Modulus {
    pub const ALL: [Modulus; 14] = [
        Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11,
        Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23,
        Modulus::Mod29, Modulus::Mod31, Modulus::Mod37, Modulus::Mod41,
        Modulus::Mod43, Modulus::Mod47,
    ];

    pub fn value(&self) -> u32 {
        *self as u32
    }

    pub fn name(&self) -> &'static str {
        match self {
            Modulus::Mod3 => "semantic_axis",
            Modulus::Mod5 => "verification",
            Modulus::Mod7 => "hexagonal_heptatonic",
            Modulus::Mod11 => "solar_cycle",
            Modulus::Mod13 => "lunation_zodiac",
            Modulus::Mod17 => "nodal_precession",
            Modulus::Mod19 => "metonic_cycle",
            Modulus::Mod23 => "crypto_3error",
            Modulus::Mod29 => "lunar_month",
            Modulus::Mod31 => "mersenne_fast",
            Modulus::Mod37 => "saturn_hexagonal",
            Modulus::Mod41 => "pentagonal_decimal",
            Modulus::Mod43 => "hex_hept_bridge",
            Modulus::Mod47 => "safe_prime_chain",
        }
    }

    pub fn capabilities(&self) -> Vec<&'static str> {
        match self {
            Modulus::Mod3 => vec!["semantic_axis", "stasis_flux_synthesis", "akkada_classification"],
            Modulus::Mod5 => vec!["verification_buckets", "compressed_representation"],
            Modulus::Mod7 => vec!["hexagonal_symmetry", "heptatonic", "chakra", "7_edo", "6_fold"],
            Modulus::Mod11 => vec!["solar_cycle", "11_edo", "decimal_harmonic", "safe_prime_dh"],
            Modulus::Mod13 => vec!["lunation_cycles", "13_edo", "zodiac", "error_correction_1"],
            Modulus::Mod17 => vec!["nodal_precession", "fermat_prime", "17_edo", "fast_ntt"],
            Modulus::Mod19 => vec!["metonic_cycle", "19_edo", "eclipse_prediction"],
            Modulus::Mod23 => vec!["crypto_nonces", "3_error_correction", "safe_prime", "safe_prime_chain"],
            Modulus::Mod29 => vec!["lunar_month", "29_edo", "crypto_extended"],
            Modulus::Mod31 => vec!["mersenne_fast_mod", "31_edo", "binary_optimal", "4_error_correction"],
            Modulus::Mod37 => vec!["hexagonal_symmetry", "saturn_cycle", "37_edo", "6_fold_plus"],
            Modulus::Mod41 => vec!["pentagonal_symmetry", "decimal_harmonic_40", "41_edo", "5_fold_plus"],
            Modulus::Mod43 => vec!["hex_hept_bridge", "43_edo", "6_fold_7_fold"],
            Modulus::Mod47 => vec!["safe_prime_chain", "47_edo", "crypto_safe_47"],
        }
    }
}

/// A dynamic selection of moduli with computed properties
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrtSelection {
    pub moduli: Vec<Modulus>,
}

impl CrtSelection {
    /// Create from a list of moduli
    pub fn new(moduli: Vec<Modulus>) -> Self {
        let mut m = moduli;
        m.sort_by_key(|m| m.value());
        m.dedup();
        Self { moduli: m }
    }

    /// Create from modulus values (integers)
    pub fn from_values(values: &[u32]) -> Result<Self, String> {
        let mut moduli = Vec::new();
        for &v in values {
            let m = Modulus::ALL.iter()
                .find(|m| m.value() == v)
                .ok_or_else(|| format!("Unknown modulus: {}", v))?;
            moduli.push(*m);
        }
        Ok(Self::new(moduli))
    }

    /// Create from capability names (e.g., ["semantic_axis", "hexagonal_symmetry"])
    pub fn from_capabilities(capabilities: &[&str]) -> Self {
        let mut moduli = Vec::new();
        for &m in &Modulus::ALL {
            let caps = m.capabilities();
            if capabilities.iter().any(|c| caps.contains(c)) {
                moduli.push(m);
            }
        }
        Self::new(moduli)
    }

    /// Get the modulus values
    pub fn values(&self) -> Vec<u32> {
        self.moduli.iter().map(|m| m.value()).collect()
    }

    /// Product of all selected moduli
    pub fn product(&self) -> u64 {
        self.moduli.iter().map(|m| m.value() as u64).product()
    }

    /// Bit length of the product space
    pub fn bit_length(&self) -> u32 {
        self.product().ilog2() + 1
    }

    /// Number of moduli
    pub fn len(&self) -> usize {
        self.moduli.len()
    }

    pub fn is_empty(&self) -> bool {
        self.moduli.is_empty()
    }

    /// Error correction capability: can recover from k erasures
    /// Need n >= 2k + 1 for unique reconstruction => k = floor((n-1)/2)
    pub fn max_error_correction(&self) -> usize {
        self.len().saturating_sub(1) / 2
    }

    /// All capabilities enabled by this selection
    pub fn all_capabilities(&self) -> Vec<String> {
        let mut caps = Vec::new();
        for m in &self.moduli {
            caps.extend(m.capabilities().into_iter().map(String::from));
        }
        caps.sort();
        caps.dedup();
        caps
    }

    /// Tokenize text using only selected moduli (with default gematria map)
    pub fn tokenize(&self, text: &str) -> DynamicTokenizeResult {
        self.tokenize_with_map(text, &crate::gematria::GEMATRIA_MAP)
    }

    /// Tokenize with a custom gematria map
    pub fn tokenize_with_map<M: crate::gematria::GematriaMap>(&self, text: &str, map: &M) -> DynamicTokenizeResult {
        let mut tokens = Vec::with_capacity(text.len());
        let values = self.values();
        let mut residues: Vec<Vec<u8>> = (0..values.len()).map(|_| Vec::with_capacity(text.len())).collect();

        for ch in text.chars() {
            let val = map.get(ch);
            tokens.push(val);
            for (i, &modulus) in values.iter().enumerate() {
                residues[i].push((val % modulus) as u8);
            }
        }

        DynamicTokenizeResult {
            tokens,
            residues,
            selection: self.clone(),
        }
    }

    /// Check if a capability is enabled
    pub fn has_capability(&self, cap: &str) -> bool {
        self.moduli.iter().any(|m| m.capabilities().contains(&cap))
    }
}

impl Default for CrtSelection {
    fn default() -> Self {
        // Default: semantic + verification
        Self::new(vec![Modulus::Mod3, Modulus::Mod5])
    }
}

/// Result of tokenization with dynamic modulus selection
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamicTokenizeResult {
    pub tokens: Vec<u32>,
    /// residues[modulus_index][token_index]
    pub residues: Vec<Vec<u8>>,
    pub selection: CrtSelection,
}

impl DynamicTokenizeResult {
    /// Get residues for a specific modulus
    pub fn residues_for(&self, modulus: Modulus) -> Option<&[u8]> {
        let idx = self.selection.moduli.iter().position(|m| *m == modulus)?;
        Some(&self.residues[idx])
    }

    /// Get mod 3 semantic axis tokens
    pub fn mod3(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod3).map(|s| s.to_vec())
    }

    /// Get mod 5 verification buckets
    pub fn mod5(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod5).map(|s| s.to_vec())
    }

    /// Get mod 7 hexagonal symmetry tokens
    pub fn mod7(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod7).map(|s| s.to_vec())
    }

    /// Get mod 11 solar cycle tokens
    pub fn mod11(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod11).map(|s| s.to_vec())
    }

    /// Get mod 13 lunation tokens
    pub fn mod13(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod13).map(|s| s.to_vec())
    }

    /// Get mod 17 nodal precession tokens
    pub fn mod17(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod17).map(|s| s.to_vec())
    }

    /// Get mod 19 metonic tokens
    pub fn mod19(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod19).map(|s| s.to_vec())
    }

    /// Get mod 23 crypto tokens
    pub fn mod23(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod23).map(|s| s.to_vec())
    }

    /// Get mod 29 lunar tokens
    pub fn mod29(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod29).map(|s| s.to_vec())
    }

    /// Get mod 31 Mersenne tokens
    pub fn mod31(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod31).map(|s| s.to_vec())
    }

    /// Get mod 37 Saturn/hexagonal tokens
    pub fn mod37(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod37).map(|s| s.to_vec())
    }

    /// Get mod 41 pentagonal/decimal tokens
    pub fn mod41(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod41).map(|s| s.to_vec())
    }

    /// Get mod 43 hex-heptagonal bridge tokens
    pub fn mod43(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod43).map(|s| s.to_vec())
    }

    /// Get mod 47 safe prime chain tokens
    pub fn mod47(&self) -> Option<Vec<u8>> {
        self.residues_for(Modulus::Mod47).map(|s| s.to_vec())
    }
}

/// Preset selections for common use cases
pub mod presets {
    use super::*;

    /// Semantic axis only (minimal)
    pub fn semantic_only() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3])
    }

    /// Semantic + verification (default)
    pub fn semantic_verify() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5])
    }

    /// Hexagonal symmetry (3, 5, 7)
    pub fn hexagonal() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7])
    }

    /// Solar cycle + hexagonal (3, 5, 7, 11)
    pub fn solar_hexagonal() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11])
    }

    /// Standard with 1-error correction (3, 5, 7, 13)
    pub fn standard() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13])
    }

    /// Solar + standard (3, 5, 7, 11, 13)
    pub fn solar_standard() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11, Modulus::Mod13])
    }

    /// Astronomical: nodal + metonic + lunar (3, 5, 7, 13, 17, 19)
    pub fn astronomical() -> CrtSelection {
        CrtSelection::new(vec![
            Modulus::Mod3, Modulus::Mod5, Modulus::Mod7,
            Modulus::Mod13, Modulus::Mod17, Modulus::Mod19,
        ])
    }

    /// Crypto with 3-error correction (3, 5, 7, 13, 17, 19, 23)
    pub fn crypto() -> CrtSelection {
        CrtSelection::new(vec![
            Modulus::Mod3, Modulus::Mod5, Modulus::Mod7,
            Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23,
        ])
    }

    /// Extended crypto (3, 5, 7, 13, 17, 19, 23, 29)
    pub fn crypto_extended() -> CrtSelection {
        CrtSelection::new(vec![
            Modulus::Mod3, Modulus::Mod5, Modulus::Mod7,
            Modulus::Mod13, Modulus::Mod17, Modulus::Mod19,
            Modulus::Mod23, Modulus::Mod29,
        ])
    }

    /// Full with Mersenne fast-mod (all 10 moduli)
    pub fn full_mersenne() -> CrtSelection {
        CrtSelection::new(Modulus::ALL.to_vec())
    }

    /// Minimal for Q-Minsky: semantic + hexagonal + error correction
    pub fn qminsky_minimal() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13])
    }

    /// Q-Minsky with solar cycle
    pub fn qminsky_solar() -> CrtSelection {
        CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11, Modulus::Mod13])
    }

    /// Q-Minsky full astronomical
    pub fn qminsky_astronomical() -> CrtSelection {
        CrtSelection::new(vec![
            Modulus::Mod3, Modulus::Mod5, Modulus::Mod7,
            Modulus::Mod11, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_selection_creation() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7]);
        assert_eq!(sel.values(), vec![3, 5, 7]);
        assert_eq!(sel.product(), 105);
        assert_eq!(sel.bit_length(), 7);
    }

    #[test]
    fn test_from_capabilities() {
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "hexagonal_symmetry"]);
        assert!(sel.has_capability("semantic_axis"));
        assert!(sel.has_capability("hexagonal_symmetry"));
        assert_eq!(sel.values(), vec![3, 7, 37]); // Mod5 not needed for these caps
    }

    #[test]
    fn test_error_correction() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5]); // 2 moduli
        assert_eq!(sel.max_error_correction(), 0); // Need 3+ for correction

        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7]); // 3 moduli
        assert_eq!(sel.max_error_correction(), 1);

        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13]); // 4 moduli
        assert_eq!(sel.max_error_correction(), 1); // floor((4-1)/2) = 1

        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13, Modulus::Mod17]); // 5 moduli
        assert_eq!(sel.max_error_correction(), 2); // floor((5-1)/2) = 2
    }

    #[test]
    fn test_presets() {
        let hex = presets::hexagonal();
        assert_eq!(hex.values(), vec![3, 5, 7]);

        let astro = presets::astronomical();
        assert_eq!(astro.values(), vec![3, 5, 7, 13, 17, 19]);

        let crypto = presets::crypto();
        assert_eq!(crypto.max_error_correction(), 3); // floor((7-1)/2) = 3
        assert_eq!(crypto.bit_length(), 24);
    }

    #[test]
    fn test_tokenize_dynamic() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7]);
        let result = sel.tokenize("hello");
        assert_eq!(result.tokens.len(), 5);
        assert_eq!(result.residues.len(), 3);
        assert!(result.mod3().is_some());
        assert!(result.mod7().is_some());
        assert!(result.mod11().is_none());
    }

    #[test]
    fn test_mod13_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 4);
        assert!(result.mod13().is_some());
        let mod13 = result.mod13().unwrap();
        assert_eq!(mod13.len(), result.tokens.len());
        // Verify all residues are < 13
        for &r in &mod13 {
            assert!(r < 13, "mod13 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_standard_preset_includes_13() {
        let std = presets::standard();
        assert_eq!(std.values(), vec![3, 5, 7, 13]);
        assert_eq!(std.len(), 4);
        assert_eq!(std.product(), 1365);
        assert_eq!(std.bit_length(), 11);
        assert_eq!(std.max_error_correction(), 1); // 4 moduli = floor((4-1)/2) = 1
        assert!(std.has_capability("lunation_cycles"));
        assert!(std.has_capability("error_correction_1"));
    }

    #[test]
    fn test_solar_standard_preset() {
        let ss = presets::solar_standard();
        assert_eq!(ss.values(), vec![3, 5, 7, 11, 13]);
        assert_eq!(ss.len(), 5);
        assert_eq!(ss.product(), 15015);
        assert_eq!(ss.bit_length(), 14);
        assert_eq!(ss.max_error_correction(), 2); // 5 moduli = floor((5-1)/2) = 2
        assert!(ss.has_capability("solar_cycle"));
        assert!(ss.has_capability("lunation_cycles"));
    }

    #[test]
    fn test_capability_selection_includes_13() {
        // "lunation_cycles" capability should select Mod13
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "lunation_cycles"]);
        assert!(sel.moduli.contains(&Modulus::Mod13));
        assert_eq!(sel.values(), vec![3, 13]); // Only mod3 and mod13 needed

        // "error_correction_1" capability should select Mod13
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "error_correction_1"]);
        assert!(sel.moduli.contains(&Modulus::Mod13));
    }

    #[test]
    fn test_mod13_with_token_values() {
        // Test specific known token values mod 13
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod13]);
        let result = sel.tokenize("atq");
        let mod13 = result.mod13().unwrap();
        assert_eq!(mod13[0], 1 % 13);   // a = 1
        assert_eq!(mod13[1], 200 % 13); // t = 200 = 5 (mod 13)
        assert_eq!(mod13[2], 80 % 13);  // q = 80 = 2 (mod 13)
    }

    #[test]
    fn test_qminsky_presets_with_13() {
        let minimal = presets::qminsky_minimal();
        assert_eq!(minimal.values(), vec![3, 5, 7, 13]);

        let solar = presets::qminsky_solar();
        assert_eq!(solar.values(), vec![3, 5, 7, 11, 13]);

        let astro = presets::qminsky_astronomical();
        assert_eq!(astro.values(), vec![3, 5, 7, 11, 13, 17, 19]);
    }

    // ===== Mod17 (nodal precession, Fermat prime, fast NTT) =====

    #[test]
    fn test_mod17_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13, Modulus::Mod17]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 5);
        assert!(result.mod17().is_some());
        let mod17 = result.mod17().unwrap();
        assert_eq!(mod17.len(), result.tokens.len());
        // Verify all residues are < 17
        for &r in &mod17 {
            assert!(r < 17, "mod17 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_astronomical_preset_includes_17() {
        let astro = presets::astronomical();
        assert_eq!(astro.values(), vec![3, 5, 7, 13, 17, 19]);
        assert_eq!(astro.len(), 6);
        assert_eq!(astro.product(), 440_895); // 3*5*7*13*17*19
        assert_eq!(astro.bit_length(), 19); // 440895 is 19 bits
        assert_eq!(astro.max_error_correction(), 2); // 6 moduli = floor((6-1)/2) = 2
        assert!(astro.has_capability("nodal_precession"));
        assert!(astro.has_capability("fermat_prime"));
    }

    #[test]
    fn test_crypto_preset_includes_17() {
        let crypto = presets::crypto();
        assert_eq!(crypto.values(), vec![3, 5, 7, 13, 17, 19, 23]);
        assert!(crypto.has_capability("nodal_precession"));
        assert!(crypto.has_capability("fermat_prime"));
        assert!(crypto.has_capability("fast_ntt"));
    }

    #[test]
    fn test_capability_selection_includes_17() {
        // "nodal_precession" capability should select Mod17
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "nodal_precession"]);
        assert!(sel.moduli.contains(&Modulus::Mod17));
        assert_eq!(sel.values(), vec![3, 17]); // Only mod3 and mod17 needed

        // "fermat_prime" capability should select Mod17
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "fermat_prime"]);
        assert!(sel.moduli.contains(&Modulus::Mod17));
    }

    #[test]
    fn test_mod17_with_token_values() {
        // Test specific known token values mod 17
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod17]);
        let result = sel.tokenize("atq");
        let mod17 = result.mod17().unwrap();
        assert_eq!(mod17[0], 1 % 17);   // a = 1
        assert_eq!(mod17[1], 200 % 17); // t = 200 = 13 (mod 17)
        assert_eq!(mod17[2], 80 % 17);  // q = 80 = 12 (mod 17)
    }

    #[test]
    fn test_mod17_fermat_prime_property() {
        // 17 = 2^4 + 1 is a Fermat prime, enabling fast NTT
        // Verify the property
        assert_eq!(Modulus::Mod17.value(), 17);
        assert_eq!(17, (1 << 4) + 1); // 2^4 + 1 = 17
    }

    // ===== Mod19 (Metonic cycle, 19-EDO, eclipse prediction) =====

    #[test]
    fn test_mod19_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 6);
        assert!(result.mod19().is_some());
        let mod19 = result.mod19().unwrap();
        assert_eq!(mod19.len(), result.tokens.len());
        // Verify all residues are < 19
        for &r in &mod19 {
            assert!(r < 19, "mod19 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_astronomical_preset_includes_19() {
        let astro = presets::astronomical();
        assert_eq!(astro.values(), vec![3, 5, 7, 13, 17, 19]);
        assert!(astro.has_capability("metonic_cycle"));
        assert!(astro.has_capability("eclipse_prediction"));
        assert!(astro.has_capability("19_edo"));
    }

    #[test]
    fn test_crypto_preset_includes_19() {
        let crypto = presets::crypto();
        assert_eq!(crypto.values(), vec![3, 5, 7, 13, 17, 19, 23]);
        assert!(crypto.has_capability("metonic_cycle"));
        assert!(crypto.has_capability("19_edo"));
    }

    #[test]
    fn test_crypto_extended_preset_includes_19() {
        let crypto_ext = presets::crypto_extended();
        assert_eq!(crypto_ext.values(), vec![3, 5, 7, 13, 17, 19, 23, 29]);
        assert!(crypto_ext.has_capability("metonic_cycle"));
        assert!(crypto_ext.has_capability("lunar_month"));
    }

    #[test]
    fn test_capability_selection_includes_19() {
        // "metonic_cycle" capability should select Mod19
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "metonic_cycle"]);
        assert!(sel.moduli.contains(&Modulus::Mod19));
        assert_eq!(sel.values(), vec![3, 19]); // Only mod3 and mod19 needed

        // "19_edo" capability should select Mod19
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "19_edo"]);
        assert!(sel.moduli.contains(&Modulus::Mod19));
    }

    #[test]
    fn test_mod19_with_token_values() {
        // Test specific known token values mod 19
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod19]);
        let result = sel.tokenize("atq");
        let mod19 = result.mod19().unwrap();
        assert_eq!(mod19[0], 1 % 19);   // a = 1
        assert_eq!(mod19[1], 200 % 19); // t = 200 = 10 (mod 19)
        assert_eq!(mod19[2], 80 % 19);  // q = 80 = 4 (mod 19)
    }

    #[test]
    fn test_mod19_metonic_cycle_property() {
        // 19 years = 235 lunations (Metonic cycle)
        // 19 is also a prime enabling 19-EDO
        assert_eq!(Modulus::Mod19.value(), 19);
        // 19-year Metonic cycle: 235 synodic months ≈ 19 tropical years
    }

    // ===== Mod23 (crypto, safe prime, 3-error correction) =====

    #[test]
    fn test_mod23_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 7);
        assert!(result.mod23().is_some());
        let mod23 = result.mod23().unwrap();
        assert_eq!(mod23.len(), result.tokens.len());
        // Verify all residues are < 23
        for &r in &mod23 {
            assert!(r < 23, "mod23 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_crypto_preset_includes_23() {
        let crypto = presets::crypto();
        assert_eq!(crypto.values(), vec![3, 5, 7, 13, 17, 19, 23]);
        assert_eq!(crypto.len(), 7);
        assert_eq!(crypto.product(), 10_140_585);
        assert_eq!(crypto.bit_length(), 24);
        assert_eq!(crypto.max_error_correction(), 3); // 7 moduli = floor((7-1)/2) = 3
        assert!(crypto.has_capability("crypto_nonces"));
        assert!(crypto.has_capability("safe_prime"));
    }

    #[test]
    fn test_crypto_extended_preset_includes_23() {
        let crypto_ext = presets::crypto_extended();
        assert_eq!(crypto_ext.values(), vec![3, 5, 7, 13, 17, 19, 23, 29]);
        assert!(crypto_ext.has_capability("crypto_nonces"));
        assert!(crypto_ext.has_capability("lunar_month"));
    }

    #[test]
    fn test_full_mersenne_preset_includes_23() {
        let full = presets::full_mersenne();
        assert!(full.moduli.contains(&Modulus::Mod23));
        assert_eq!(full.len(), 14); // all 14 moduli
        assert_eq!(full.max_error_correction(), 6); // 14 moduli = floor((14-1)/2) = 6
    }

    #[test]
    fn test_capability_selection_includes_23() {
        // "crypto_nonces" capability should select Mod23
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "crypto_nonces"]);
        assert!(sel.moduli.contains(&Modulus::Mod23));
        assert_eq!(sel.values(), vec![3, 23]); // Only mod3 and mod23 needed

        // "safe_prime" capability should select Mod23
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "safe_prime"]);
        assert!(sel.moduli.contains(&Modulus::Mod23));
    }

    #[test]
    fn test_mod23_with_token_values() {
        // Test specific known token values mod 23
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod23]);
        let result = sel.tokenize("atq");
        let mod23 = result.mod23().unwrap();
        assert_eq!(mod23[0], 1 % 23);   // a = 1
        assert_eq!(mod23[1], 200 % 23); // t = 200 = 16 (mod 23)
        assert_eq!(mod23[2], 80 % 23);  // q = 80 = 11 (mod 23)
    }

    #[test]
    fn test_mod23_safe_prime_property() {
        // 23 = 2*11 + 1 is a safe prime (p = 2q + 1 where q=11 is prime)
        // This makes it useful for Diffie-Hellman and crypto
        assert_eq!(Modulus::Mod23.value(), 23);
        assert_eq!(23, 2 * 11 + 1);
        // 11 is also prime
    }

    // ===== Mod29 (lunar month, 29-EDO) =====

    #[test]
    fn test_mod29_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23, Modulus::Mod29]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 8);
        assert!(result.mod29().is_some());
        let mod29 = result.mod29().unwrap();
        assert_eq!(mod29.len(), result.tokens.len());
        // Verify all residues are < 29
        for &r in &mod29 {
            assert!(r < 29, "mod29 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_crypto_extended_preset_includes_29() {
        let crypto_ext = presets::crypto_extended();
        assert_eq!(crypto_ext.values(), vec![3, 5, 7, 13, 17, 19, 23, 29]);
        assert_eq!(crypto_ext.len(), 8);
        assert_eq!(crypto_ext.product(), 294_076_965);
        assert_eq!(crypto_ext.bit_length(), 29);
        assert_eq!(crypto_ext.max_error_correction(), 3); // 8 moduli = floor((8-1)/2) = 3
        assert!(crypto_ext.has_capability("crypto_nonces"));
        assert!(crypto_ext.has_capability("lunar_month"));
        assert!(crypto_ext.has_capability("29_edo"));
    }

    #[test]
    fn test_full_mersenne_preset_includes_29() {
        let full = presets::full_mersenne();
        assert!(full.moduli.contains(&Modulus::Mod29));
        assert_eq!(full.len(), 14); // all 14 moduli
        assert_eq!(full.max_error_correction(), 6); // 14 moduli = floor((14-1)/2) = 6
    }

    #[test]
    fn test_capability_selection_includes_29() {
        // "lunar_month" capability should select Mod29
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "lunar_month"]);
        assert!(sel.moduli.contains(&Modulus::Mod29));
        assert_eq!(sel.values(), vec![3, 29]); // Only mod3 and mod29 needed

        // "29_edo" capability should select Mod29
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "29_edo"]);
        assert!(sel.moduli.contains(&Modulus::Mod29));
    }

    #[test]
    fn test_mod29_with_token_values() {
        // Test specific known token values mod 29
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod29]);
        let result = sel.tokenize("atq");
        let mod29 = result.mod29().unwrap();
        assert_eq!(mod29[0], 1 % 29);   // a = 1
        assert_eq!(mod29[1], 200 % 29); // t = 200 = 26 (mod 29)
        assert_eq!(mod29[2], 80 % 29);  // q = 80 = 22 (mod 29)
    }

    #[test]
    fn test_mod29_lunar_month_property() {
        // 29.5 days ≈ lunar synodic month
        // 29 is also prime enabling 29-EDO
        assert_eq!(Modulus::Mod29.value(), 29);
        // Lunar synodic month ≈ 29.53 days
    }

    // ===== Mod31 (Mersenne prime, fast binary mod, 31-EDO) =====

    #[test]
    fn test_mod31_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23, Modulus::Mod29, Modulus::Mod31]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 10);
        assert!(result.mod31().is_some());
        let mod31 = result.mod31().unwrap();
        assert_eq!(mod31.len(), result.tokens.len());
        // Verify all residues are < 31
        for &r in &mod31 {
            assert!(r < 31, "mod31 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_full_mersenne_preset_includes_31() {
        let full = presets::full_mersenne();
        assert_eq!(full.values(), vec![3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]);
        assert_eq!(full.len(), 14);
        assert_eq!(full.product(), 307_444_891_294_245_705); // 3*5*7*11*13*17*19*23*29*31*37*41*43*47
        assert_eq!(full.bit_length(), 59); // 307 quadrillion = 59 bits
        assert_eq!(full.max_error_correction(), 6); // 14 moduli = floor((14-1)/2) = 6
        assert!(full.has_capability("mersenne_fast_mod"));
        assert!(full.has_capability("31_edo"));
        assert!(full.has_capability("binary_optimal"));
        assert!(full.has_capability("hexagonal_symmetry"));
        assert!(full.has_capability("saturn_cycle"));
        assert!(full.has_capability("37_edo"));
        assert!(full.has_capability("pentagonal_symmetry"));
        assert!(full.has_capability("hex_hept_bridge"));
        assert!(full.has_capability("safe_prime_chain"));
    }

    #[test]
    fn test_capability_selection_includes_31() {
        // "mersenne_fast_mod" capability should select Mod31
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "mersenne_fast_mod"]);
        assert!(sel.moduli.contains(&Modulus::Mod31));
        assert_eq!(sel.values(), vec![3, 31]); // Only mod3 and mod31 needed

        // "31_edo" capability should select Mod31
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "31_edo"]);
        assert!(sel.moduli.contains(&Modulus::Mod31));
    }

    #[test]
    fn test_mod31_with_token_values() {
        // Test specific known token values mod 31
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod31]);
        let result = sel.tokenize("atq");
        let mod31 = result.mod31().unwrap();
        assert_eq!(mod31[0], 1 % 31);   // a = 1
        assert_eq!(mod31[1], 200 % 31); // t = 200 = 14 (mod 31)
        assert_eq!(mod31[2], 80 % 31);  // q = 80 = 18 (mod 31)
    }

    #[test]
    fn test_mod31_mersenne_prime_property() {
        // 31 = 2^5 - 1 is a Mersenne prime
        // This enables fast modulo via: x % 31 = (x & 31) + (x >> 5) (with correction)
        assert_eq!(Modulus::Mod31.value(), 31);
        assert_eq!(31, (1 << 5) - 1); // 2^5 - 1 = 31
        // Mersenne primes allow efficient reduction on binary computers
    }

    // ===== Mod37 (hexagonal symmetry, Saturn cycle, 37-EDO) =====

    #[test]
    fn test_mod37_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23, Modulus::Mod29, Modulus::Mod31, Modulus::Mod37]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 11);
        assert!(result.mod37().is_some());
        let mod37 = result.mod37().unwrap();
        assert_eq!(mod37.len(), result.tokens.len());
        // Verify all residues are < 37
        for &r in &mod37 {
            assert!(r < 37, "mod37 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_full_mersenne_preset_includes_37() {
        // Test with custom selection including 37
        let sel = CrtSelection::from_values(&[3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]).unwrap();
        assert_eq!(sel.values(), vec![3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]);
        assert_eq!(sel.len(), 11);
        assert_eq!(sel.product(), 3_710_369_067_405); // 3*5*7*11*13*17*19*23*29*31*37
        assert_eq!(sel.bit_length(), 42); // ~3.7 trillion = 42 bits
        assert_eq!(sel.max_error_correction(), 5); // 11 moduli = floor((11-1)/2) = 5
        assert!(sel.has_capability("hexagonal_symmetry"));
        assert!(sel.has_capability("saturn_cycle"));
        assert!(sel.has_capability("37_edo"));
    }

    #[test]
    fn test_capability_selection_includes_37() {
        // "hexagonal_symmetry" capability should select Mod37 (in addition to Mod7)
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "hexagonal_symmetry"]);
        assert!(sel.moduli.contains(&Modulus::Mod37));
        // Should also have Mod7 for hexagonal_symmetry
        assert!(sel.moduli.contains(&Modulus::Mod7));

        // "saturn_cycle" capability should select Mod37
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "saturn_cycle"]);
        assert!(sel.moduli.contains(&Modulus::Mod37));
        assert_eq!(sel.values(), vec![3, 37]); // Only mod3 and mod37 needed

        // "37_edo" capability should select Mod37
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "37_edo"]);
        assert!(sel.moduli.contains(&Modulus::Mod37));
    }

    #[test]
    fn test_mod37_with_token_values() {
        // Test specific known token values mod 37
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod37]);
        let result = sel.tokenize("atq");
        let mod37 = result.mod37().unwrap();
        assert_eq!(mod37[0], 1 % 37);   // a = 1
        assert_eq!(mod37[1], 200 % 37); // t = 200 = 15 (mod 37)
        assert_eq!(mod37[2], 80 % 37);  // q = 80 = 6 (mod 37)
    }

    #[test]
    fn test_mod37_hexagonal_saturn_property() {
        // 37 = 6^2 + 1 (hexagonal number, centered hexagonal)
        // 37 years ≈ Saturn orbital period (29.5 years) * 1.25
        // 37 = 12*3 + 1 (dodecahedral symmetry)
        assert_eq!(Modulus::Mod37.value(), 37);
        assert_eq!(37, 6 * 6 + 1); // centered hexagonal number
        assert_eq!(37, 12 * 3 + 1); // 12*3+1 symmetry
    }

    // ===== Mod41 (pentagonal symmetry, decimal harmonic, 41-EDO) =====

    #[test]
    fn test_mod41_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23, Modulus::Mod29, Modulus::Mod31, Modulus::Mod37, Modulus::Mod41]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 12);
        assert!(result.mod41().is_some());
        let mod41 = result.mod41().unwrap();
        assert_eq!(mod41.len(), result.tokens.len());
        for &r in &mod41 {
            assert!(r < 41, "mod41 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_capability_selection_includes_41() {
        // "pentagonal_symmetry" capability should select Mod41
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "pentagonal_symmetry"]);
        assert!(sel.moduli.contains(&Modulus::Mod41));
        assert_eq!(sel.values(), vec![3, 41]); // Only mod3 and mod41 needed

        // "decimal_harmonic_40" capability should select Mod41
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "decimal_harmonic_40"]);
        assert!(sel.moduli.contains(&Modulus::Mod41));
    }

    #[test]
    fn test_mod41_with_token_values() {
        // Test specific known token values mod 41
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod41]);
        let result = sel.tokenize("atq");
        let mod41 = result.mod41().unwrap();
        assert_eq!(mod41[0], 1 % 41);   // a = 1
        assert_eq!(mod41[1], 200 % 41); // t = 200 = 36 (mod 41)
        assert_eq!(mod41[2], 80 % 41);  // q = 80 = 39 (mod 41)
    }

    #[test]
    fn test_mod41_pentagonal_decimal_property() {
        // 41 = 5×8 + 1 (pentagonal/decagonal symmetry)
        // 41 = 40 + 1 (decimal harmonic)
        assert_eq!(Modulus::Mod41.value(), 41);
        assert_eq!(41, 5 * 8 + 1); // 5×8+1 symmetry
        assert_eq!(41, 40 + 1); // decimal harmonic 40+1
    }

    // ===== Mod43 (hex-heptagonal bridge, 43-EDO) =====

    #[test]
    fn test_mod43_residues() {
        let sel = CrtSelection::new(vec![Modulus::Mod3, Modulus::Mod5, Modulus::Mod7, Modulus::Mod11, Modulus::Mod13, Modulus::Mod17, Modulus::Mod19, Modulus::Mod23, Modulus::Mod29, Modulus::Mod31, Modulus::Mod37, Modulus::Mod41, Modulus::Mod43]);
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 13);
        assert!(result.mod43().is_some());
        let mod43 = result.mod43().unwrap();
        assert_eq!(mod43.len(), result.tokens.len());
        for &r in &mod43 {
            assert!(r < 43, "mod43 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_capability_selection_includes_43() {
        // "hex_hept_bridge" capability should select Mod43
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "hex_hept_bridge"]);
        assert!(sel.moduli.contains(&Modulus::Mod43));
        assert_eq!(sel.values(), vec![3, 43]); // Only mod3 and mod43 needed

        // "6_fold_7_fold" capability should select Mod43
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "6_fold_7_fold"]);
        assert!(sel.moduli.contains(&Modulus::Mod43));
    }

    #[test]
    fn test_mod43_with_token_values() {
        // Test specific known token values mod 43
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod43]);
        let result = sel.tokenize("atq");
        let mod43 = result.mod43().unwrap();
        assert_eq!(mod43[0], 1 % 43);   // a = 1
        assert_eq!(mod43[1], 200 % 43); // t = 200 = 28 (mod 43)
        assert_eq!(mod43[2], 80 % 43);  // q = 80 = 37 (mod 43)
    }

    #[test]
    fn test_mod43_hex_hept_bridge_property() {
        // 43 = 6×7 + 1 (bridges hexagonal and heptatonic)
        assert_eq!(Modulus::Mod43.value(), 43);
        assert_eq!(43, 6 * 7 + 1); // bridges 6-fold and 7-fold
    }

    // ===== Mod47 (safe prime chain, 47-EDO) =====

    #[test]
    fn test_mod47_residues() {
        let sel = CrtSelection::new(Modulus::ALL.to_vec());
        let result = sel.tokenize("quantum Fourier transform");
        assert_eq!(result.residues.len(), 14);
        assert!(result.mod47().is_some());
        let mod47 = result.mod47().unwrap();
        assert_eq!(mod47.len(), result.tokens.len());
        for &r in &mod47 {
            assert!(r < 47, "mod47 residue out of range: {}", r);
        }
    }

    #[test]
    fn test_capability_selection_includes_47() {
        // "safe_prime_chain" capability should select Mod47
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "safe_prime_chain"]);
        assert!(sel.moduli.contains(&Modulus::Mod47));
        // Should also have Mod23 for the chain
        assert!(sel.moduli.contains(&Modulus::Mod23));

        // "crypto_safe_47" capability should select Mod47
        let sel = CrtSelection::from_capabilities(&["semantic_axis", "crypto_safe_47"]);
        assert!(sel.moduli.contains(&Modulus::Mod47));
    }

    #[test]
    fn test_mod47_with_token_values() {
        // Test specific known token values mod 47
        // "a" = 1, "t" = 200, "q" = 80
        let sel = CrtSelection::new(vec![Modulus::Mod47]);
        let result = sel.tokenize("atq");
        let mod47 = result.mod47().unwrap();
        assert_eq!(mod47[0], 1 % 47);   // a = 1
        assert_eq!(mod47[1], 200 % 47); // t = 200 = 12 (mod 47)
        assert_eq!(mod47[2], 80 % 47);  // q = 80 = 33 (mod 47)
    }

    #[test]
    fn test_mod47_safe_prime_chain_property() {
        // 47 = 2×23 + 1 (safe prime, q=23 which is also in ladder)
        // This extends the safe prime chain: 23 → 47
        assert_eq!(Modulus::Mod47.value(), 47);
        assert_eq!(47, 2 * 23 + 1);
        // 23 is also a safe prime (2×11+1)
        // Chain: 11 → 23 → 47
    }
}