use crate::tokenize::{tokenize, TokenizeResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Mod-3 semantic axis names
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum AxisName {
    Stasis = 0,
    Flux = 1,
    Synthesis = 2,
}

impl AxisName {
    pub fn from_u8(n: u8) -> Self {
        match n % 3 {
            0 => AxisName::Stasis,
            1 => AxisName::Flux,
            _ => AxisName::Synthesis,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            AxisName::Stasis => "Stasis",
            AxisName::Flux => "Flux",
            AxisName::Synthesis => "Synthesis",
        }
    }
}

/// Semantic axis classification result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticAxis {
    pub text: String,
    pub raw_tokens: Vec<u32>,
    pub mod3_tokens: Vec<u8>,
    pub bucket_counts: HashMap<u8, usize>,
    pub dominant_axis: u8,
    pub dominant_axis_name: String,
    pub stasis_count: usize,
    pub flux_count: usize,
    pub synthesis_count: usize,
}

impl SemanticAxis {
    pub fn dominant_axis_enum(&self) -> AxisName {
        AxisName::from_u8(self.dominant_axis)
    }

    pub fn is_stasis(&self) -> bool {
        self.dominant_axis == 0
    }

    pub fn is_flux(&self) -> bool {
        self.dominant_axis == 1
    }

    pub fn is_synthesis(&self) -> bool {
        self.dominant_axis == 2
    }
}

/// Compute mod-3 semantic axis classification for a concept
pub fn semantic_axis(text: &str) -> SemanticAxis {
    use crate::tokenize::tokenize;
    let result = tokenize(text);
    let raw_tokens = result.tokens;
    let mod3_tokens: Vec<u8> = raw_tokens.iter().map(|&t| (t % 3) as u8).collect();

    let mut counts = HashMap::new();
    for &m in &mod3_tokens {
        *counts.entry(m).or_insert(0) += 1;
    }

    let dominant_axis = counts.iter()
        .max_by_key(|(&axis, &count)| (count, 2u8.saturating_sub(axis)))
        .map(|(&axis, _)| axis)
        .unwrap_or(0);

    let stasis_count = counts.get(&0).copied().unwrap_or(0);
    let flux_count = counts.get(&1).copied().unwrap_or(0);
    let synthesis_count = counts.get(&2).copied().unwrap_or(0);

    SemanticAxis {
        text: text.to_string(),
        raw_tokens,
        mod3_tokens,
        bucket_counts: counts,
        dominant_axis,
        dominant_axis_name: AxisName::from_u8(dominant_axis).as_str().to_string(),
        stasis_count,
        flux_count,
        synthesis_count,
    }
}

/// Compute mod-3 axis for a list of tokens
pub fn mod3_axis(tokens: &[u32]) -> Vec<u8> {
    tokens.iter().map(|&t| (t % 3) as u8).collect()
}

/// Get dominant axis from tokens
pub fn dominant_axis(tokens: &[u32]) -> (u8, AxisName) {
    let mod3 = mod3_axis(tokens);
    let mut counts = HashMap::new();
    for &m in &mod3 {
        *counts.entry(m).or_insert(0) += 1;
    }
    let dominant = counts.iter()
        .max_by_key(|(&axis, &count)| (count, 2u8.saturating_sub(axis)))
        .map(|(&axis, _)| axis)
        .unwrap_or(0);
    (dominant, AxisName::from_u8(dominant))
}