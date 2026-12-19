use crate::semantic::{semantic_axis, SemanticAxis, AxisName};
use crate::cache::cache_key;
use crate::qminsky::{qminsky_params, QMinskyParams};
use crate::tokenize::{tokenize, TokenizeResult};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

/// Full proactive reasoning tokenization result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProactiveTokenization {
    pub concept: String,
    pub timestamp: String,  // ISO 8601
    pub semantic_axis: SemanticAxis,
    pub cache_key: String,
    pub qminsky_params: QMinskyParams,
    pub provenance: String,  // "FALLBACK" or "MCP"
    pub tokenize_result: TokenizeResult,
}

/// Proactive reasoning tokenization (required at each reasoning step)
pub fn proactive_tokenize(concept: &str) -> ProactiveTokenization {
    proactive_tokenize_with_options(concept, None)
}

/// Proactive tokenization with custom n_levels
pub fn proactive_tokenize_with_options(concept: &str, n_levels: Option<usize>) -> ProactiveTokenization {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let datetime = chrono::DateTime::from_timestamp(timestamp as i64, 0)
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        .unwrap_or_else(|| "unknown".to_string());

    ProactiveTokenization {
        concept: concept.to_string(),
        timestamp: datetime,
        semantic_axis: semantic_axis(concept),
        cache_key: crate::cache::cache_key(concept, None),
        qminsky_params: crate::qminsky::qminsky_params(concept, n_levels.unwrap_or(256)),
        provenance: "FALLBACK".to_string(),
        tokenize_result: tokenize(concept),
    }
}

/// Batch proactive tokenization
pub fn batch_proactive_tokenize(concepts: &[&str], n_levels: Option<usize>) -> Vec<ProactiveTokenization> {
    concepts.iter().map(|c| proactive_tokenize_with_options(c, n_levels)).collect()
}

/// Proactive tokenization with custom timestamp
pub fn proactive_tokenize_at(concept: &str, timestamp: SystemTime, n_levels: Option<usize>) -> ProactiveTokenization {
    let datetime = chrono::DateTime::<chrono::Utc>::from(timestamp)
        .format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string();

    ProactiveTokenization {
        concept: concept.to_string(),
        timestamp: datetime,
        semantic_axis: semantic_axis(concept),
        cache_key: crate::cache::cache_key(concept, None),
        qminsky_params: crate::qminsky::qminsky_params(concept, n_levels.unwrap_or(256)),
        provenance: "FALLBACK".to_string(),
        tokenize_result: tokenize(concept),
    }
}