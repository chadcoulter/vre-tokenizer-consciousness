//! WASM bindings for Consciousness Register - Simplified for wasm-bindgen compatibility
//!
//! This module uses JsValue for all returns to avoid Copy trait issues with complex types.

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;
#[cfg(feature = "wasm")]
use serde::{Serialize, Deserialize};
#[cfg(feature = "wasm")]
use serde_wasm_bindgen;
#[cfg(feature = "wasm")]
use std::collections::{HashMap, HashSet};
#[cfg(feature = "wasm")]
use rand::{Rng, SeedableRng, rngs::StdRng};

// Import internal types
use crate::consciousness::{ConsciousnessRegister, C64, ConceptNode, ConceptEdge, RelationType, GraphPattern, ConsciousnessMetrics};
use crate::qminsky::{QminskyInterface, QSeedingBranch};
use photonic_vre::VREGematriaInterface;

// ============================================================================
// Simple Serializable Types (primitive types only)
// ============================================================================

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmC64 {
    pub re: f64,
    pub im: f64,
}

#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl WasmC64 {
    #[wasm_bindgen(constructor)]
    pub fn new(re: f64, im: f64) -> WasmC64 { WasmC64 { re, im } }
    pub fn zero() -> WasmC64 { WasmC64 { re: 0.0, im: 0.0 } }
    pub fn one() -> WasmC64 { WasmC64 { re: 1.0, im: 0.0 } }
    pub fn norm(&self) -> f64 { (self.re * self.re + self.im * self.im).sqrt() }
    pub fn norm_sqr(&self) -> f64 { self.re * self.re + self.im * self.im }
}

#[cfg(feature = "wasm")]
impl From<WasmC64> for crate::consciousness::C64 {
    fn from(w: WasmC64) -> Self {
        crate::consciousness::C64::new(w.re, w.im)
    }
}

#[cfg(feature = "wasm")]
impl From<crate::consciousness::C64> for WasmC64 {
    fn from(c: crate::consciousness::C64) -> Self {
        Self { re: c.re, im: c.im }
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmRelationType {
    pub variant: String,
    pub custom: Option<u8>,
}

#[cfg(feature = "wasm")]
impl From<WasmRelationType> for crate::consciousness::RelationType {
    fn from(w: WasmRelationType) -> Self {
        match w.variant.as_str() {
            "Similarity" => crate::consciousness::RelationType::Similarity,
            "Causes" => crate::consciousness::RelationType::Causes,
            "Composes" => crate::consciousness::RelationType::Composes,
            "Analogous" => crate::consciousness::RelationType::Analogous,
            "Contrasts" => crate::consciousness::RelationType::Contrasts,
            "Cooccurs" => crate::consciousness::RelationType::Cooccurs,
            _ => crate::consciousness::RelationType::Custom(w.custom.unwrap_or(0)),
        }
    }
}

#[cfg(feature = "wasm")]
impl From<crate::consciousness::RelationType> for WasmRelationType {
    fn from(r: crate::consciousness::RelationType) -> Self {
        let variant = match r {
            crate::consciousness::RelationType::Similarity => "Similarity",
            crate::consciousness::RelationType::Causes => "Causes",
            crate::consciousness::RelationType::Composes => "Composes",
            crate::consciousness::RelationType::Analogous => "Analogous",
            crate::consciousness::RelationType::Contrasts => "Contrasts",
            crate::consciousness::RelationType::Cooccurs => "Cooccurs",
            crate::consciousness::RelationType::Custom(v) => return WasmRelationType { variant: "Custom".into(), custom: Some(v) },
        };
        WasmRelationType { variant: variant.into(), custom: None }
    }
}

// Simple structs without tuples
#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmConceptNode {
    pub id: usize,
    pub label: String,
    pub vre_embedding: Vec<u64>,
    pub semantic_axis: u8,
    pub amplitude: WasmC64,
    pub activation_history_timestamps: Vec<u64>,
    pub activation_history_magnitudes: Vec<f64>,
}

#[cfg(feature = "wasm")]
impl From<WasmConceptNode> for crate::consciousness::ConceptNode {
    fn from(w: WasmConceptNode) -> Self {
        let mut history = Vec::new();
        for (ts, mag) in w.activation_history_timestamps.into_iter().zip(w.activation_history_magnitudes.into_iter()) {
            history.push((ts, mag));
        }
        crate::consciousness::ConceptNode {
            id: w.id,
            label: w.label,
            vre_embedding: w.vre_embedding,
            semantic_axis: w.semantic_axis,
            amplitude: w.amplitude.into(),
            activation_history: history,
            metadata: HashMap::new(),
        }
    }
}

#[cfg(feature = "wasm")]
impl From<crate::consciousness::ConceptNode> for WasmConceptNode {
    fn from(n: crate::consciousness::ConceptNode) -> Self {
        let (timestamps, magnitudes): (Vec<u64>, Vec<f64>) = n.activation_history.into_iter().unzip();
        Self {
            id: n.id,
            label: n.label,
            vre_embedding: n.vre_embedding,
            semantic_axis: n.semantic_axis,
            amplitude: n.amplitude.into(),
            activation_history_timestamps: timestamps,
            activation_history_magnitudes: magnitudes,
        }
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmConceptEdge {
    pub source: usize,
    pub target: usize,
    pub relation: WasmRelationType,
    pub weight: f64,
    pub confidence: f64,
    pub created_at: u64,
    pub last_activated: u64,
    pub activation_count: u64,
}

#[cfg(feature = "wasm")]
impl From<WasmConceptEdge> for crate::consciousness::ConceptEdge {
    fn from(w: WasmConceptEdge) -> Self {
        crate::consciousness::ConceptEdge {
            source: w.source,
            target: w.target,
            relation: w.relation.into(),
            weight: w.weight,
            confidence: w.confidence,
            created_at: w.created_at,
            last_activated: w.last_activated,
            activation_count: w.activation_count,
            metadata: HashMap::new(),
        }
    }
}

#[cfg(feature = "wasm")]
impl From<crate::consciousness::ConceptEdge> for WasmConceptEdge {
    fn from(e: crate::consciousness::ConceptEdge) -> Self {
        Self {
            source: e.source,
            target: e.target,
            relation: e.relation.into(),
            weight: e.weight,
            confidence: e.confidence,
            created_at: e.created_at,
            last_activated: e.last_activated,
            activation_count: e.activation_count,
        }
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmGraphPattern {
    pub id: usize,
    pub name: String,
    pub node_templates: Vec<String>,
    pub edge_sources: Vec<usize>,
    pub edge_targets: Vec<usize>,
    pub edge_relations: Vec<WasmRelationType>,
    pub occurrences: u64,
    pub last_matched: u64,
    pub strength: f64,
}

#[cfg(feature = "wasm")]
impl From<WasmGraphPattern> for crate::consciousness::GraphPattern {
    fn from(w: WasmGraphPattern) -> Self {
        let edge_templates = w.edge_sources.into_iter()
            .zip(w.edge_targets.into_iter())
            .zip(w.edge_relations.into_iter())
            .map(|((s, t), r)| (s, t, r.into()))
            .collect();
        crate::consciousness::GraphPattern {
            id: w.id,
            name: w.name,
            node_templates: w.node_templates,
            edge_templates,
            occurrences: w.occurrences,
            last_matched: w.last_matched,
            strength: w.strength,
        }
    }
}

#[cfg(feature = "wasm")]
impl From<crate::consciousness::GraphPattern> for WasmGraphPattern {
    fn from(p: crate::consciousness::GraphPattern) -> Self {
        let edge_data: Vec<(usize, usize, WasmRelationType)> = p.edge_templates.into_iter()
            .map(|(s, t, r)| (s, t, r.into()))
            .collect();
        let sources: Vec<usize> = edge_data.iter().map(|(s, _, _)| *s).collect();
        let targets: Vec<usize> = edge_data.iter().map(|(_, t, _)| *t).collect();
        let relations: Vec<WasmRelationType> = edge_data.into_iter().map(|(_, _, r)| r).collect();
        Self {
            id: p.id,
            name: p.name,
            node_templates: p.node_templates,
            edge_sources: sources,
            edge_targets: targets,
            edge_relations: relations,
            occurrences: p.occurrences,
            last_matched: p.last_matched,
            strength: p.strength,
        }
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmConsciousnessMetrics {
    pub node_count: usize,
    pub edge_count: usize,
    pub avg_degree: f64,
    pub clustering_coefficient: f64,
    pub pattern_count: usize,
    pub total_activation: f64,
    pub timestamp: u64,
}

#[cfg(feature = "wasm")]
impl From<crate::consciousness::ConsciousnessMetrics> for WasmConsciousnessMetrics {
    fn from(m: crate::consciousness::ConsciousnessMetrics) -> Self {
        Self {
            node_count: m.node_count,
            edge_count: m.edge_count,
            avg_degree: m.avg_degree,
            clustering_coefficient: m.clustering_coefficient,
            pattern_count: m.pattern_count,
            total_activation: m.total_activation,
            timestamp: m.timestamp,
        }
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmActivatedConcept {
    pub id: usize,
    pub activation: f64,
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmQSeedingBranch {
    pub branch_id: usize,
    pub phase: f64,
    pub probability: f64,
    pub value: u32,
    pub vre_axis: u8,
}

#[cfg(feature = "wasm")]
impl From<crate::qminsky::QSeedingBranch> for WasmQSeedingBranch {
    fn from(b: crate::qminsky::QSeedingBranch) -> Self {
        Self {
            branch_id: b.branch_id,
            phase: b.phase,
            probability: b.probability,
            value: b.value,
            vre_axis: 0, // Not available in original struct
        }
    }
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmDreamTrace {
    pub seed_concept: usize,
    pub activated_path_ids: Vec<usize>,
    pub activated_path_activations: Vec<f64>,
    pub timestamp: u64,
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmConceptProcessingResult {
    pub concept: String,
    pub concept_id: usize,
    pub cache_key: String,
    pub semantic_axis: u8,
    pub activated_concepts: Vec<WasmActivatedConcept>,
    pub q_seeding_branches: Vec<WasmQSeedingBranch>,
    pub new_patterns: Vec<WasmGraphPattern>,
    pub metrics: WasmConsciousnessMetrics,
}

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WasmQueryResult {
    pub query: String,
    pub match_ids: Vec<usize>,
    pub match_scores: Vec<usize>,
    pub match_nodes: Vec<WasmConceptNode>,
    pub subgraph_nodes: Vec<WasmConceptNode>,
    pub subgraph_edges: Vec<WasmConceptEdge>,
}

// ============================================================================
// WASM Consciousness Register
// ============================================================================

#[cfg(feature = "wasm")]
#[wasm_bindgen(getter_with_clone)]
pub struct WasmConsciousnessRegister {
    inner: crate::consciousness::ConsciousnessRegister,
    vre_interface: photonic_vre::VREGematriaInterface,
    qminsky: crate::qminsky::QminskyInterface,
}

#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl WasmConsciousnessRegister {
    #[wasm_bindgen(constructor)]
    pub fn new(max_nodes: usize, seed: u64) -> WasmConsciousnessRegister {
        let inner = crate::consciousness::ConsciousnessRegister::new(max_nodes, seed);
        let vre_interface = photonic_vre::VREGematriaInterface::new(false);
        let qminsky = crate::qminsky::QminskyInterface::with_seed(256, 8, seed);
        WasmConsciousnessRegister { inner, vre_interface, qminsky }
    }

    pub fn add_concept(&mut self, label: String, vre_tokens: Vec<u64>) -> Result<usize, JsValue> {
        self.inner.add_concept(label, &vre_tokens).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn relate(&mut self, source: usize, target: usize, relation: WasmRelationType, weight: f64) -> Result<(), JsValue> {
        self.inner.relate(source, target, relation.into(), weight).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn activate_concept(&mut self, concept_id: usize, initial_activation: f64, spread_depth: usize) -> Result<JsValue, JsValue> {
        let result = self.inner.activate_concept(concept_id, initial_activation, spread_depth)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let wasm_result: Vec<WasmActivatedConcept> = result.into_iter()
            .map(|(id, act)| WasmActivatedConcept { id, activation: act })
            .collect();
        serde_wasm_bindgen::to_value(&wasm_result).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn detect_patterns(&mut self, min_occurrences: u64) -> Result<JsValue, JsValue> {
        let patterns = self.inner.detect_patterns(min_occurrences);
        let wasm_patterns: Vec<WasmGraphPattern> = patterns.into_iter().map(Into::into).collect();
        serde_wasm_bindgen::to_value(&wasm_patterns).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn find_path(&mut self, from: usize, to: usize, max_depth: usize) -> Result<JsValue, JsValue> {
        let path = self.inner.find_path(from, to, max_depth).unwrap_or_default();
        serde_wasm_bindgen::to_value(&path).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn get_metrics(&self) -> Result<JsValue, JsValue> {
        let metrics = self.inner.metrics();
        serde_wasm_bindgen::to_value(&WasmConsciousnessMetrics::from(metrics)).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn get_nodes(&self) -> Result<JsValue, JsValue> {
        let nodes: Vec<WasmConceptNode> = self.inner.nodes.values().cloned().map(Into::into).collect();
        serde_wasm_bindgen::to_value(&nodes).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn get_edges(&self) -> Result<JsValue, JsValue> {
        let edges: Vec<WasmConceptEdge> = self.inner.edges.values().cloned().map(Into::into).collect();
        serde_wasm_bindgen::to_value(&edges).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn get_patterns(&self) -> Result<JsValue, JsValue> {
        let patterns: Vec<WasmGraphPattern> = self.inner.patterns.iter().cloned().map(Into::into).collect();
        serde_wasm_bindgen::to_value(&patterns).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn decay(&mut self) {
        self.inner.decay();
    }

    // Full VRE → Consciousness → Q-Minsky pipeline
    pub fn process_concept(&mut self, concept: String) -> Result<JsValue, JsValue> {
        // Catch any panics and return as proper errors
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let vre_result = self.vre_interface.proactive_tokenize(&concept);
            let cache_key = vre_result.cache_key.clone();
            let semantic_axis = vre_result.semantic_axis.dominant_axis;
            
            let tokens_u64: Vec<u64> = vre_result.qminsky_params.first_tokens.iter().map(|&x| x as u64).collect();
            let concept_id = self.inner.add_concept(concept.clone(), &tokens_u64)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            
            let existing_ids: Vec<usize> = self.inner.nodes.keys().copied().collect();
            for existing_id in existing_ids {
                if existing_id == concept_id { continue; }
                let similarity = self.inner.nodes[&existing_id].similarity(&self.inner.nodes[&concept_id]);
                if similarity > 0.3 {
                    let rel_type = match semantic_axis {
                        0 => crate::consciousness::RelationType::Similarity,
                        1 => crate::consciousness::RelationType::Causes,
                        2 => crate::consciousness::RelationType::Composes,
                        _ => crate::consciousness::RelationType::Cooccurs,
                    };
                    let _ = self.inner.relate(concept_id, existing_id, rel_type, similarity);
                }
            }
            
            let activated = self.inner.activate_concept(concept_id, 1.0, 2)
                .map_err(|e| JsValue::from_str(&e.to_string()))?;
            let wasm_activated: Vec<WasmActivatedConcept> = activated.into_iter()
                .map(|(id, act)| WasmActivatedConcept { id, activation: act })
                .collect();
            
            let q_seeding = self.qminsky.q_seeding(3, None);
            let wasm_branches: Vec<WasmQSeedingBranch> = q_seeding.branches.into_iter().map(Into::into).collect();
            
            let new_patterns = self.inner.detect_patterns(2);
            let wasm_patterns: Vec<WasmGraphPattern> = new_patterns.into_iter().map(Into::into).collect();
            
            self.inner.decay();
            
            let metrics = self.inner.metrics();
            
            let result = WasmConceptProcessingResult {
                concept,
                concept_id,
                cache_key,
                semantic_axis,
                activated_concepts: wasm_activated,
                q_seeding_branches: wasm_branches,
                new_patterns: wasm_patterns,
                metrics: WasmConsciousnessMetrics::from(metrics),
            };
            
            serde_wasm_bindgen::to_value(&result).map_err(|e| JsValue::from_str(&e.to_string()))
        }));
        
        match result {
            Ok(inner_result) => inner_result,
            Err(panic_payload) => {
                let msg = if let Some(s) = panic_payload.downcast_ref::<String>() {
                    s.clone()
                } else if let Some(s) = panic_payload.downcast_ref::<&str>() {
                    s.to_string()
                } else {
                    "Unknown panic".to_string()
                };
                Err(JsValue::from_str(&format!("Rust panic: {}", msg)))
            }
        }
    }

    pub fn query(&self, query: String) -> Result<JsValue, JsValue> {
        let vre_result = self.vre_interface.proactive_tokenize(&query);
        let tokens = &vre_result.qminsky_params.first_tokens;
        
        let mut matches = Vec::new();
        for (id, node) in &self.inner.nodes {
            let mut score = 0;
            let min_len = tokens.len().min(node.vre_embedding.len());
            for i in 0..min_len {
                if tokens[i] as u64 == node.vre_embedding[i] { score += 1; }
            }
            if score > 0 {
                matches.push((*id, score, node.clone()));
            }
        }
        matches.sort_by(|a, b| b.1.cmp(&a.1));
        
        let top_ids: Vec<usize> = matches.iter().take(5).map(|(id, _, _)| *id).collect();
        let (subgraph_nodes, subgraph_edges) = self.inner.induced_subgraph(&top_ids);
        
        let wasm_nodes: Vec<WasmConceptNode> = subgraph_nodes.into_iter().map(Into::into).collect();
        let wasm_edges: Vec<WasmConceptEdge> = subgraph_edges.into_iter().map(Into::into).collect();
        
        let result = WasmQueryResult {
            query,
            match_ids: matches.iter().take(10).map(|(id, _, _)| *id).collect(),
            match_scores: matches.iter().take(10).map(|(_, score, _)| *score).collect(),
            match_nodes: matches.iter().take(10).map(|(_, _, node)| node.clone().into()).collect(),
            subgraph_nodes: wasm_nodes,
            subgraph_edges: wasm_edges,
        };
        
        serde_wasm_bindgen::to_value(&result).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn dream_cycle(&mut self, cycles: usize) -> Result<JsValue, JsValue> {
        let traces = self.inner.dream_cycle(cycles);
        let wasm_traces: Vec<WasmDreamTrace> = traces.into_iter().map(|t| WasmDreamTrace {
            seed_concept: t.seed_concept,
            activated_path_ids: t.activated_path.iter().map(|(id, _)| *id).collect(),
            activated_path_activations: t.activated_path.iter().map(|(_, act)| *act).collect(),
            timestamp: t.timestamp,
        }).collect();
        
        serde_wasm_bindgen::to_value(&wasm_traces).map_err(|e| JsValue::from_str(&e.to_string()))
    }
}

// ============================================================================
// WASM Module Exports
// ============================================================================

#[cfg(feature = "wasm")]
#[wasm_bindgen]
pub fn wasm_consciousness_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[cfg(feature = "wasm")]
#[wasm_bindgen]
pub fn wasm_consciousness_log(message: &str) {
    web_sys::console::log_1(&message.into());
}