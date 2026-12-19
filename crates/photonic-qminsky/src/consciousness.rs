//! Consciousness Register for Q-Minsky
//!
//! Extends the Q-Minsky virtual machine with a graph-pattern register that
//! maintains relationship metadata, activation histories, and structural patterns.
//! This register operates alongside the counter/control registers, providing
//! a semantic-graph layer for machine intelligence exploration.
//!
//! Key concepts:
//! - **Concept Nodes**: Entities with semantic embeddings (from VRE tokenization)
//! - **Relationship Edges**: Weighted, typed connections with temporal metadata
//! - **Activation Patterns**: Superposition of graph states via quantum amplitudes
//! - **Memory Traces**: Persistent activation histories for learning/recall
//! - **Graph Operators**: Traversal, clustering, pattern matching as quantum operations

use crate::error::{QminskyError, Result};
use crate::qminsky::{QminskyInterface, QSeedingBranch};
use nalgebra::DMatrix;
use num_complex::Complex64;
use rand::Rng;
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Serializable wrapper for Complex64
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl From<Complex64> for C64 {
    fn from(c: Complex64) -> Self {
        Self { re: c.re, im: c.im }
    }
}

impl From<C64> for Complex64 {
    fn from(c: C64) -> Self {
        Complex64::new(c.re, c.im)
    }
}

impl C64 {
    pub fn new(re: f64, im: f64) -> Self { Self { re, im } }
    pub fn zero() -> Self { Self { re: 0.0, im: 0.0 } }
    pub fn one() -> Self { Self { re: 1.0, im: 0.0 } }
    pub fn norm(&self) -> f64 { (self.re * self.re + self.im * self.im).sqrt() }
    pub fn norm_sqr(&self) -> f64 { self.re * self.re + self.im * self.im }
    pub fn mul(&self, other: &C64) -> C64 {
        C64::new(self.re * other.re - self.im * other.im, self.re * other.im + self.im * other.re)
    }
    pub fn add(&self, other: &C64) -> C64 {
        C64::new(self.re + other.re, self.im + other.im)
    }
    pub fn scale(&self, s: f64) -> C64 {
        C64::new(self.re * s, self.im * s)
    }
    pub fn from_polar(r: f64, theta: f64) -> Self {
        C64::new(r * theta.cos(), r * theta.sin())
    }
}

/// Type of relationship between concepts
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationType {
    /// Semantic similarity (cosine distance in VRE space)
    Similarity,
    /// Causal/temporal precedence
    Causes,
    /// Compositional (part-of, made-of)
    Composes,
    /// Analogical mapping
    Analogous,
    /// Contrast/opposition
    Contrasts,
    /// Contextual co-occurrence
    Cooccurs,
    /// User-defined
    Custom(u8),
}

/// A concept node in the consciousness graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptNode {
    /// Unique identifier
    pub id: usize,
    /// Human-readable label
    pub label: String,
    /// VRE semantic embedding (CRT residues at multiple moduli)
    pub vre_embedding: Vec<u64>,
    /// Semantic axis (Stasis=0, Flux=1, Synthesis=2)
    pub semantic_axis: u8,
    /// Activation amplitude (quantum) - serializable wrapper
    pub amplitude: C64,
    /// Activation history (temporal trace)
    pub activation_history: Vec<(u64, f64)>, // (timestamp, magnitude)
    /// Metadata
    pub metadata: HashMap<String, serde_json::Value>,
}

impl ConceptNode {
    pub fn new(id: usize, label: String, vre_embedding: Vec<u64>) -> Self {
        let semantic_axis = (vre_embedding.first().copied().unwrap_or(0) % 3) as u8;
        Self {
            id,
            label,
            vre_embedding,
            semantic_axis,
            amplitude: C64::zero(),
            activation_history: Vec::new(),
            metadata: HashMap::new(),
        }
    }

    /// Update activation with timestamp
    pub fn activate(&mut self, timestamp: u64, amplitude: C64) {
        self.amplitude = amplitude;
        let mag = amplitude.norm();
        self.activation_history.push((timestamp, mag));
        if self.activation_history.len() > 1000 {
            self.activation_history.drain(0..self.activation_history.len() - 1000);
        }
    }

    /// Get current activation magnitude
    pub fn activation_magnitude(&self) -> f64 {
        self.amplitude.norm()
    }

    /// Semantic similarity to another node (based on VRE embedding overlap)
    pub fn similarity(&self, other: &ConceptNode) -> f64 {
        let mut matches = 0;
        let mut total = 0;
        for (a, b) in self.vre_embedding.iter().zip(other.vre_embedding.iter()) {
            total += 1;
            if a == b { matches += 1; }
        }
        if total == 0 { 0.0 } else { matches as f64 / total as f64 }
    }
}

/// Edge in the consciousness graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptEdge {
    pub source: usize,
    pub target: usize,
    pub relation: RelationType,
    pub weight: f64,
    pub confidence: f64,
    pub created_at: u64,
    pub last_activated: u64,
    pub activation_count: u64,
    pub metadata: HashMap<String, serde_json::Value>,
}

impl ConceptEdge {
    pub fn new(source: usize, target: usize, relation: RelationType, weight: f64, timestamp: u64) -> Self {
        Self {
            source,
            target,
            relation,
            weight: weight.clamp(0.0, 1.0),
            confidence: 0.5,
            created_at: timestamp,
            last_activated: timestamp,
            activation_count: 0,
            metadata: HashMap::new(),
        }
    }

    /// Activate this edge (strengthen with use)
    pub fn activate(&mut self, timestamp: u64, hebbian_rate: f64) {
        self.last_activated = timestamp;
        self.activation_count += 1;
        self.weight = (self.weight + hebbian_rate * (1.0 - self.weight)).min(1.0);
        self.confidence = (self.confidence + 0.01 * (1.0 - self.confidence)).min(1.0);
    }

    /// Decay edge (forgetting)
    pub fn decay(&mut self, decay_rate: f64) {
        self.weight *= 1.0 - decay_rate;
        self.confidence *= 1.0 - decay_rate * 0.5;
    }
}

/// Graph pattern - a recurring subgraph structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphPattern {
    pub id: usize,
    pub name: String,
    /// Node template (labels/types to match)
    pub node_templates: Vec<String>,
    /// Edge template (relations to match)
    pub edge_templates: Vec<(usize, usize, RelationType)>,
    /// Match count
    pub occurrences: u64,
    /// Last matched timestamp
    pub last_matched: u64,
    /// Strength of pattern (0-1)
    pub strength: f64,
}

/// Consciousness Register - graph-pattern layer for Q-Minsky
#[derive(Debug, Clone)]
pub struct ConsciousnessRegister {
    /// Concept nodes indexed by ID
    pub nodes: HashMap<usize, ConceptNode>,
    /// Edges indexed by (source, target, relation)
    pub edges: HashMap<(usize, usize, RelationType), ConceptEdge>,
    /// Adjacency for fast traversal
    pub adjacency: HashMap<usize, HashSet<usize>>,
    /// Reverse adjacency
    pub reverse_adjacency: HashMap<usize, HashSet<usize>>,
    /// Discovered patterns
    pub patterns: Vec<GraphPattern>,
    /// Global timestamp
    pub timestamp: u64,
    /// Quantum superposition over graph states
    pub graph_amplitudes: Vec<C64>,
    /// Current graph state index in superposition
    pub current_state: usize,
    /// Maximum nodes
    pub max_nodes: usize,
    /// Hebbian learning rate
    pub hebbian_rate: f64,
    /// Decay rate for forgetting
    pub decay_rate: f64,
    /// Pattern detection threshold
    pub pattern_threshold: f64,
    /// RNG
    pub rng: StdRng,
}

impl ConsciousnessRegister {
    /// Create new consciousness register
    pub fn new(max_nodes: usize, seed: u64) -> Self {
        Self {
            nodes: HashMap::new(),
            edges: HashMap::new(),
            adjacency: HashMap::new(),
            reverse_adjacency: HashMap::new(),
            patterns: Vec::new(),
            timestamp: 0,
            graph_amplitudes: vec![C64::one()],
            current_state: 0,
            max_nodes,
            hebbian_rate: 0.1,
            decay_rate: 0.001,
            pattern_threshold: 0.7,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Add a concept from VRE tokenization
    pub fn add_concept(&mut self, label: String, vre_tokens: &[u64]) -> Result<usize> {
        if self.nodes.len() >= self.max_nodes {
            return Err(QminskyError::QminskyRegister("Max nodes reached".into()));
        }

        let id = self.nodes.len();
        let mut node = ConceptNode::new(id, label, vre_tokens.to_vec());
        node.activate(self.timestamp, C64::one());
        self.nodes.insert(id, node);
        self.adjacency.insert(id, HashSet::new());
        self.reverse_adjacency.insert(id, HashSet::new());
        Ok(id)
    }

    /// Add or strengthen a relationship
    pub fn relate(&mut self, source: usize, target: usize, relation: RelationType, weight: f64) -> Result<()> {
        if !self.nodes.contains_key(&source) || !self.nodes.contains_key(&target) {
            return Err(QminskyError::QminskyRegister("Node not found".into()));
        }

        let key = (source, target, relation);
        self.timestamp += 1;

        if let Some(edge) = self.edges.get_mut(&key) {
            edge.activate(self.timestamp, self.hebbian_rate);
        } else {
            let mut edge = ConceptEdge::new(source, target, relation, weight, self.timestamp);
            self.edges.insert(key, edge);
            self.adjacency.entry(source).or_default().insert(target);
            self.reverse_adjacency.entry(target).or_default().insert(source);
        }

        if let Some(node) = self.nodes.get_mut(&source) {
            node.activate(self.timestamp, C64::one());
        }
        if let Some(node) = self.nodes.get_mut(&target) {
            node.activate(self.timestamp, C64::one());
        }

        Ok(())
    }

    /// Activate a concept and propagate through graph (spreading activation)
    pub fn activate_concept(&mut self, concept_id: usize, initial_activation: f64, spread_depth: usize) -> Result<Vec<(usize, f64)>> {
        if !self.nodes.contains_key(&concept_id) {
            return Err(QminskyError::QminskyRegister("Concept not found".into()));
        }

        self.timestamp += 1;
        let mut activated = Vec::new();
        let mut current_frontier = vec![(concept_id, initial_activation)];
        let mut visited = HashSet::new();
        visited.insert(concept_id);

        for depth in 0..spread_depth {
            let mut next_frontier = Vec::new();
            let decay = 0.5_f64.powi(depth as i32);

            for (node_id, activation) in current_frontier {
                let effective_activation = activation * decay;
                if effective_activation < 0.01 { continue; }

                if let Some(node) = self.nodes.get_mut(&node_id) {
                    node.activate(self.timestamp, C64::new(effective_activation, 0.0));
                }
                activated.push((node_id, effective_activation));

                if let Some(neighbors) = self.adjacency.get(&node_id) {
                    for &neighbor in neighbors {
                        if !visited.contains(&neighbor) {
                            visited.insert(neighbor);
                            let edge_weight = self.edges
                                .iter()
                                .find(|((s, t, _), _)| *s == node_id && *t == neighbor)
                                .map(|(_, e)| e.weight)
                                .unwrap_or(0.5);
                            next_frontier.push((neighbor, effective_activation * edge_weight));
                        }
                    }
                }
            }
            current_frontier = next_frontier;
            if current_frontier.is_empty() { break; }
        }

        Ok(activated)
    }

    /// Detect recurring patterns in the graph
    pub fn detect_patterns(&mut self, min_occurrences: u64) -> Vec<GraphPattern> {
        let mut new_patterns = Vec::new();

        // Triangle patterns (3-cliques) with same relation type
        for &a in self.nodes.keys() {
            let neighbors_a = self.adjacency.get(&a).cloned().unwrap_or_default();
            for &b in &neighbors_a {
                if b <= a { continue; }
                let neighbors_b = self.adjacency.get(&b).cloned().unwrap_or_default();
                for &c in &neighbors_b {
                    if c <= b { continue; }
                    let neighbors_c = self.adjacency.get(&c).cloned().unwrap_or_default();
                    if neighbors_c.contains(&a) {
                        let relations: Vec<RelationType> = self.edges.iter()
                            .filter_map(|((s, t, r), _)| {
                                if (*s == a && *t == b) || (*s == b && *t == a) ||
                                   (*s == b && *t == c) || (*s == c && *t == b) ||
                                   (*s == c && *t == a) || (*s == a && *t == c) {
                                    Some(*r)
                                } else { None }
                            })
                            .collect();
                        if relations.len() == 3 && relations[0] == relations[1] && relations[1] == relations[2] {
                            let pattern_name = format!("Triangle_{:?}", relations[0]);
                            if let Some(pattern) = self.patterns.iter_mut().find(|p| p.name == pattern_name) {
                                pattern.occurrences += 1;
                                pattern.last_matched = self.timestamp;
                                pattern.strength = (pattern.strength + 0.1).min(1.0);
                            } else {
                                new_patterns.push(GraphPattern {
                                    id: self.patterns.len() + new_patterns.len(),
                                    name: pattern_name,
                                    node_templates: vec!["*".into(); 3],
                                    edge_templates: vec![(0, 1, relations[0]), (1, 2, relations[1]), (2, 0, relations[2])],
                                    occurrences: 1,
                                    last_matched: self.timestamp,
                                    strength: 0.5,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Star patterns (hub-and-spoke)
        for &hub in self.nodes.keys() {
            let neighbors = self.adjacency.get(&hub).cloned().unwrap_or_default();
            if neighbors.len() >= 3 {
                let relations: HashMap<RelationType, usize> = self.edges.iter()
                    .filter_map(|((s, t, r), _)| {
                        if *s == hub || *t == hub { Some(*r) } else { None }
                    })
                    .fold(HashMap::new(), |mut acc, rel| {
                        *acc.entry(rel).or_insert(0) += 1;
                        acc
                    });
                for (rel, count) in relations {
                    if count >= 3 {
                        let pattern_name = format!("Star_{:?}_x{}", rel, count);
                        if let Some(pattern) = self.patterns.iter_mut().find(|p| p.name == pattern_name) {
                            pattern.occurrences += 1;
                            pattern.last_matched = self.timestamp;
                            pattern.strength = (pattern.strength + 0.05).min(1.0);
                        } else {
                            let mut templates = Vec::new();
                            for _ in 0..count {
                                templates.push("hub".into());
                                templates.push("spoke".into());
                            }
                            new_patterns.push(GraphPattern {
                                id: self.patterns.len() + new_patterns.len(),
                                name: pattern_name,
                                node_templates: templates,
                                edge_templates: (0..count).map(|i| (0, i + 1, rel)).collect(),
                                occurrences: 1,
                                last_matched: self.timestamp,
                                strength: 0.4,
                            });
                        }
                    }
                }
            }
        }

        self.patterns.extend(new_patterns.clone());
        self.patterns.retain(|p| p.strength >= self.pattern_threshold || p.occurrences >= min_occurrences);
        new_patterns
    }

    /// Apply decay to all edges (forgetting)
    pub fn decay(&mut self) {
        self.edges.values_mut().for_each(|e| e.decay(self.decay_rate));
        self.edges.retain(|(s, t, _r), e| {
            if e.weight < 0.01 {
                self.adjacency.get_mut(s).map(|n| n.remove(t));
                self.reverse_adjacency.get_mut(t).map(|n| n.remove(s));
                false
            } else { true }
        });
    }

    /// Get subgraph induced by a set of nodes
    pub fn induced_subgraph(&self, node_ids: &[usize]) -> (Vec<ConceptNode>, Vec<ConceptEdge>) {
        let nodes: Vec<ConceptNode> = node_ids.iter()
            .filter_map(|id| self.nodes.get(id).cloned())
            .collect();
        let edges: Vec<ConceptEdge> = self.edges.iter()
            .filter_map(|((s, t, _r), e)| {
                if node_ids.contains(s) && node_ids.contains(t) {
                    Some(e.clone())
                } else { None }
            })
            .collect();
        (nodes, edges)
    }

    /// Find path between two concepts (BFS with semantic weighting)
    pub fn find_path(&self, from: usize, to: usize, max_depth: usize) -> Option<Vec<usize>> {
        if from == to { return Some(vec![from]); }
        
        let mut queue = std::collections::VecDeque::new();
        let mut visited = HashSet::new();
        let mut parent = HashMap::new();
        
        queue.push_back((from, 0));
        visited.insert(from);
        
        while let Some((current, depth)) = queue.pop_front() {
            if depth >= max_depth { continue; }
            
            if let Some(neighbors) = self.adjacency.get(&current) {
                for &next in neighbors {
                    if !visited.contains(&next) {
                        visited.insert(next);
                        parent.insert(next, current);
                        if next == to {
                            let mut path = vec![to];
                            let mut curr = to;
                            while let Some(&p) = parent.get(&curr) {
                                path.push(p);
                                curr = p;
                            }
                            path.reverse();
                            return Some(path);
                        }
                        queue.push_back((next, depth + 1));
                    }
                }
            }
        }
        None
    }

    /// Compute graph metrics
    pub fn metrics(&self) -> ConsciousnessMetrics {
        let node_count = self.nodes.len();
        let edge_count = self.edges.len();
        
        let avg_degree = if node_count > 0 {
            edge_count as f64 * 2.0 / node_count as f64
        } else { 0.0 };
        
        let clustering = self.compute_clustering();
        let pattern_count = self.patterns.len();
        let total_activation: f64 = self.nodes.values().map(|n| n.activation_magnitude()).sum();
        
        ConsciousnessMetrics {
            node_count,
            edge_count,
            avg_degree,
            clustering_coefficient: clustering,
            pattern_count,
            total_activation,
            timestamp: self.timestamp,
        }
    }

    fn compute_clustering(&self) -> f64 {
        let mut total_clustering = 0.0;
        let mut nodes_with_neighbors = 0;
        
        for &node in self.nodes.keys() {
            let neighbors = self.adjacency.get(&node).cloned().unwrap_or_default();
            let k = neighbors.len();
            if k < 2 { continue; }
            
            let mut triangles = 0;
            let neighbor_vec: Vec<_> = neighbors.iter().cloned().collect();
            for i in 0..neighbor_vec.len() {
                for j in i+1..neighbor_vec.len() {
                    if self.adjacency.get(&neighbor_vec[i]).map_or(false, |n| n.contains(&neighbor_vec[j])) {
                        triangles += 1;
                    }
                }
            }
            
            let possible = k * (k - 1) / 2;
            if possible > 0 {
                total_clustering += triangles as f64 / possible as f64;
                nodes_with_neighbors += 1;
            }
        }
        
        if nodes_with_neighbors > 0 {
            total_clustering / nodes_with_neighbors as f64
        } else { 0.0 }
    }

    /// Create quantum superposition of graph states
    pub fn create_superposition(&mut self, _states: Vec<ConsciousnessRegister>) {
        // Placeholder for superposition framework
    }

    /// Measure graph state (collapse superposition)
    pub fn measure_graph_state(&mut self) -> usize {
        let probs: Vec<f64> = self.graph_amplitudes.iter().map(|c| c.norm_sqr()).collect();
        let sum: f64 = probs.iter().sum();
        let probs: Vec<f64> = probs.iter().map(|p| p / sum).collect();
        
        let mut cumsum = 0.0;
        let r: f64 = self.rng.gen();
        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if r <= cumsum {
                self.current_state = i;
                return i;
            }
        }
        self.graph_amplitudes.len() - 1
    }

    /// Dream cycle - random activation propagation for consolidation
    pub fn dream_cycle(&mut self, cycles: usize) -> Vec<DreamTrace> {
        let mut traces = Vec::new();
        for _ in 0..cycles {
            if self.nodes.is_empty() { break; }
            
            let active_nodes: Vec<_> = self.nodes.iter()
                .filter(|(_, n)| n.activation_magnitude() > 0.1)
                .map(|(id, _)| *id)
                .collect();
            
            if active_nodes.is_empty() { break; }
            
            let start = active_nodes[self.rng.gen_range(0..active_nodes.len())];
            let activated = self.activate_concept(start, 0.5, 3).ok().unwrap_or_default();
            
            traces.push(DreamTrace {
                seed_concept: start,
                activated_path: activated,
                timestamp: self.timestamp,
            });
        }
        traces
    }
}

/// Metrics for consciousness register
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsciousnessMetrics {
    pub node_count: usize,
    pub edge_count: usize,
    pub avg_degree: f64,
    pub clustering_coefficient: f64,
    pub pattern_count: usize,
    pub total_activation: f64,
    pub timestamp: u64,
}

/// Extended Q-Minsky interface with consciousness register
pub struct ConsciousQminskyInterface {
    pub qminsky: QminskyInterface,
    pub consciousness: ConsciousnessRegister,
    pub vre_interface: photonic_vre::VREGematriaInterface,
}

impl ConsciousQminskyInterface {
    pub fn new(n_levels: usize, ctl_bits: usize, max_concepts: usize, seed: u64) -> Self {
        Self {
            qminsky: QminskyInterface::with_seed(n_levels, ctl_bits, seed),
            consciousness: ConsciousnessRegister::new(max_concepts, seed),
            vre_interface: photonic_vre::VREGematriaInterface::new(false),
        }
    }

    /// Process a concept through VRE → Consciousness → Q-Minsky pipeline
    pub fn process_concept(&mut self, concept: &str) -> Result<ConceptProcessingResult> {
        // 1. VRE tokenization
        let vre_result = self.vre_interface.proactive_tokenize(concept);
        let cache_key = vre_result.cache_key.clone();
        let semantic_axis = vre_result.semantic_axis.dominant_axis;
        
        // 2. Add to consciousness graph
        let concept_id = self.consciousness.add_concept(
            concept.to_string(),
            &vre_result.qminsky_params.first_tokens.iter().map(|&x| x as u64).collect::<Vec<_>>()
        )?;
        
        // 3. Relate to existing concepts based on semantic similarity
        let tokens = &vre_result.qminsky_params.first_tokens;
        let existing_ids: Vec<usize> = self.consciousness.nodes.keys().copied().collect();
        for existing_id in existing_ids {
            if existing_id == concept_id { continue; }
            let similarity = self.consciousness.nodes[&existing_id].similarity(
                &self.consciousness.nodes[&concept_id]
            );
            if similarity > 0.3 {
                let rel_type = match semantic_axis {
                    0 => RelationType::Similarity,
                    1 => RelationType::Causes,
                    2 => RelationType::Composes,
                    _ => RelationType::Cooccurs,
                };
                self.consciousness.relate(concept_id, existing_id, rel_type, similarity)?;
            }
        }
        
        // 4. Activate in consciousness (spreading activation)
        let activated = self.consciousness.activate_concept(concept_id, 1.0, 2)?;
        
        // 5. Q-Seeding influenced by consciousness state
        let branch_points = 3;
        let q_seeding = self.qminsky.q_seeding(branch_points, None);
        
        // 6. Detect patterns
        let new_patterns = self.consciousness.detect_patterns(2);
        
        // 7. Apply decay
        self.consciousness.decay();
        
        let metrics = self.consciousness.metrics();
        
        Ok(ConceptProcessingResult {
            concept: concept.to_string(),
            concept_id,
            cache_key,
            semantic_axis,
            activated_concepts: activated,
            q_seeding_branches: q_seeding.branches,
            new_patterns,
            metrics,
        })
    }

    /// Query the consciousness graph
    pub fn query(&self, query: &str) -> Result<QueryResult> {
        let vre_result = self.vre_interface.proactive_tokenize(query);
        let tokens = &vre_result.qminsky_params.first_tokens;
        
        let mut matches = Vec::new();
        for (id, node) in &self.consciousness.nodes {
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
        let (subgraph_nodes, subgraph_edges) = self.consciousness.induced_subgraph(&top_ids);
        
        Ok(QueryResult {
            query: query.to_string(),
            matches: matches.into_iter().take(10).collect(),
            subgraph_nodes,
            subgraph_edges,
        })
    }

    /// Dream cycle - random activation propagation for consolidation
    pub fn dream_cycle(&mut self, cycles: usize) -> Vec<DreamTrace> {
        let mut traces = Vec::new();
        for _ in 0..cycles {
            if self.consciousness.nodes.is_empty() { break; }
            
            let active_nodes: Vec<_> = self.consciousness.nodes.iter()
                .filter(|(_, n)| n.activation_magnitude() > 0.1)
                .map(|(id, _)| *id)
                .collect();
            
            if active_nodes.is_empty() { break; }
            
            let start = active_nodes[self.consciousness.rng.gen_range(0..active_nodes.len())];
            let activated = self.consciousness.activate_concept(start, 0.5, 3).ok().unwrap_or_default();
            
            traces.push(DreamTrace {
                seed_concept: start,
                activated_path: activated,
                timestamp: self.consciousness.timestamp,
            });
        }
        traces
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConceptProcessingResult {
    pub concept: String,
    pub concept_id: usize,
    pub cache_key: String,
    pub semantic_axis: u8,
    pub activated_concepts: Vec<(usize, f64)>,
    pub q_seeding_branches: Vec<QSeedingBranch>,
    pub new_patterns: Vec<GraphPattern>,
    pub metrics: ConsciousnessMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    pub query: String,
    pub matches: Vec<(usize, usize, ConceptNode)>,
    pub subgraph_nodes: Vec<ConceptNode>,
    pub subgraph_edges: Vec<ConceptEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamTrace {
    pub seed_concept: usize,
    pub activated_path: Vec<(usize, f64)>,
    pub timestamp: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_consciousness_register_creation() {
        let reg = ConsciousnessRegister::new(100, 42);
        assert_eq!(reg.nodes.len(), 0);
        assert_eq!(reg.max_nodes, 100);
    }

    #[test]
    fn test_add_concept() {
        let mut reg = ConsciousnessRegister::new(100, 42);
        let id = reg.add_concept("quantum".to_string(), &[1, 2, 3, 4]).unwrap();
        assert_eq!(id, 0);
        assert_eq!(reg.nodes.len(), 1);
    }

    #[test]
    fn test_relate_concepts() {
        let mut reg = ConsciousnessRegister::new(100, 42);
        let a = reg.add_concept("A".to_string(), &[1, 2]).unwrap();
        let b = reg.add_concept("B".to_string(), &[1, 3]).unwrap();
        reg.relate(a, b, RelationType::Similarity, 0.8).unwrap();
        assert_eq!(reg.edges.len(), 1);
    }

    #[test]
    fn test_spreading_activation() {
        let mut reg = ConsciousnessRegister::new(100, 42);
        let a = reg.add_concept("A".to_string(), &[1]).unwrap();
        let b = reg.add_concept("B".to_string(), &[2]).unwrap();
        let c = reg.add_concept("C".to_string(), &[3]).unwrap();
        reg.relate(a, b, RelationType::Similarity, 0.9).unwrap();
        reg.relate(b, c, RelationType::Similarity, 0.8).unwrap();
        
        let activated = reg.activate_concept(a, 1.0, 2).unwrap();
        assert!(!activated.is_empty());
        assert!(activated.iter().any(|(id, _)| *id == b));
    }

    #[test]
    fn test_pattern_detection() {
        let mut reg = ConsciousnessRegister::new(100, 42);
        let a = reg.add_concept("A".to_string(), &[1]).unwrap();
        let b = reg.add_concept("B".to_string(), &[1]).unwrap();
        let c = reg.add_concept("C".to_string(), &[1]).unwrap();
        reg.relate(a, b, RelationType::Similarity, 0.9).unwrap();
        reg.relate(b, c, RelationType::Similarity, 0.9).unwrap();
        reg.relate(c, a, RelationType::Similarity, 0.9).unwrap();
        
        let patterns = reg.detect_patterns(1);
        assert!(!patterns.is_empty());
        assert!(patterns.iter().any(|p| p.name.contains("Triangle")));
    }

    #[test]
    fn test_conscious_qminsky() {
        let mut interface = ConsciousQminskyInterface::new(256, 8, 5000, 42);
        let result = interface.process_concept("quantum entanglement").unwrap();
        assert_eq!(result.concept, "quantum entanglement");
        assert!(result.concept_id < 5000);
    }

    #[test]
    fn test_dream_cycle() {
        let mut interface = ConsciousQminskyInterface::new(256, 8, 5000, 42);
        interface.process_concept("memory").unwrap();
        interface.process_concept("recall").unwrap();
        let traces = interface.dream_cycle(3);
        assert!(!traces.is_empty());
    }
}