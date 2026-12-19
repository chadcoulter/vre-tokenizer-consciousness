//! VRE-Driven Q-Minsky Driver
//!
//! Uses VRE gematria tokenization to drive Q-Minsky register programs
//! on the photonic register machine.

use crate::error::{QminskyError, Result};
use crate::qminsky::{QminskyInterface, QSeedingBranch, QSeedingResult};
use crate::photonic_bridge::{PhotonicQminskyBridge, PhotonicRegisterView, QminskySnapshot};
use photonic_vre::{VREGematriaInterface, ProactiveTokenization, QMinskyParams};
use photonic_compute::PhaseRegisters;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for VRE-driven Q-Minsky
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VreDrivenConfig {
    /// Number of photonic registers
    pub n_photonic_regs: usize,
    /// Number of Q-Minsky levels
    pub n_qminsky_levels: usize,
    /// Q-Minsky control bits
    pub n_qminsky_ctl_bits: usize,
    /// Use MCP for VRE (vs fallback)
    pub use_vre_mcp: bool,
    /// Seed for reproducibility
    pub seed: u64,
}

impl Default for VreDrivenConfig {
    fn default() -> Self {
        Self {
            n_photonic_regs: 8,
            n_qminsky_levels: 256,
            n_qminsky_ctl_bits: 8,
            use_vre_mcp: false,
            seed: 42,
        }
    }
}

/// VRE-driven Q-Minsky driver
pub struct VreQminskyDriver {
    pub vre: VREGematriaInterface,
    pub bridge: PhotonicQminskyBridge,
    pub qminsky: QminskyInterface,
    pub config: VreDrivenConfig,
    /// Experiment history
    pub history: Vec<VreDrivenExperimentResult>,
}

impl VreQminskyDriver {
    /// Create new driver with config
    pub fn new(vre: VREGematriaInterface, bridge: PhotonicQminskyBridge) -> Self {
        let config = VreDrivenConfig::default();
        let qminsky = QminskyInterface::with_seed(
            config.n_qminsky_levels,
            config.n_qminsky_ctl_bits,
            config.seed,
        );
        
        Self {
            vre,
            bridge,
            qminsky,
            config,
            history: Vec::new(),
        }
    }

    /// Create with custom config
    pub fn with_config(vre: VREGematriaInterface, bridge: PhotonicQminskyBridge, config: VreDrivenConfig) -> Self {
        let qminsky = QminskyInterface::with_seed(
            config.n_qminsky_levels,
            config.n_qminsky_ctl_bits,
            config.seed,
        );
        
        Self {
            vre,
            bridge,
            qminsky,
            config,
            history: Vec::new(),
        }
    }

    /// Run a full experiment driven by a concept
    pub fn run_concept_experiment(&mut self, concept: &str, branch_points: usize) -> Result<VreDrivenExperimentResult> {
        // 1. Proactive VRE tokenization
        let proactive = self.vre.proactive_tokenize(concept);
        let vre_axis = proactive.semantic_axis.dominant_axis as u8;
        let vre_axis_name = proactive.semantic_axis.dominant_axis_name.clone();
        let vre_cache_key = proactive.cache_key.clone();
        let qminsky_params = proactive.qminsky_params.clone();

        // 2. Map VRE axis to initial photonic register phases
        self.initialize_photonic_from_vre(&proactive)?;

        // 3. Run VRE-guided Q-Seeding
        let q_seeding_result = self.q_seeding_vre_guided(concept, branch_points)?;

        // 4. Run phase estimation on each photonic register
        let mut photonic_changes = Vec::new();
        for i in 0..self.bridge.n_photonic() {
            let before = self.bridge.photonic_regs.get(i);
            let estimated_phase = self.bridge.phase_estimation(i, self.config.n_qminsky_ctl_bits)?;
            let after = self.bridge.photonic_regs.get(i);
            
            photonic_changes.push(PhotonicRegisterChange {
                reg_index: i,
                theta_before: before.theta,
                theta_after: after.theta,
                phi_before: before.phi,
                phi_after: after.phi,
                step: after.step,
                token: after.token,
            });
        }

        // 5. Run quantum walk using first photonic register as coin
        let walk_dist = self.bridge.quantum_walk(0, 10)?;

        let result = VreDrivenExperimentResult {
            concept: concept.to_string(),
            vre_axis,
            vre_axis_name,
            vre_cache_key,
            qminsky_branches: q_seeding_result.branches.into_iter().map(|b| QminskyBranch {
                branch_id: b.branch_id,
                phase: b.phase,
                probability: b.probability,
                value: b.value,
                vre_axis,
            }).collect(),
            photonic_register_changes: photonic_changes,
            success: true,
        };

        self.history.push(result.clone());
        Ok(result)
    }

    /// Initialize photonic registers from VRE proactive tokenization
    fn initialize_photonic_from_vre(&mut self, proactive: &photonic_vre::ProactiveTokenization) -> Result<()> {
        let axis = proactive.semantic_axis.dominant_axis;
        let axis_phase = axis as f64 * 2.0 * std::f64::consts::PI / 3.0; // Stasis=0, Flux=2π/3, Synthesis=4π/3
        
        // Set first photonic register phi based on VRE axis
        let base_phi = axis_phase.to_degrees();
        self.bridge.photonic_regs.set(0, None, Some(base_phi), Some(0), Some(0));
        
        // Set remaining registers with spread based on VRE tokens
        let tokens = &proactive.qminsky_params.first_tokens;
        for i in 1..self.bridge.n_photonic() {
            let token_val = tokens.get(i % tokens.len()).copied().unwrap_or(0) as f64;
            let phi = base_phi + (token_val % 360.0);
            let theta = 180.0 + (token_val % 90.0) - 45.0; // ±45 around 180
            self.bridge.photonic_regs.set(i, Some(theta), Some(phi), Some(0), Some(i as i64));
        }

        Ok(())
    }

    /// VRE-guided Q-Seeding (cos² gated with VRE axis bias)
    pub fn q_seeding_vre_guided(&mut self, concept: &str, branch_points: usize) -> Result<QSeedingResult> {
        let proactive = self.vre.proactive_tokenize(concept);
        let axis = proactive.semantic_axis.dominant_axis;
        let axis_phase = axis as f64 * 2.0 * std::f64::consts::PI / 3.0;

        let mut branches = Vec::new();
        for i in 0..branch_points {
            let phase = if i == 0 {
                axis_phase
            } else {
                // Adaptive sampling around axis phase
                let spread = std::f64::consts::PI / 6.0; // ±30°
                axis_phase + self.qminsky.registers.rng.gen_range(-spread..spread)
            };

            let prob = (phase.cos().powi(2) + 1.0) / 2.0; // cos² gate
            let value = if self.qminsky.registers.rng.gen::<f64>() < prob { 1 } else { 0 };

            branches.push(QSeedingBranch {
                branch_id: i,
                phase,
                probability: prob,
                value,
            });
        }

        Ok(QSeedingResult { ok: true, branches, error: None })
    }

    /// Counterfactual Q-Seeding (factual + counterfactual + perturbed)
    pub fn q_seeding_counterfactual(&mut self, hypothesis_phase: f64, branch_points: usize) -> Result<QSeedingResult> {
        let mut branches = Vec::new();
        for i in 0..branch_points {
            let (phase, _branch_type) = if i == 0 {
                (hypothesis_phase, "factual")
            } else if i == 1 {
                ((hypothesis_phase + std::f64::consts::PI) % (2.0 * std::f64::consts::PI), "counterfactual")
            } else {
                let perturbed = (hypothesis_phase + std::f64::consts::PI + 
                    self.qminsky.registers.rng.gen::<f64>() * 0.5 - 0.25) % (2.0 * std::f64::consts::PI);
                (perturbed, "counterfactual_perturbed")
            };

            let prob = (phase.cos().powi(2) + 1.0) / 2.0;
            let value = if self.qminsky.registers.rng.gen::<f64>() < prob { 1 } else { 0 };

            branches.push(QSeedingBranch {
                branch_id: i,
                phase,
                probability: prob,
                value,
            });
        }

        Ok(QSeedingResult { ok: true, branches, error: None })
    }

    /// Registered Q-Seeding (multiple register sets)
    pub fn q_seeding_registered(&mut self, n_registers: usize, branch_points: usize) -> Result<RegisteredSeedingResult> {
        if !self.qminsky.initialized {
            return Err(QminskyError::ExperimentFailed("Q-Minsky not initialized".into()));
        }

        let mut register_sets = Vec::new();
        for reg in 0..n_registers.min(self.config.n_qminsky_levels) {
            let mut branches = Vec::new();
            for bp in 0..branch_points {
                let phase = self.qminsky.registers.rng.gen_range(0.0..2.0 * std::f64::consts::PI);
                let prob = (phase.cos().powi(2) + 1.0) / 2.0;
                let value = if self.qminsky.registers.rng.gen::<f64>() < prob { 1 } else { 0 };
                branches.push(RegisteredBranch {
                    branch_point: bp,
                    phase,
                    prob,
                    value,
                });
            }
            register_sets.push(RegisterBranches { register: reg, branches });
        }

        Ok(RegisteredSeedingResult { ok: true, register_sets, error: None })
    }

    /// Adaptive Q-Seeding
    pub fn q_seeding_adaptive(&mut self, hypothesis_phase: f64, branch_points: usize) -> Result<QSeedingResult> {
        let mut branches = Vec::new();
        for i in 0..branch_points {
            let phase = if i == 0 {
                hypothesis_phase
            } else {
                // Adaptive: sample from posterior (simplified)
                let spread = std::f64::consts::PI / 4.0;
                hypothesis_phase + self.qminsky.registers.rng.gen_range(-spread..spread)
            };

            let prob = (phase.cos().powi(2) + 1.0) / 2.0;
            let value = if self.qminsky.registers.rng.gen::<f64>() < prob { 1 } else { 0 };

            branches.push(QSeedingBranch {
                branch_id: i,
                phase,
                probability: prob,
                value,
            });
        }

        Ok(QSeedingResult { ok: true, branches, error: None })
    }

    /// Provenance-guided Q-Seeding
    pub fn q_seeding_provenance_guided(&mut self, causal_signatures: Vec<Vec<u64>>, branch_points: usize) -> Result<QSeedingResult> {
        let diversity_scores: Vec<f64> = causal_signatures.iter()
            .map(|sig| sig.len() as f64 / 10.0)
            .collect();
        
        let avg_div = if !diversity_scores.is_empty() {
            diversity_scores.iter().sum::<f64>() / diversity_scores.len() as f64
        } else { 1.0 };

        let causal_bias: Vec<f64> = diversity_scores.iter()
            .map(|d| if avg_div > 0.0 { (d / avg_div).min(1.0) } else { 0.5 })
            .collect();

        // Use first branch_points biases
        let bias = causal_bias.into_iter().take(branch_points).collect();
        Ok(self.qminsky.q_seeding(branch_points, Some(bias)))
    }

    /// Get photonic register snapshot
    pub fn photonic_snapshot(&self) -> Vec<PhotonicRegisterView> {
        self.bridge.photonic_snapshot()
    }

    /// Get Q-Minsky register snapshot
    pub fn qminsky_snapshot(&self) -> crate::photonic_bridge::QminskySnapshot {
        self.bridge.qminsky_snapshot()
    }

    /// Get experiment history
    pub fn history(&self) -> &[VreDrivenExperimentResult] {
        &self.history
    }
}

/// Result structures for VRE-driven experiments

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VreDrivenExperimentResult {
    pub concept: String,
    pub vre_axis: u8,
    pub vre_axis_name: String,
    pub vre_cache_key: String,
    pub qminsky_branches: Vec<QminskyBranch>,
    pub photonic_register_changes: Vec<PhotonicRegisterChange>,
    pub success: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QminskyBranch {
    pub branch_id: usize,
    pub phase: f64,
    pub probability: f64,
    pub value: u32,
    pub vre_axis: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotonicRegisterChange {
    pub reg_index: usize,
    pub theta_before: f64,
    pub theta_after: f64,
    pub phi_before: f64,
    pub phi_after: f64,
    pub step: i64,
    pub token: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredSeedingResult {
    pub ok: bool,
    pub register_sets: Vec<RegisterBranches>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterBranches {
    pub register: usize,
    pub branches: Vec<RegisteredBranch>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredBranch {
    pub branch_point: usize,
    pub phase: f64,
    pub prob: f64,
    pub value: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use photonic_compute::PhaseRegisters;
    use photonic_vre::VREGematriaInterface;
    use tempfile::tempdir;

    #[test]
    fn test_driver_creation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        let photonic = PhaseRegisters::new(8, Some(&path)).unwrap();
        let qminsky = crate::qminsky::QminskyRegisters::new(256, 8);
        let bridge = PhotonicQminskyBridge::new(photonic, qminsky);
        let vre = VREGematriaInterface::new(false);
        let driver = VreQminskyDriver::new(vre, bridge);
        assert_eq!(driver.config.n_photonic_regs, 8);
    }

    #[test]
    fn test_concept_experiment() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        let photonic = PhaseRegisters::new(8, Some(&path)).unwrap();
        let qminsky = crate::qminsky::QminskyRegisters::new(256, 8);
        let bridge = PhotonicQminskyBridge::new(photonic, qminsky);
        let vre = VREGematriaInterface::new(false);
        let mut driver = VreQminskyDriver::new(vre, bridge);
        
        let result = driver.run_concept_experiment("quantum Fourier transform", 3).unwrap();
        assert!(result.success);
        assert_eq!(result.qminsky_branches.len(), 3);
        assert!(!result.vre_cache_key.is_empty());
    }

    #[test]
    fn test_counterfactual_seeding() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        let photonic = PhaseRegisters::new(8, Some(&path)).unwrap();
        let qminsky = crate::qminsky::QminskyRegisters::new(256, 8);
        let bridge = PhotonicQminskyBridge::new(photonic, qminsky);
        let vre = VREGematriaInterface::new(false);
        let mut driver = VreQminskyDriver::new(vre, bridge);
        
        let result = driver.q_seeding_counterfactual(std::f64::consts::PI / 4.0, 3).unwrap();
        assert!(result.ok);
        assert_eq!(result.branches.len(), 3);
    }
}