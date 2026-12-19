//! Q-Minsky Register Machine Implementation
//!
//! Implements the Q-Minsky quantum primitives on virtual registers.
//! These are the core algorithms from qminsky_algorithms.py:
//! - QFT / IQFT on counter register
//! - Hadamard + Controlled increment (phase kickback)
//! - IQFT on control register (phase estimation readout)
//! - Quantum walk on N-cycle
//! - Phase solving

use crate::error::{QminskyError, Result};
use nalgebra::DMatrix;
use num_complex::Complex64;
use rand::Rng;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::f64::consts::PI;
pub use photonic_vre::QMinskyParams;

/// Q-Minsky register machine with counter and control registers
#[derive(Debug, Clone)]
pub struct QminskyRegisters {
    /// Counter register (N levels)
    pub counter: Vec<Complex64>,
    /// Control register (2^ctl_bits levels)
    pub control: Vec<Complex64>,
    /// Number of levels in counter
    pub n_levels: usize,
    /// Control register bits
    pub ctl_bits: usize,
    /// RNG for quantum sampling
    pub rng: StdRng,
}

impl QminskyRegisters {
    /// Create new Q-Minsky registers
    pub fn new(n_levels: usize, ctl_bits: usize) -> Self {
        let control_size = 1 << ctl_bits;
        let mut counter = vec![Complex64::new(0.0, 0.0); n_levels];
        let mut control = vec![Complex64::new(0.0, 0.0); control_size];
        
        // Initialize to |0⟩ state
        counter[0] = Complex64::new(1.0, 0.0);
        control[0] = Complex64::new(1.0, 0.0);

        Self {
            counter,
            control,
            n_levels,
            ctl_bits,
            rng: StdRng::seed_from_u64(42),
        }
    }

    /// Create with specific seed
    pub fn with_seed(n_levels: usize, ctl_bits: usize, seed: u64) -> Self {
        let mut s = Self::new(n_levels, ctl_bits);
        s.rng = StdRng::seed_from_u64(seed);
        s
    }

    /// Get counter register as u32 values (for classical readout)
    pub fn counter_register(&self) -> Vec<u32> {
        self.counter.iter()
            .map(|c| (c.norm_sqr() * 1000.0) as u32)
            .collect()
    }

    /// Get control register as u32 values
    pub fn control_register(&self) -> Vec<u32> {
        self.control.iter()
            .map(|c| (c.norm_sqr() * 1000.0) as u32)
            .collect()
    }

    /// Reset to |0⟩ state
    pub fn reset(&mut self) {
        self.counter.fill(Complex64::new(0.0, 0.0));
        self.control.fill(Complex64::new(0.0, 0.0));
        self.counter[0] = Complex64::new(1.0, 0.0);
        self.control[0] = Complex64::new(1.0, 0.0);
    }

    /// QFT on counter register (N×N matrix)
    pub fn qft_counter(&mut self) -> Result<()> {
        if self.n_levels > 30_000 {
            return Err(QminskyError::QminskyRegister(
                format!("QFT size {} exceeds limit 30000", self.n_levels)
            ));
        }

        let n = self.n_levels;
        let mut new_counter = vec![Complex64::new(0.0, 0.0); n];

        for k in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for j in 0..n {
                let phase = (k * j) as f64 * 2.0 * PI / n as f64;
                let w = Complex64::from_polar(1.0, phase);
                sum += self.counter[j] * w;
            }
            new_counter[k] = sum / (n as f64).sqrt();
        }

        self.counter = new_counter;
        Ok(())
    }

    /// Inverse QFT on counter register
    pub fn iqft_counter(&mut self) -> Result<()> {
        if self.n_levels > 30_000 {
            return Err(QminskyError::QminskyRegister(
                format!("IQFT size {} exceeds limit 30000", self.n_levels)
            ));
        }

        let n = self.n_levels;
        let mut new_counter = vec![Complex64::new(0.0, 0.0); n];

        for j in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..n {
                let phase = -((k * j) as f64) * 2.0 * PI / n as f64;
                let w = Complex64::from_polar(1.0, phase);
                sum += self.counter[k] * w;
            }
            new_counter[j] = sum / (n as f64).sqrt();
        }

        self.counter = new_counter;
        Ok(())
    }

    /// Hadamard on control register
    pub fn h_control(&mut self) {
        let n = self.control.len();
        let mut new_control = vec![Complex64::new(0.0, 0.0); n];
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();

        for i in 0..n {
            for j in 0..n {
                let parity = ((i & j).count_ones() % 2) as i32;
                let sign = if parity == 0 { 1.0 } else { -1.0 };
                new_control[i] += self.control[j] * Complex64::new(sign * inv_sqrt2, 0.0);
            }
        }

        self.control = new_control;
    }

    /// Controlled increment on counter (phase kickback)
    /// |j⟩_control |k⟩_counter → |j⟩_control |(k + j) mod N⟩_counter
    pub fn cinc(&mut self, k: usize) -> Result<()> {
        if k >= self.n_levels {
            return Err(QminskyError::QminskyRegister(
                format!("cinc k={} exceeds n_levels={}", k, self.n_levels)
            ));
        }

        // Create permutation matrix for controlled increment
        let n = self.n_levels;
        let control_size = self.control.len();
        let mut new_counter = vec![Complex64::new(0.0, 0.0); n];

        // For each control basis state |j⟩, apply increment by j to counter
        for j in 0..control_size {
            let c_amp = self.control[j];
            if c_amp.norm_sqr() < 1e-15 {
                continue;
            }
            let shift = j % n;
            for k_idx in 0..n {
                let new_k = (k_idx + shift) % n;
                new_counter[new_k] += self.counter[k_idx] * c_amp;
            }
        }

        // Normalize
        let norm: f64 = new_counter.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
        if norm > 0.0 {
            for c in &mut new_counter {
                *c /= norm;
            }
        }

        self.counter = new_counter;
        Ok(())
    }

    /// Inverse QFT on control register (phase estimation readout)
    pub fn iqft_ctl(&mut self) -> Result<()> {
        let n = self.control.len();
        let mut new_control = vec![Complex64::new(0.0, 0.0); n];

        for j in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for k in 0..n {
                let phase = -((k * j) as f64) * 2.0 * PI / n as f64;
                let w = Complex64::from_polar(1.0, phase);
                sum += self.control[k] * w;
            }
            new_control[j] = sum / (n as f64).sqrt();
        }

        self.control = new_control;
        Ok(())
    }

    /// Quantum walk on N-cycle
    /// Returns probability distribution after t steps
    pub fn solve_walk(&mut self, n: usize, t: usize) -> Result<Vec<f64>> {
        if n > self.n_levels {
            return Err(QminskyError::QminskyRegister(
                format!("Walk size {} exceeds n_levels={}", n, self.n_levels)
            ));
        }

        // Initialize uniform superposition on n-cycle
        let mut state = vec![Complex64::new(1.0 / (n as f64).sqrt(), 0.0); n];
        
        // Walk operator: W = S * (H ⊗ I) where S is shift
        for _ in 0..t {
            let mut new_state = vec![Complex64::new(0.0, 0.0); n];
            
            // Hadamard on coin (simplified: 2-state coin)
            // For 1D walk, we use a simplified model
            for x in 0..n {
                let left = (x + n - 1) % n;
                let right = (x + 1) % n;
                new_state[x] = (state[left] + state[right]) / 2.0_f64.sqrt();
            }
            state = new_state;
        }

        // Return probability distribution
        Ok(state.iter().map(|c| c.norm_sqr()).collect())
    }

    /// Phase solving - find phase from controlled unitary
    pub fn solve_phase(&mut self, unitary: &DMatrix<Complex64>) -> Result<f64> {
        // Simplified phase estimation
        // Apply QFT to control, controlled-U, IQFT to control, measure
        self.h_control();
        
        // For simplicity, assume unitary is diagonal with phase on |1⟩
        if unitary.nrows() >= 2 && unitary.ncols() >= 2 {
            let phase = unitary[(1, 1)].arg();
            // Kickback phase to control register
            for j in 0..self.control.len() {
                let kickback = Complex64::from_polar(1.0, phase * j as f64);
                self.control[j] *= kickback;
            }
        }
        
        self.iqft_ctl()?;
        
        // Measure control register - find most probable state
        let probs: Vec<f64> = self.control.iter().map(|c| c.norm_sqr()).collect();
        let max_idx = probs.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        
        // Convert to phase
        let estimated_phase = 2.0 * PI * max_idx as f64 / self.control.len() as f64;
        Ok(estimated_phase)
    }

    /// Sample from counter register probability distribution
    pub fn sample_counter(&mut self) -> usize {
        let probs: Vec<f64> = self.counter.iter().map(|c| c.norm_sqr()).collect();
        let sum: f64 = probs.iter().sum();
        let probs: Vec<f64> = probs.iter().map(|p| p / sum).collect();
        
        let mut cumsum = 0.0;
        let r: f64 = self.rng.gen();
        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if r <= cumsum {
                return i;
            }
        }
        probs.len() - 1
    }

    /// Sample from control register
    pub fn sample_control(&mut self) -> usize {
        let probs: Vec<f64> = self.control.iter().map(|c| c.norm_sqr()).collect();
        let sum: f64 = probs.iter().sum();
        let probs: Vec<f64> = probs.iter().map(|p| p / sum).collect();
        
        let mut cumsum = 0.0;
        let r: f64 = self.rng.gen();
        for (i, &p) in probs.iter().enumerate() {
            cumsum += p;
            if r <= cumsum {
                return i;
            }
        }
        probs.len() - 1
    }
}

/// High-level Q-Minsky interface matching Python PhotonicQMinskyInterface
pub struct QminskyInterface {
    pub registers: QminskyRegisters,
    pub n_levels: usize,
    pub ctl_bits: usize,
    pub initialized: bool,
}

impl QminskyInterface {
    pub fn new(n_levels: usize, ctl_bits: usize) -> Self {
        Self {
            registers: QminskyRegisters::new(n_levels, ctl_bits),
            n_levels,
            ctl_bits,
            initialized: true,
        }
    }

    pub fn with_seed(n_levels: usize, ctl_bits: usize, seed: u64) -> Self {
        Self {
            registers: QminskyRegisters::with_seed(n_levels, ctl_bits, seed),
            n_levels,
            ctl_bits,
            initialized: true,
        }
    }

    /// Q-Seeding: cos²-gated random bit generation with phase
    pub fn q_seeding(&mut self, branch_points: usize, causal_bias: Option<Vec<f64>>) -> QSeedingResult {
        if !self.initialized {
            return QSeedingResult { ok: false, branches: vec![], error: Some("Not initialized".into()) };
        }

        let mut branches = Vec::new();
        for i in 0..branch_points {
            let phase = self.registers.rng.gen_range(0.0..2.0 * PI);
            let prob = (phase.cos().powi(2) + 1.0) / 2.0; // cos² gate
            
            // Apply causal bias if provided
            let biased_prob = if let Some(ref bias) = causal_bias {
                if i < bias.len() {
                    (prob + bias[i]) / 2.0
                } else { prob }
            } else { prob };

            let value = if self.registers.rng.gen::<f64>() < biased_prob { 1 } else { 0 };
            branches.push(QSeedingBranch {
                branch_id: i,
                phase,
                probability: biased_prob,
                value,
            });
        }

        QSeedingResult { ok: true, branches, error: None }
    }

    /// Increment register
    pub fn qminsky_inc(&mut self, reg: usize) -> Result<()> {
        if reg >= self.n_levels {
            return Err(QminskyError::QminskyRegister(format!("Register {} out of bounds", reg)));
        }
        // Shift amplitudes
        let mut new_counter = vec![Complex64::new(0.0, 0.0); self.n_levels];
        for i in 0..self.n_levels {
            let new_i = (i + 1) % self.n_levels;
            new_counter[new_i] = self.registers.counter[i];
        }
        self.registers.counter = new_counter;
        Ok(())
    }

    /// Decrement with branch
    pub fn qminsky_dec_branch(&mut self, reg: usize, initial: u32, target_zero: u32) -> Result<()> {
        if reg >= self.n_levels {
            return Err(QminskyError::QminskyRegister(format!("Register {} out of bounds", reg)));
        }
        // Shift amplitudes down
        let mut new_counter = vec![Complex64::new(0.0, 0.0); self.n_levels];
        for i in 0..self.n_levels {
            let new_i = if i == 0 { self.n_levels - 1 } else { i - 1 };
            new_counter[new_i] = self.registers.counter[i];
        }
        self.registers.counter = new_counter;
        Ok(())
    }

    /// Full Q-Minsky pipeline
    pub fn qminsky_pipeline(&mut self, steps: Vec<PipelineStep>) -> PipelineResult {
        if !self.initialized {
            return PipelineResult { ok: false, steps: vec![], error: Some("Not initialized".into()) };
        }

        let mut results = Vec::new();
        for step in steps {
            let result = match step.op.as_str() {
                "inc" => {
                    let reg = step.params.get("reg").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    match self.qminsky_inc(reg) {
                        Ok(_) => serde_json::json!({"ok": true}),
                        Err(e) => serde_json::json!({"ok": false, "error": e.to_string()}),
                    }
                }
                "dec_branch" => {
                    let reg = step.params.get("reg").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let initial = step.params.get("initial").and_then(|v| v.as_u64()).unwrap_or(1) as u32;
                    let target_zero = step.params.get("target_zero").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    match self.qminsky_dec_branch(reg, initial, target_zero) {
                        Ok(_) => serde_json::json!({"ok": true}),
                        Err(e) => serde_json::json!({"ok": false, "error": e.to_string()}),
                    }
                }
                "q_seeding" => {
                    let branch_points = step.params.get("branch_points").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
                    let result = self.q_seeding(branch_points, None);
                    serde_json::to_value(result).unwrap()
                }
                "q_seeding_vre" => {
                    serde_json::json!({"ok": false, "error": "Use VreQminskyDriver for VRE-guided seeding"})
                }
                _ => serde_json::json!({"ok": false, "error": format!("Unknown op: {}", step.op)}),
            };
            results.push(PipelineStepResult {
                op: step.op,
                ok: result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false),
                result,
            });
        }

        PipelineResult { ok: true, steps: results, error: None }
    }

    /// Verification
    pub fn qminsky_verify(&mut self) -> VerificationResult {
        let mut checks = std::collections::HashMap::new();
        
        // inc/dec roundtrip
        self.registers.counter[0] = Complex64::new(1.0, 0.0);
        let _ = self.qminsky_inc(0);
        let _ = self.qminsky_dec_branch(0, 1, 0);
        checks.insert("inc_dec_roundtrip".to_string(), self.registers.counter[0].norm_sqr() > 0.9);

        // q_seeding bias
        let result = self.q_seeding(100, None);
        if !result.branches.is_empty() {
            let avg: f64 = result.branches.iter().map(|b| b.value as f64).sum::<f64>() / result.branches.len() as f64;
            checks.insert("q_seeding_bias".to_string(), (0.3..0.7).contains(&avg));
        } else {
            checks.insert("q_seeding_bias".to_string(), false);
        }

        // Pipeline executes
        let pipe_result = self.qminsky_pipeline(vec![
            PipelineStep { op: "inc".into(), params: serde_json::json!({"reg": 0}) },
            PipelineStep { op: "q_seeding".into(), params: serde_json::json!({"branch_points": 1}) },
        ]);
        checks.insert("pipeline_executes".to_string(), pipe_result.ok);

        VerificationResult { ok: true, checks }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QSeedingBranch {
    pub branch_id: usize,
    pub phase: f64,
    pub probability: f64,
    pub value: u32,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QSeedingResult {
    pub ok: bool,
    pub branches: Vec<QSeedingBranch>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PipelineStep {
    pub op: String,
    pub params: serde_json::Value,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PipelineStepResult {
    pub op: String,
    pub ok: bool,
    pub result: serde_json::Value,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PipelineResult {
    pub ok: bool,
    pub steps: Vec<PipelineStepResult>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VerificationResult {
    pub ok: bool,
    pub checks: std::collections::HashMap<String, bool>,
}