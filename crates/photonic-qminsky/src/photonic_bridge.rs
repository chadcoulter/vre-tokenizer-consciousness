//! Photonic-QMinsky Bridge
//!
//! Connects the photonic register machine (phase registers, token driver, live coprocessor)
//! with the Q-Minsky quantum register machine.

use crate::error::{QminskyError, Result};
use crate::qminsky::QminskyRegisters;
use photonic_compute::{
    PhaseRegisters, phase_registers::PhaseRegister, Bridge, BridgeClient, LiveCoprocessor,
};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// View of photonic registers for Q-Minsky operations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotonicRegisterView {
    pub index: usize,
    pub theta: f64,
    pub phi: f64,
    pub step: i64,
    pub token: i64,
}

/// Bridge between photonic and Q-Minsky registers
pub struct PhotonicQminskyBridge {
    pub photonic_regs: PhaseRegisters,
    pub qminsky_regs: QminskyRegisters,
    /// Mapping from photonic register index to Q-Minsky register index
    pub reg_mapping: Vec<Option<usize>>,
    /// History of operations for traceability
    pub operation_log: Vec<BridgeOperation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeOperation {
    pub timestamp: String,
    pub op_type: String,
    pub photonic_reg: Option<usize>,
    pub qminsky_reg: Option<usize>,
    pub details: serde_json::Value,
}

impl PhotonicQminskyBridge {
    /// Create new bridge with given register counts
    pub fn new(photonic_regs: PhaseRegisters, qminsky_regs: QminskyRegisters) -> Self {
        let n_photonic = photonic_regs.n();
        let n_qminsky = qminsky_regs.n_levels;
        
        // Default 1:1 mapping up to min(n_photonic, n_qminsky)
        let mut reg_mapping = vec![None; n_photonic];
        for i in 0..n_photonic.min(n_qminsky) {
            reg_mapping[i] = Some(i);
        }

        Self {
            photonic_regs,
            qminsky_regs,
            reg_mapping,
            operation_log: Vec::new(),
        }
    }

    /// Create with custom mapping
    pub fn with_mapping(
        photonic_regs: PhaseRegisters,
        qminsky_regs: QminskyRegisters,
        mapping: Vec<Option<usize>>,
    ) -> Self {
        Self {
            photonic_regs,
            qminsky_regs,
            reg_mapping: mapping,
            operation_log: Vec::new(),
        }
    }

    /// Get photonic register count
    pub fn n_photonic(&self) -> usize {
        self.photonic_regs.n()
    }

    /// Get Q-Minsky register count
    pub fn n_qminsky(&self) -> usize {
        self.qminsky_regs.n_levels
    }

    /// Sync photonic register to Q-Minsky register
    /// Maps photonic phase (phi) to Q-Minsky counter amplitude
    pub fn sync_photonic_to_qminsky(&mut self, photonic_idx: usize) -> Result<()> {
        if photonic_idx >= self.photonic_regs.n() {
            return Err(QminskyError::Bridge(
                format!("Photonic register {} out of bounds", photonic_idx)
            ));
        }

        let qminsky_idx = self.reg_mapping[photonic_idx]
            .ok_or_else(|| QminskyError::Bridge(
                format!("Photonic register {} not mapped to Q-Minsky", photonic_idx)
            ))?;

        let photonic_reg = self.photonic_regs.get(photonic_idx);
        
        // Map phi (bias phase) to counter register amplitude
        // phi in degrees → phase in radians
        let phi_rad = photonic_reg.phi.to_radians();
        let amplitude = Complex64::from_polar(1.0, phi_rad);
        
        // Set the Q-Minsky counter register
        self.qminsky_regs.counter.fill(Complex64::new(0.0, 0.0));
        self.qminsky_regs.counter[qminsky_idx % self.qminsky_regs.n_levels] = amplitude;

        self.log_operation(BridgeOperation {
            timestamp: chrono::Utc::now().to_rfc3339(),
            op_type: "sync_photonic_to_qminsky".into(),
            photonic_reg: Some(photonic_idx),
            qminsky_reg: Some(qminsky_idx),
            details: serde_json::json!({
                "theta": photonic_reg.theta,
                "phi": photonic_reg.phi,
                "phi_rad": phi_rad,
            }),
        });

        Ok(())
    }

    /// Sync Q-Minsky measurement back to photonic register
    pub fn sync_qminsky_to_photonic(&mut self, qminsky_idx: usize) -> Result<()> {
        if qminsky_idx >= self.qminsky_regs.n_levels {
            return Err(QminskyError::Bridge(
                format!("Q-Minsky register {} out of bounds", qminsky_idx)
            ));
        }

        // Find photonic register mapped to this Q-Minsky register
        let photonic_idx = self.reg_mapping.iter()
            .position(|&m| m == Some(qminsky_idx))
            .ok_or_else(|| QminskyError::Bridge(
                format!("Q-Minsky register {} not mapped from photonic", qminsky_idx)
            ))?;

        // Sample Q-Minsky counter
        let measured = self.qminsky_regs.sample_counter();
        
        // Map measurement to photonic phi (degrees)
        let phi_deg = (measured as f64 / self.qminsky_regs.n_levels as f64) * 360.0;
        
        // Update photonic register (preserve theta, step, token)
        self.photonic_regs.set(photonic_idx, None, Some(phi_deg), None, None);

        self.log_operation(BridgeOperation {
            timestamp: chrono::Utc::now().to_rfc3339(),
            op_type: "sync_qminsky_to_photonic".into(),
            photonic_reg: Some(photonic_idx),
            qminsky_reg: Some(qminsky_idx),
            details: serde_json::json!({
                "measured": measured,
                "phi_deg": phi_deg,
            }),
        });

        Ok(())
    }

    /// Run Q-Minsky phase estimation using photonic register as phase source
    pub fn phase_estimation(&mut self, photonic_idx: usize, ctl_bits: usize) -> Result<f64> {
        self.sync_photonic_to_qminsky(photonic_idx)?;

        // Q-Minsky phase estimation protocol:
        // 1. QFT on counter
        self.qminsky_regs.qft_counter()?;
        
        // 2. Hadamard on control
        self.qminsky_regs.h_control();
        
        // 3. Controlled increment (phase kickback)
        // The phase from photonic register kicks back to control
        let photonic_reg = self.photonic_regs.get(photonic_idx);
        let phase = photonic_reg.phi.to_radians();
        
        // Apply phase kickback to control register
        for j in 0..self.qminsky_regs.control.len() {
            let kickback = Complex64::from_polar(1.0, phase * j as f64);
            self.qminsky_regs.control[j] *= kickback;
        }
        
        // 4. IQFT on control
        self.qminsky_regs.iqft_ctl()?;
        
        // 5. Measure control register
        let measured = self.qminsky_regs.sample_control();
        let estimated_phase = 2.0 * std::f64::consts::PI * measured as f64 / self.qminsky_regs.control.len() as f64;

        self.log_operation(BridgeOperation {
            timestamp: chrono::Utc::now().to_rfc3339(),
            op_type: "phase_estimation".into(),
            photonic_reg: Some(photonic_idx),
            qminsky_reg: None,
            details: serde_json::json!({
                "source_phi_deg": photonic_reg.phi,
                "estimated_phase_rad": estimated_phase,
                "control_measured": measured,
            }),
        });

        Ok(estimated_phase)
    }

    /// Run quantum walk using photonic registers as coin/bias
    pub fn quantum_walk(&mut self, photonic_coin_idx: usize, steps: usize) -> Result<Vec<f64>> {
        let photonic_reg = self.photonic_regs.get(photonic_coin_idx);
        
        // Use theta as coin bias
        let coin_bias = photonic_reg.theta.to_radians().cos().powi(2);
        
        // Initialize Q-Minsky counter for walk
        let n = self.qminsky_regs.n_levels.min(64); // Limit walk size
        self.qminsky_regs.counter.fill(Complex64::new(0.0, 0.0));
        self.qminsky_regs.counter[0] = Complex64::new(1.0 / (n as f64).sqrt(), 0.0);
        
        // Simple quantum walk with photonic coin bias
        let mut state = vec![Complex64::new(1.0 / (n as f64).sqrt(), 0.0); n];
        
        for _ in 0..steps {
            let mut new_state = vec![Complex64::new(0.0, 0.0); n];
            for x in 0..n {
                let left = (x + n - 1) % n;
                let right = (x + 1) % n;
                // Biased walk using photonic theta
                new_state[x] = state[left] * (1.0 - coin_bias).sqrt() + state[right] * coin_bias.sqrt();
            }
            state = new_state;
        }

        let probs: Vec<f64> = state.iter().map(|c| c.norm_sqr()).collect();
        
        self.log_operation(BridgeOperation {
            timestamp: chrono::Utc::now().to_rfc3339(),
            op_type: "quantum_walk".into(),
            photonic_reg: Some(photonic_coin_idx),
            qminsky_reg: None,
            details: serde_json::json!({
                "coin_bias": coin_bias,
                "steps": steps,
                "distribution": probs,
            }),
        });

        Ok(probs)
    }

    /// Get photonic register snapshot
    pub fn photonic_snapshot(&self) -> Vec<PhotonicRegisterView> {
        self.photonic_regs.snapshot()
            .into_iter()
            .enumerate()
            .map(|(i, r)| PhotonicRegisterView {
                index: i,
                theta: r.theta,
                phi: r.phi,
                step: r.step,
                token: r.token,
            })
            .collect()
    }

    /// Get Q-Minsky register snapshot
    pub fn qminsky_snapshot(&self) -> QminskySnapshot {
        QminskySnapshot {
            counter: self.qminsky_regs.counter_register(),
            control: self.qminsky_regs.control_register(),
            n_levels: self.qminsky_regs.n_levels,
            ctl_bits: self.qminsky_regs.ctl_bits,
        }
    }

    fn log_operation(&mut self, op: BridgeOperation) {
        self.operation_log.push(op);
        // Keep last 1000 operations
        if self.operation_log.len() > 1000 {
            self.operation_log.remove(0);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QminskySnapshot {
    pub counter: Vec<u32>,
    pub control: Vec<u32>,
    pub n_levels: usize,
    pub ctl_bits: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use photonic_compute::PhaseRegisters;
    use tempfile::tempdir;

    #[test]
    fn test_bridge_creation() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        let photonic = PhaseRegisters::new(4, Some(&path)).unwrap();
        let qminsky = QminskyRegisters::new(16, 4);
        let bridge = PhotonicQminskyBridge::new(photonic, qminsky);
        assert_eq!(bridge.n_photonic(), 4);
        assert_eq!(bridge.n_qminsky(), 16);
    }

    #[test]
    fn test_sync_photonic_to_qminsky() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        let mut photonic = PhaseRegisters::new(4, Some(&path)).unwrap();
        photonic.init_random(42, 180.0, 90.0, 10.0);
        let qminsky = QminskyRegisters::new(16, 4);
        let mut bridge = PhotonicQminskyBridge::new(photonic, qminsky);
        
        bridge.sync_photonic_to_qminsky(0).unwrap();
        let snap = bridge.qminsky_snapshot();
        assert!(snap.counter.iter().any(|&v| v > 0));
    }
}