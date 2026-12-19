//! Photonic Q-Minsky Integration
//!
//! This crate bridges the photonic register machine (photonic-compute) with
//! Q-Minsky quantum primitives, driven by VRE gematria tokenization.
//!
//! Architecture:
//! - VRE gematria tokenization provides semantic encoding for concepts
//! - Mod-3 axes (Stasis/Flux/Synthesis) drive Q-Minsky register programs
//! - Photonic phase registers serve as the classical control layer
//! - Q-Minsky primitives (QFT, phase estimation, controlled increment) run on virtual quantum registers

pub mod error;
pub mod qminsky;
pub mod photonic_bridge;
pub mod vre_driven;
pub mod consciousness;
#[cfg(feature = "wasm")]
pub mod wasm_consciousness;

use photonic_compute::{
    PhaseRegisters, phase_registers::PhaseRegister, Bridge, BridgeClient, LiveCoprocessor,
    p1, p2, p3, p4,
};
use photonic_vre::VREGematriaInterface;

pub use error::{QminskyError, Result};
pub use qminsky::{QminskyRegisters, QminskyInterface, QMinskyParams};
pub use photonic_bridge::{PhotonicQminskyBridge, PhotonicRegisterView, QminskySnapshot};
pub use vre_driven::{VreQminskyDriver, VreDrivenConfig, VreDrivenExperimentResult};
#[cfg(feature = "wasm")]
pub use wasm_consciousness::{
    WasmC64, WasmRelationType, WasmConceptNode, WasmConceptEdge,
    WasmGraphPattern, WasmConsciousnessMetrics, WasmActivatedConcept,
    WasmQSeedingBranch, WasmDreamTrace, WasmConceptProcessingResult,
    WasmQueryResult, WasmConsciousnessRegister,
    wasm_consciousness_version, wasm_consciousness_log,
};

/// Re-export key types from photonic_vre
pub use photonic_vre::{
    TokenizeResult, SemanticAxis, ProactiveTokenization, MOD3_AXIS_NAMES,
};

/// Initialize the full photonic-QMinsky stack with VRE
pub fn initialize_photonic_qminsky(
    n_photonic_regs: usize,
    n_qminsky_levels: usize,
    n_qminsky_ctl_bits: usize,
    use_vre_mcp: bool,
) -> Result<PhotonicQminskyStack> {
    let vre = VREGematriaInterface::new(use_vre_mcp);
    let photonic_regs = PhaseRegisters::new(n_photonic_regs, None)?;
    let qminsky_regs = QminskyRegisters::new(n_qminsky_levels, n_qminsky_ctl_bits);
    let bridge = PhotonicQminskyBridge::new(photonic_regs, qminsky_regs);
    let driver = VreQminskyDriver::new(vre, bridge);

    Ok(PhotonicQminskyStack {
        driver,
        n_photonic_regs,
        n_qminsky_levels,
        n_qminsky_ctl_bits,
    })
}

/// Full stack handle
pub struct PhotonicQminskyStack {
    pub driver: VreQminskyDriver,
    pub n_photonic_regs: usize,
    pub n_qminsky_levels: usize,
    pub n_qminsky_ctl_bits: usize,
}

impl PhotonicQminskyStack {
    /// Run a VRE-driven Q-Minsky experiment from a concept
    pub fn run_concept_experiment(&mut self, concept: &str, branch_points: usize) -> Result<VreDrivenExperimentResult> {
        self.driver.run_concept_experiment(concept, branch_points)
    }

    /// Get photonic register snapshot
    pub fn photonic_snapshot(&self) -> Vec<PhaseRegister> {
        self.driver.bridge.photonic_regs.snapshot()
    }

    /// Get Q-Minsky register state
    pub fn qminsky_state(&self) -> Vec<u32> {
        self.driver.bridge.qminsky_regs.counter_register()
    }
}