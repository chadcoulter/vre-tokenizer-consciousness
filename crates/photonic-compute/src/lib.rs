//! Photonic Compute Core — Rust port of photonic-compute (P1–P4 + verify)
//!
//! Four pillars:
//! - P1: Complex matrix math (GEMM, phase representation, coherent matmul)
//! - P2: Quantization (bit-slicing, ADC, symmetric fixed-point)
//! - P3: Ring buffer + optical interconnect (sub-ns)
//! - P4: Bridge/RPC + zero-copy mmap registers
//! - Integrated driver + correctness gates (verify)
//! - Live coprocessor (Hermes hook)
//! - Bit-identity verification gates
//! - Named residuals
//!
#![warn(missing_docs)]

pub mod p1;
pub mod p2;
pub mod p3;
pub mod p4;
pub mod driver;
pub mod live;
pub mod phase_registers;
pub mod gate_bitidentity;
pub mod gate_bitidentity_negative;
pub mod gate_bitidentity_sweep;
pub mod gate_live_determinism;
pub mod residuals;
pub mod verify;

/// Result of a correctness gate check
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GateResult {
    pub name: String,
    pub pass: bool,
    pub pct: f64,
    #[serde(flatten)]
    pub extra: std::collections::HashMap<String, serde_json::Value>,
}

pub use p1::{cgemm, cgemm_blocked, mag_phase, from_mag_phase, phase_matvec, phase_matmul, phase_rotate, PhaseMatmulResult};
pub use p2::{bit_planes, reconstruct_planes, symmetric_q_units, AdcQuantizer, digitize, quant_forward, QuantForwardResult, plane_weights};
pub use p3::{RingBuffer, OpticalInterconnect, feed_timing, FeedTimingResult};
pub use p4::{Bridge, BridgeClient, PhaseRegisters as P4PhaseRegisters};
pub use phase_registers::PhaseRegisters;
pub use driver::{token_driver, per_token_vectors, TokenDriverResult, TokenDriverRecord};
pub use live::{LiveCoprocessor, live_step, live_status, reset_live, close_live, LiveRecord, LiveStatus, RegisterInfo};
pub use verify::{run_all_gates, run_and_print, summary, VerifySummary};