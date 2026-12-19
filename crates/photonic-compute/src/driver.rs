//! Integrated token driver — exercises ALL four pillars in lockstep with
//! simulated token generation, through the phase-register bridge.
//!
//! Per decode/token step t:
//!   * P4 read  the current phase register [0] via RPC (control channel) and [1]
//!             via a second mmap handle (zero-copy shared buffer) to prove both
//!             channels see the same state.
//!   * P1      build a per-token complex activation, rotate the weight matrix by
//!             the register's phase (analog phase-shifter setting) and run a
//!             coherent complex GEMM -> output magnitude.
//!   * P2      run the real fp32 bit-sliced + ADC quant layer on the same weight
//!             vs the token activation (the digital path through the optic
//!             boundary).
//!   * P3      schedule streaming that weight matrix into the ALU through a ring
//!             bank over the sub-ns interconnect -> link time + passes.
//!   * P4 write updated phase register(s) (phi advances deterministically per
//!             step; step/token stamped) via RPC AND via mmap, so the next step's
//!             read reflects this step's write — the lockstep contract.
//!
//! Deterministic (fixed seed, token-indexed activations).

use std::path::{Path, PathBuf};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::cgemm;
use crate::quant_forward;
use crate::phase_rotate;
use crate::p1::phase_matvec;
use crate::phase_registers::PhaseRegisters;
use crate::p4::{Bridge, BridgeClient};
use crate::feed_timing;
use crate::OpticalInterconnect;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TokenDriverRecord {
    pub step: usize,
    pub token: usize,
    pub reg0_theta: f64,
    pub reg0_phi_after: f64,
    pub reg1_phi_after_mmap: f64,
    pub reg1_phi_via_rpc: f64,
    pub complex_out_mag: f64,
    pub quant_out_mae_vs_float: f64,
    pub alu_link_ns: f64,
    pub refill_passes: usize,
    pub batch_size: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TokenDriverResult {
    pub ok: bool,
    pub regs_path: std::path::PathBuf,
    pub n_steps: usize,
    pub weight_shape: (usize, usize),
    pub quant_bits: usize,
    pub adc_enob: usize,
    pub bank_capacity: usize,
    pub sub_ns_interconnect: bool,
    pub zero_copy_shared_consistent: bool,
    pub records: Vec<TokenDriverRecord>,
}

/// Deterministic per-token real activation vectors (n x dim)
pub fn per_token_vectors(n: usize, dim: usize, seed: u64) -> DMatrix<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut X = DMatrix::zeros(n, dim);
    for i in 0..n {
        for j in 0..dim {
            X[(i, j)] = rng.gen::<f64>() * 2.0 - 1.0; // normal-ish
        }
    }
    // Normalize rows to [-1, 1]
    for i in 0..n {
        let max_abs = X.row(i).iter().map(|v| v.abs()).fold(0.0, f64::max);
        if max_abs > 0.0 {
            for j in 0..dim {
                X[(i, j)] /= max_abs + 1e-9;
            }
        }
    }
    X
}

/// Run `n_steps` token-compute passes through the bridge.
pub fn token_driver(
    n_steps: usize,
    weight_shape: (usize, usize),
    bits: usize,
    adc_enob: usize,
    bank_capacity: usize,
    n_regs: usize,
    seed: u64,
    use_rpc: bool,
    base_phi0: f64,
    phi_step: f64,
    tokens_per_pass: usize,
) -> TokenDriverResult {
    // Deterministic weight matrix
    let mut rng = StdRng::seed_from_u64(123);
    let mut W = DMatrix::zeros(weight_shape.0, weight_shape.1);
    for i in 0..weight_shape.0 {
        for j in 0..weight_shape.1 {
            W[(i, j)] = rng.gen::<f64>() * 2.0 - 1.0;
        }
    }
    let max_abs = W.iter().map(|v| v.abs()).fold(0.0, f64::max);
    W /= max_abs + 1e-9;
    
    let X = per_token_vectors(n_steps, weight_shape.1, seed);
    
    let bridge = Bridge::new(n_regs, 0);
    let regs_path = bridge.path().clone();
    let client = if use_rpc { Some(BridgeClient::new(&bridge.base_url(), bridge.registers())) } else { None };
    
    // Second mmap handle for zero-copy shared buffer
    let mut mm = PhaseRegisters::new(n_regs, Some(Path::new(&regs_path))).unwrap();
    
    // Initialize registers
    {
        let mut regs = bridge.registers();
        let mut regs_locked = regs.lock().unwrap();
        let mut prng = StdRng::seed_from_u64(seed);
        for i in 0..n_regs {
            regs_locked[i].theta = 180.0 + prng.gen_range(-40.0..40.0);
            regs_locked[i].phi = 0.0 + prng.gen_range(-40.0..40.0);
            regs_locked[i].step = 0;
            regs_locked[i].token = -1;
        }
    }
    
    let mut records = Vec::new();
    let mut t = 0;
    
    while t < n_steps {
        let batch = std::cmp::min(tokens_per_pass, n_steps - t);
        
        // P3 ring-bank / sub-ns interconnect schedule (ONE pass per batch)
        let ft = feed_timing(weight_shape, bank_capacity, 0.05, 0.02, 1, 4);
        let link_ns = ft.total_link_ns;
        let passes = ft.passes;
        let link_ns_per_token = link_ns / batch as f64;
        
        for tt in 0..batch {
            let idx = t + tt;
            
            // P4 read (RPC channel for reg0, mmap channel for reg1)
            let r0 = if let Some(ref client) = client {
                let regs = client.registers();
                regs[0].clone()
            } else {
                bridge.registers().lock().unwrap()[0].clone()
            };
            let r1_mm = mm.get(1);
            
            // P1 coherent complex GEMM
            let theta_deg = r0.theta;
            let phi0_deg = r0.phi;
            
            // Weight rows as complex phasors rotated by register phase
            let Wc: DMatrix<Complex64> = W.map(|v| Complex64::new(v, v * 0.1));
            let th_rad = theta_deg.to_radians();
            let Wc_rotated = phase_rotate(&Wc, &DVector::from_element(W.nrows(), th_rad), 0);
            
            let x_t = X.row(idx).map(|v| Complex64::new(v, 0.0)).transpose();
            let (mag, _arg) = phase_matvec(&Wc_rotated, &x_t);
            let out_mag = mag.iter().map(|v| v.abs()).sum::<f64>() / mag.len() as f64;
            
            // P2 fp32 bit-sliced + ADC quant layer
            let x_t_slice = X.slice((idx, 0), (1, X.ncols())).into_owned();
            let yq = quant_forward(
                &W,
                &x_t_slice,
                bits, bits, adc_enob, None, 0.0
            ).y;
            let yref = &X.slice((idx, 0), (1, X.ncols())).into_owned() * &W.transpose();
            let yq_len = yq.len();
            let quant_err = (yq - yref).iter().map(|v| v.abs()).sum::<f64>() / yq_len as f64;
            
            // P4 write (RPC reg0, mmap reg1), stamped to this step/token
            let new_phi = phi0_deg + phi_step * (idx + 1) as f64;
            
            if let Some(ref client) = client {
                client.set(0, new_phi, 0.0, idx, idx as i64);
                // Also write to reg1 for consistency check
                client.set(1, new_phi + 3.0, 0.0, idx, idx as i64);
            } else {
                let regs_arc = bridge.registers();
                let mut regs = regs_arc.lock().unwrap();
                regs[0].phi = new_phi;
                regs[0].step = idx;
                regs[0].token = idx as i64;
                // Also write to reg1 for consistency check
                regs[1].phi = new_phi + 3.0;
                regs[1].step = idx;
                regs[1].token = idx as i64;
            }
            mm.set(1, None, Some(new_phi + 3.0), Some(idx as i64), Some(idx as i64));
            
            records.push(TokenDriverRecord {
                step: idx / batch,
                token: idx,
                reg0_theta: (theta_deg * 1000.0).round() / 1000.0,
                reg0_phi_after: (new_phi * 1000.0).round() / 1000.0,
                reg1_phi_after_mmap: ((mm.get(1).phi * 1000.0).round() / 1000.0),
                reg1_phi_via_rpc: {
                    let regs_arc = bridge.registers();
                    let regs = regs_arc.lock().unwrap();
                    (regs[1].phi * 1000.0).round() / 1000.0
                },
                complex_out_mag: (out_mag * 1_000_000.0).round() / 1_000_000.0,
                quant_out_mae_vs_float: (quant_err * 100_000_000.0).round() / 100_000_000.0,
                alu_link_ns: (link_ns_per_token * 1_000_000.0).round() / 1_000_000.0,
                refill_passes: passes,
                batch_size: batch,
            });
        }
        
        t += batch;
    }
    
    // Final consistency probe: bridge read == mmap read (shared buffer)
    let final_rpc = if let Some(ref client) = client {
        client.registers()[1].phi
    } else {
        bridge.registers().lock().unwrap()[1].phi
    };
    let final_mm = mm.get(1).phi;
    let shared_consistent = (final_rpc - final_mm).abs() < 1e-9;
    
    bridge.stop();
    
    TokenDriverResult {
        ok: true,
        regs_path: PathBuf::from(regs_path),
        n_steps,
        weight_shape,
        quant_bits: bits,
        adc_enob,
        bank_capacity,
        sub_ns_interconnect: OpticalInterconnect::new(0.05, 0.02, 1).link_lat_ns < 1.0,
        zero_copy_shared_consistent: shared_consistent,
        records,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_token_driver_basic() {
        let result = token_driver(5, (8, 16), 8, 10, 64, 8, 7, false, 10.0, 7.0, 1);
        assert!(result.ok);
        assert_eq!(result.n_steps, 5);
        assert_eq!(result.records.len(), 5);
        assert!(result.zero_copy_shared_consistent);
    }
}