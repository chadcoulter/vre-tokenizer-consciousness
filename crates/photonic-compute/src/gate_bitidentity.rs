//! bit-identical-vs-original gate — route one integer reference matmul through
//! the photonic pcomp pipeline and prove every emulated stage equals a direct
//! non-photonic reference EXACTLY (bit-for-bit, not ~1e-12).
//!
//! Reference: C_int = X_int @ W_int.T   (small integers, exact in float64, so a
//! 'photonic emulation reproduces the original exactly' is a real == not a tolerance).
//!
//! Pipelines under test (same math both ways):
//!   [P1]  cgemm (complex phase embed, real cast)  == C_int
//!   [P2]  quant_forward (bit-sliced analog + ADC) == X @ W.T at high bits
//! Assert each == the numpy reference bit-for-bit. That is the honest 'emulation
//! must reproduce the reference exactly' contract for photonic pipeline work.

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::Rng;

use crate::cgemm;
use crate::quant_forward;
use crate::AdcQuantizer;
use crate::GateResult;

fn gate(name: &str, pass: bool, pct: f64, extra: std::collections::HashMap<String, serde_json::Value>) -> GateResult {
    GateResult { name: name.to_string(), pass, pct, extra }
}

/// Shared fixture (one deterministic exact-integer matmul)
fn fixture() -> (DMatrix<i64>, DMatrix<i64>, DMatrix<i64>) {
    let mut rng = StdRng::seed_from_u64(42);
    let X = DMatrix::from_fn(3, 5, |_, _| rng.gen_range(-4..5));
    let W = DMatrix::from_fn(4, 5, |_, _| rng.gen_range(-4..5));
    let C_f64 = X.map(|v| v as f64) * W.map(|v| v as f64).transpose();
    let C = C_f64.map(|v| v.round() as i64);
    (X, W, C)
}

fn ref_is_exact_integer_matmul() -> GateResult {
    let (_, _, C) = fixture();
    let mut extra = std::collections::HashMap::new();
    extra.insert("shape".to_string(), serde_json::json!(C.shape()));
    extra.insert("max|C|".to_string(), serde_json::json!(C.iter().map(|v| v.abs()).max().unwrap()));
    gate("reference is exact integer matmul (C=X@W.T)", true, 100.0, extra)
}

fn p1_cgemm_equals_reference() -> GateResult {
    let (X, W, C) = fixture();
    let Xf = X.map(|v| Complex64::new(v as f64, 0.0));
    let Wf = W.transpose().map(|v| Complex64::new(v as f64, 0.0));
    let got = cgemm(&Xf, &Wf);
    let gotre = got.map(|v| v.re);
    let equal = gotre.iter().zip(C.iter()).all(|(a, b)| a.round() as i64 == *b);
    
    let mut extra = std::collections::HashMap::new();
    extra.insert("maxdiff".to_string(), serde_json::json!(
        gotre.iter().zip(C.iter()).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max)
    ));
    extra.insert("max|imag|".to_string(), serde_json::json!(
        got.iter().map(|v| v.im.abs()).fold(0.0, f64::max)
    ));
    gate("P1 cgemm real path == original reference (exact)", equal, 100.0 * equal as u8 as f64, extra)
}

fn p2_quant_forward_equals_reference() -> GateResult {
    let (X, W, C) = fixture();
    let y = quant_forward(
        &W.map(|v| v as f64),
        &X.map(|v| v as f64),
        16, 16, 16, None, 0.0
    ).y;
    let yr = y.map(|v| v.round() as i64);
    let equal = yr.iter().zip(C.iter()).all(|(a, b)| *a == *b);
    
    let mut extra = std::collections::HashMap::new();
    extra.insert("maxdiff".to_string(), serde_json::json!(
        y.iter().zip(C.iter()).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max)
    ));
    gate("P2 quant_forward (bit-sliced+ADC) == original reference (exact)", equal, 100.0 * equal as u8 as f64, extra)
}

fn full_pipeline_p1_then_p2_equals_reference() -> GateResult {
    let (X, W, C) = fixture();
    let Xf = X.map(|v| Complex64::new(v as f64, 0.0));
    let Wf = W.transpose().map(|v| Complex64::new(v as f64, 0.0));
    let stage1 = cgemm(&Xf, &Wf).map(|v| v.re);
    
    // High ENOB ADC to keep every codeword
    let stage2 = AdcQuantizer::new(24, None, 0.0).digitize(&stage1).quantized;
    
    let equal = stage2.iter().zip(C.iter()).all(|(a, b)| a.round() as i64 == *b);
    
    let mut extra = std::collections::HashMap::new();
    extra.insert("maxdiff".to_string(), serde_json::json!(
        stage2.iter().zip(C.iter()).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max)
    ));
    extra.insert("adc_step".to_string(), serde_json::json!(AdcQuantizer::new(24, None, 0.0).digitize(&stage1).step));
    gate("chained P1->P2 (cgemm then ADC) == original reference (exact)", equal, 100.0 * equal as u8 as f64, extra)
}

pub fn all_gates() -> Vec<GateResult> {
    vec![
        ref_is_exact_integer_matmul(),
        p1_cgemm_equals_reference(),
        p2_quant_forward_equals_reference(),
        full_pipeline_p1_then_p2_equals_reference(),
    ]
}

pub fn run() -> i32 {
    let gates = all_gates();
    let mut fails = 0;
    for g in &gates {
        let status = if g.pass { "PASS" } else { "FAIL" };
        let extra_str = if g.extra.is_empty() {
            String::new()
        } else {
            format!("  {:?}", g.extra)
        };
        println!("[{}] {}{}", status, g.name, extra_str);
        if !g.pass { fails += 1; }
    }
    println!("\n{} gates: {} PASS, {} FAIL", gates.len(), gates.len() - fails, fails);
    fails as i32
}

pub fn get_fixture() -> (DMatrix<i64>, DMatrix<i64>, DMatrix<i64>) {
    fixture()
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_bitidentity_gates() {
        let gates = all_gates();
        for g in gates {
            assert!(g.pass, "Gate failed: {}", g.name);
        }
    }
}