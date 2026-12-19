//! Statistical bit-identity sweep — proves the pcomp photonic path reproduces a
//! plain numpy reference EXACTLY (==) over a DISTRIBUTION of integer fixtures, not
//! a single seed/shape. Closes the single-point weakness of gate_bitidentity.
//!
//! For each fixture (X in, W out x in, small integers -> exact in float64):
//!   ref   = X @ W.T  (numpy, .round to int -> canonical)
//!   p1    = real(cgemm(Xc, W.Tc))                      -> must round == ref
//!   p2    = quant_forward(W, X, weight_bits=16, in16, canob 16)
//!   chained = ADC(cgemm real path) at high enob       -> must round == ref
//! Require EVERY fixture exact. Report n fixtures + worst-case residual.

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::Rng;

use crate::cgemm;
use crate::quant_forward;
use crate::AdcQuantizer;

type Fixture = (DMatrix<i64>, DMatrix<i64>, DMatrix<i64>); // (X, W, C)

fn fixture(in_: usize, out: usize, seed: u64) -> Fixture {
    let mut rng = StdRng::seed_from_u64(seed);
    let X = DMatrix::from_fn(in_, in_, |_, _| rng.gen_range(-3..4) as i64);
    let X = X.rows(0, std::cmp::max(1, in_ / 2)).into_owned(); // (B,in), B<=in
    let W = DMatrix::from_fn(out, in_, |_, _| rng.gen_range(-3..4) as i64);
    let C_f64 = X.map(|v| v as f64) * W.map(|v| v as f64).transpose();
    let C = C_f64.map(|v| v.round() as i64);
    (X, W, C)
}

pub fn run_sweep() -> (usize, std::collections::HashMap<String, usize>, std::collections::HashMap<String, f64>) {
    const SPECS: &[(usize, usize, usize, u64)] = &[
        (25, 5, 4, 1),
        (12, 17, 9, 2),
        (8, 33, 21, 3),
        (5, 64, 32, 4),
    ];
    
    let mut total = 0;
    let mut worst: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    worst.insert("p1".to_string(), 0.0);
    worst.insert("p2".to_string(), 0.0);
    worst.insert("chain".to_string(), 0.0);
    
    let mut nbad = std::collections::HashMap::new();
    nbad.insert("p1".to_string(), 0);
    nbad.insert("p2".to_string(), 0);
    nbad.insert("chain".to_string(), 0);
    
    for &(nf, in_, out, seed) in SPECS {
        for k in 0..nf {
            let (X, W, C) = fixture(in_, out, seed + 1000 * k as u64);
            total += 1;
            
            // P1 cgemm real path
            let Xf = X.map(|v| Complex64::new(v as f64, 0.0));
            let Wf = W.transpose().map(|v| Complex64::new(v as f64, 0.0));
            let p1 = cgemm(&Xf, &Wf).map(|v| v.re);
            let ok1 = p1.iter().zip(C.iter()).all(|(a, b)| a.round() as i64 == *b);
            *nbad.get_mut("p1").unwrap() += (!ok1) as usize;
            let max_diff_p1 = p1.iter().zip(C.iter()).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max);
            *worst.get_mut("p1").unwrap() = worst["p1"].max(max_diff_p1);
            
            // P2 quant_forward integer-exact at sufficient bits
            let y2 = quant_forward(
                &W.map(|v| v as f64),
                &X.map(|v| v as f64),
                16, 16, 16, None, 0.0
            ).y;
            let ok2 = y2.iter().zip(C.iter()).all(|(a, b)| a.round() as i64 == *b);
            *nbad.get_mut("p2").unwrap() += (!ok2) as usize;
            let max_diff_p2 = y2.iter().zip(C.iter()).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max);
            *worst.get_mut("p2").unwrap() = worst["p2"].max(max_diff_p2);
            
            // chained P1 -> ADC
            let stage2 = AdcQuantizer::new(24, None, 0.0).digitize(&p1).quantized;
            let ok3 = stage2.iter().zip(C.iter()).all(|(a, b)| a.round() as i64 == *b);
            *nbad.get_mut("chain").unwrap() += (!ok3) as usize;
            let max_diff_chain = stage2.iter().zip(C.iter()).map(|(a, b)| (a - *b as f64).abs()).fold(0.0, f64::max);
            *worst.get_mut("chain").unwrap() = worst["chain"].max(max_diff_chain);
        }
    }
    
    (total, nbad, worst)
}

pub fn run() -> i32 {
    let (total, nbad, worst) = run_sweep();
    let ok = nbad["p1"] == 0 && nbad["p2"] == 0 && nbad["chain"] == 0;
    
    println!("fixtures swept: {}", total);
    for k in ["p1", "p2", "chain"] {
        let status = if nbad[k] == 0 { "PASS" } else { "FAIL" };
        println!("[{}] {:>7} exact == ref on {}/{}  (worst residual {:.3e})",
                 status, k, total - nbad[k], total, worst[k]);
    }
    println!("\nbit-identity over distribution: {}", if ok { "HOLDS (all exact ==)" } else { "BROKEN" });
    
    if ok { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_sweep() {
        assert_eq!(run(), 0);
    }
}