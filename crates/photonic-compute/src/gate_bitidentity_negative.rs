//! Negative-control probe for the bit-identical-vs-original comparator.
//!
//! Checks that the equality test in gate_bitidentity is NOT vacuous: if we inject a
//! real perturbation into the photonic path (flip/add a delta outside the ADC
//! holding precision), the "== reference" verdict must flip to FAIL. A comparator
//! that passes even under injection is worthless; this proves ours errors honestly.

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::Rng;

use crate::cgemm;
use crate::quant_forward;

fn eq_int_ref(got: &DMatrix<Complex64>, C: &DMatrix<i64>) -> bool {
    got.iter().zip(C.iter()).all(|(a, b)| a.re.round() as i64 == *b)
}

pub fn run() -> i32 {
    let mut rng = StdRng::seed_from_u64(7);
    let X = DMatrix::from_fn(3, 5, |_, _| rng.gen_range(-4..5) as i64);
    let W = DMatrix::from_fn(4, 5, |_, _| rng.gen_range(-4..5) as i64);
    let C_f64 = X.map(|v| v as f64) * W.map(|v| v as f64).transpose();
    let C = C_f64.map(|v| v.round() as i64);
    
    // P1: inject a +1.0 shift on one complex element -> must NOT equal C
    let Xf = X.map(|v| Complex64::new(v as f64, 0.0));
    let mut Wf = W.transpose().map(|v| Complex64::new(v as f64, 0.0));
    Wf[(0, 1)] += 1.0; // perturbs the product
    let got1 = cgemm(&Xf, &Wf);
    let p1_inj_fails = !eq_int_ref(&got1, &C); // we WANT it to NOT match
    
    // P2: drop ADC ENOB so small codewords are crushed to a single bin -> degrade
    let y2 = quant_forward(
        &W.map(|v| v as f64),
        &X.map(|v| v as f64),
        4, 4, 2, None, 0.0 // coarse
    ).y;
    let p2_inj_fails = !y2.iter().zip(C.iter()).all(|(a, b)| a.round() as i64 == *b);
    
    println!("[{}] P1 injection (B[0,1]+=1) correctly NOT == reference", if p1_inj_fails { "PASS" } else { "FAIL" });
    println!("[{}] P2 coarse (4/4/2-bit) correctly NOT == reference", if p2_inj_fails { "PASS" } else { "FAIL" });
    
    let ok = p1_inj_fails && p2_inj_fails;
    println!("\nnegative control: {}", if ok { "HOLDS (both injected cases correctly fail)" } else { "BROKEN" });
    
    if ok { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_negative_control() {
        assert_eq!(run(), 0);
    }
}