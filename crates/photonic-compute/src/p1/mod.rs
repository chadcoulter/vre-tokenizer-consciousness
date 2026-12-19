//! P1 — Complex Matrix Math (GEMM, phase representation, coherent matmul)
//!
//! Two complementary representations:
//! - Plain complex GEMM (nalgebra complex -> BLAS-backed `@`), tiled for
//!   on-chip streaming so a big matmul can run in blocks that fit the
//!   ring-buffer / phase-register budget (feeds P3).
//! - Coherent phase representation: an optical MVM multiplies complex
//!   phasors (product -> magnitudes multiply, phases add) and the sum is a
//!   coherent (interfering) complex sum. `phase_matmul` carries magnitude
//!   AND phase of each output element so interference (cancellation) is
//!   visible — the honest physical model.

use num_complex::Complex64;
use num_traits::Zero;
use nalgebra::{DMatrix, DVector};

/// Convert complex to (magnitude, phase)
pub fn mag_phase<T: Copy + Zero>(z: &[Complex64]) -> (Vec<f64>, Vec<f64>) {
    z.iter().map(|c| (c.norm(), c.arg())).unzip()
}

/// Reconstruct complex from (magnitude, phase)
pub fn from_mag_phase(mag: &[f64], phase: &[f64]) -> Vec<Complex64> {
    mag.iter().zip(phase.iter())
        .map(|(m, p)| Complex64::from_polar(*m, *p))
        .collect()
}

/// Dense complex GEMM A @ B via nalgebra (BLAS-backed)
pub fn cgemm(A: &DMatrix<Complex64>, B: &DMatrix<Complex64>) -> DMatrix<Complex64> {
    A * B
}

/// Block shape for tiling
#[derive(Debug, Clone, Copy)]
pub struct BlockShape {
    pub row_blocks: usize,
    pub col_blocks: usize,
    pub block: usize,
}

pub fn block_shape(m: usize, n: usize, block: usize) -> BlockShape {
    let row_blocks = m.div_ceil(block);
    let col_blocks = n.div_ceil(block);
    BlockShape { row_blocks, col_blocks, block }
}

/// Block-tiled complex GEMM
/// Blocks are accumulated in nalgebra tiles so each tile only holds a `block x block` complex chunk in flight.
/// This is the streaming discipline that the P3 ring-buffer/interconnect models.
pub fn cgemm_blocked(A: &DMatrix<Complex64>, B: &DMatrix<Complex64>, block: usize) -> DMatrix<Complex64> {
    let (m, k) = A.shape();
    let (kb, n) = B.shape();
    assert_eq!(k, kb, "matmul dim mismatch ({}, {}) x ({}, {})", m, k, kb, n);

    let mut C = DMatrix::zeros(m, n);

    for i0 in (0..m).step_by(block) {
        let i1 = (i0 + block).min(m);
        for j0 in (0..n).step_by(block) {
            let j1 = (j0 + block).min(n);
            let A_tile = A.view((i0, 0), (i1 - i0, k));
            let B_tile = B.view((0, j0), (k, j1 - j0));
            C.slice_mut((i0, j0), (i1 - i0, j1 - j0)).copy_from(&(A_tile * B_tile));
        }
    }
    C
}

/// Result of coherent phase matmul: magnitude and phase per output element
#[derive(Debug, Clone)]
pub struct PhaseMatmulResult {
    pub magnitude: DMatrix<f64>,
    pub phase: DMatrix<f64>,
}

/// Coherent phase matrix-vector product y = W x with per-output magnitude and phase (interference included)
/// W: (di, do) complex, x: (do,) complex -> returns (mag (di,), phase (di,))
pub fn phase_matvec(W: &DMatrix<Complex64>, x: &DVector<Complex64>) -> (DVector<f64>, DVector<f64>) {
    let y = W * x;
    let mag = y.map(|c| c.norm());
    let phase = y.map(|c| c.arg());
    (mag, phase)
}

/// Coherent phase matmul Y = W X over all columns of X; returns magnitude and phase
pub fn phase_matmul(W: &DMatrix<Complex64>, X: &DMatrix<Complex64>) -> PhaseMatmulResult {
    let Y = W * X;
    let magnitude = Y.map(|c| c.norm());
    let phase = Y.map(|c| c.arg());
    PhaseMatmulResult { magnitude, phase }
}

/// Apply an analog phase-shifter setting: multiply a row (axis=0) or column (axis=1) by exp(i*theta)
/// The physical action that programs a weight onto the array.
pub fn phase_rotate(A: &DMatrix<Complex64>, theta: &DVector<f64>, axis: u8) -> DMatrix<Complex64> {
    let mut B = A.clone();
    match axis {
        1 => {
            // Column rotation
            assert_eq!(theta.len(), A.ncols());
            for j in 0..A.ncols() {
                let phasor = Complex64::from_polar(1.0, theta[j]);
                for i in 0..A.nrows() {
                    B[(i, j)] *= phasor;
                }
            }
        }
        0 => {
            // Row rotation
            assert_eq!(theta.len(), A.nrows());
            for i in 0..A.nrows() {
                let phasor = Complex64::from_polar(1.0, theta[i]);
                for j in 0..A.ncols() {
                    B[(i, j)] *= phasor;
                }
            }
        }
        _ => panic!("axis must be 0 (row) or 1 (col)"),
    }
    B
}

/// Complex <-> {magnitude, phase} conversion helpers
pub fn mag_phase_scalar(z: Complex64) -> (f64, f64) {
    (z.norm(), z.arg())
}

pub fn from_mag_phase_scalar(mag: f64, phase: f64) -> Complex64 {
    Complex64::from_polar(mag, phase)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;
    use nalgebra::{DMatrix, DVector};

    #[test]
    fn test_cgemm() {
        let A = DMatrix::from_row_slice(2, 2, &[Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0),
                                                 Complex64::new(0.0, -1.0), Complex64::new(1.0, 0.0)]);
        let B = DMatrix::from_row_slice(2, 2, &[Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0),
                                                 Complex64::new(0.0, 1.0), Complex64::new(0.0, 1.0)]);
        let C = cgemm(&A, &B);
        let expected = &A * &B;
        assert_eq!(C, expected);
    }

    #[test]
    fn test_cgemm_blocked() {
        let A = DMatrix::from_fn(8, 12, |_, _| Complex64::new(1.0, 0.0));
        let B = DMatrix::from_fn(12, 6, |_, _| Complex64::new(1.0, 0.0));
        let dense = cgemm(&A, &B);
        let blocked = cgemm_blocked(&A, &B, 4);
        // Should match up to floating point
        for i in 0..8 {
            for j in 0..6 {
                assert!((dense[(i, j)] - blocked[(i, j)]).norm() < 1e-10);
            }
        }
    }

    #[test]
    fn test_phase_matmul() {
        let W = DMatrix::from_fn(4, 4, |i, j| Complex64::new(1.0, 0.0) * Complex64::from_polar(1.0, (i+j) as f64 * 0.1));
        let X = DMatrix::from_fn(4, 3, |i, j| Complex64::new(1.0, 0.0) * Complex64::from_polar(1.0, (i*j) as f64 * 0.2));
        let result = phase_matmul(&W, &X);
        let Y = &W * &X;
        for i in 0..4 {
            for j in 0..3 {
                let expected = Y[(i, j)];
                assert!((result.magnitude[(i, j)] - expected.norm()).abs() < 1e-10);
                assert!((result.phase[(i, j)] - expected.arg()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_phase_rotate() {
        let A = DMatrix::from_element(3, 4, Complex64::new(1.0, 0.0));
        let theta = DVector::from_vec(vec![0.1, 0.2, 0.3, 0.4]);
        let R = phase_rotate(&A, &theta, 1); // column rotation
        for i in 0..3 {
            for j in 0..4 {
                let expected = Complex64::from_polar(1.0, theta[j]);
                assert!((R[(i, j)] - expected).norm() < 1e-10);
            }
        }
    }

    #[test]
    fn test_mag_phase_roundtrip() {
        let z = Complex64::new(3.0, 4.0);
        let (mag, phase) = mag_phase_scalar(z);
        let recon = from_mag_phase_scalar(mag, phase);
        assert!((z - recon).norm() < 1e-10);
    }
}