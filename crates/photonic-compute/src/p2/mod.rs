//! P2 — Quantization (bit-slicing, ADC, symmetric fixed-point)
//!
//! A real optical crossbar is analog: it multiplies a binary-coded input against
//! weights held on the analog array, one bit-plane at a time; a digital fp32
//! accumulator sums the per-plane analog MAC results weighted by each plane's
//! signed two's-complement value. The analog MAC sum is then digitized by an
//! ADC (ENOB, full-scale, mid-tread) back to digital.

use num_traits::Zero;
use nalgebra::{DMatrix, DVector};

/// Signed two's-complement bit-planes
/// v: DMatrix<i64> of shape (rows, cols)
/// Returns Vec of DMatrix<bool> of length `bits`, each (rows, cols)
/// plane index 0 = LSB, plane index bits-1 = sign (MSB, negative weight)
pub fn bit_planes(v: &DMatrix<i64>, bits: usize) -> Vec<DMatrix<bool>> {
    let (rows, cols) = v.shape();
    let mut planes = Vec::with_capacity(bits);
    for p in 0..bits {
        let mut plane = DMatrix::from_element(rows, cols, false);
        for i in 0..rows {
            for j in 0..cols {
                let m = v[(i, j)] & ((1 << bits) - 1);
                plane[(i, j)] = ((m >> p) & 1) != 0;
            }
        }
        planes.push(plane);
    }
    planes
}

/// Reconstruct signed integer from two's-complement planes
/// planes: Vec of DMatrix<bool> of length `bits`, each (rows, cols)
pub fn reconstruct_planes(planes: &[DMatrix<bool>], bits: usize) -> DMatrix<i64> {
    let rows = planes[0].nrows();
    let cols = planes[0].ncols();
    let mut out = DMatrix::zeros(rows, cols);
    for p in 0..bits {
        let weight = if p == bits - 1 {
            -(1i64 << (bits - 1))
        } else {
            1i64 << p
        };
        for i in 0..rows {
            for j in 0..cols {
                if planes[p][(i, j)] {
                    out[(i, j)] += weight;
                }
            }
        }
    }
    out
}

/// Signed two's-complement plane weights (MSB negative)
pub fn plane_weights(bits: usize) -> Vec<f64> {
    let mut w = Vec::with_capacity(bits);
    for p in 0..bits - 1 {
        w.push(2.0_f64.powi(p as i32));
    }
    w.push(-2.0_f64.powi((bits - 1) as i32));
    w
}

/// Symmetric fixed-point quantization
/// Quantize x (real units) to signed symmetric fixed-point of `bits`.
/// If scale given, use it (per-layer or per-row max); else max|x|.
/// Result is in the SAME real units as x.
#[derive(Debug, Clone)]
pub struct Quantized {
    pub values: DMatrix<f64>,  // Quantized values in real units
    pub scale: f64,
    pub bits: usize,
}

pub fn symmetric_q_units(x: &DMatrix<f64>, bits: usize, scale: Option<f64>) -> Quantized {
    let s = scale.unwrap_or_else(|| x.iter().map(|v| v.abs()).fold(0.0_f64, |a, b| a.max(b)));
    let s = s + 1e-12;
    let denom = (1 << (bits - 1)) - 1;
    let lo = -(1 << (bits - 1)) as f64;
    let hi = ((1 << (bits - 1)) - 1) as f64;
    let denom_f = denom as f64;

    let mut q = DMatrix::zeros(x.nrows(), x.ncols());
    for (i, &v) in x.iter().enumerate() {
        let quantized = (v / s * denom_f).round().clamp(lo, hi);
        q[i] = quantized / denom_f * s;
    }
    Quantized { values: q, scale: s, bits }
}

/// ADC (optical-to-digital) quantizer — mid-tread uniform digitizer
#[derive(Debug, Clone)]
pub struct AdcQuantizer {
    pub enob: usize,
    pub fs: Option<f64>,      // None = auto
    pub dither: f64,          // in LSB units
}

#[derive(Debug, Clone)]
pub struct AdcResult {
    pub quantized: DMatrix<f64>,
    pub step: f64,
    pub fs: f64,
}

impl AdcQuantizer {
    pub fn new(enob: usize, fs: Option<f64>, dither: f64) -> Self {
        Self { enob, fs, dither }
    }

    pub fn digitize(&self, y: &DMatrix<f64>) -> AdcResult {
        let mut y_arr = y.clone();
        let fs = self.fs.unwrap_or_else(|| y_arr.iter().map(|v| v.abs()).fold(0.0_f64, |a, b| a.max(b)) + 1e-12);
        let step = fs / (1usize << (self.enob - 1)) as f64;
        let hi = ((1usize << (self.enob - 1)) - 1) as f64;
        let lo = -((1usize << (self.enob - 1)) as i64) as f64;

        if self.dither > 0.0 {
            use rand::Rng;
            let mut rng = rand::thread_rng();
            for v in y_arr.iter_mut() {
                *v += rng.gen_range(-0.5..0.5) * self.dither * step;
            }
        }

        let mut quantized = DMatrix::zeros(y_arr.nrows(), y_arr.ncols());
        for (i, &v) in y_arr.iter().enumerate() {
            let idx = (v / step).floor().clamp(lo, hi);
            quantized[i] = idx * step;
        }

        AdcResult { quantized, step, fs }
    }
}

/// Convenience function
pub fn digitize(y: &DMatrix<f64>, enob: usize, fs: Option<f64>, dither: f64) -> DMatrix<f64> {
    AdcQuantizer::new(enob, fs, dither).digitize(y).quantized
}

/// Result of quant_forward
#[derive(Debug, Clone)]
pub struct QuantForwardResult {
    pub y: DMatrix<f64>,
    pub wq: DMatrix<f64>,
    pub weight_scale: f64,
    pub act_scale: f64,
    pub adc_step: f64,
    pub adc_fs: f64,
    pub weight_bits: usize,
    pub in_bits: usize,
    pub adc_enob: usize,
    pub mac_ops: usize,
}

/// Photonic-faithful layer forward y = X @ W.T (X: (batch,in), W:(out,in))
///
/// Weights -> symmetric fixed `weight_bits`.
/// Activations -> bit-sliced into `in_bits` two's-complement planes;
/// one analog MAC of Wq against each plane, digitally accumulated (fp32)
/// weighted by plane values. Accumulator output digitized by ADC to `adc_enob`.
pub fn quant_forward(
    W: &DMatrix<f64>,
    X: &DMatrix<f64>,
    weight_bits: usize,
    in_bits: usize,
    adc_enob: usize,
    adc_fs: Option<f64>,
    dither: f64,
) -> QuantForwardResult {
    let (batch, indim) = X.shape();
    let (out, w_in) = W.shape();
    assert_eq!(indim, w_in, "dim mismatch W({},{}) X({},{})", out, w_in, batch, indim);

    // 1) weights held on array -> symmetric fixed `weight_bits`
    let Wq = symmetric_q_units(W, weight_bits, None).values;

    // 2) activations -> symmetric fixed `in_bits` THEN bit-sliced to two's-complement planes
    let X_quantized = symmetric_q_units(X, in_bits, None);
    let Xq_int = (X_quantized.values / X_quantized.scale * ((1 << (in_bits - 1)) - 1) as f64).map(|v| v.round() as i64);
    let Xq_int = Xq_int.map(|v| v.clamp(-(1 << (in_bits - 1)) as i64, ((1 << (in_bits - 1)) - 1) as i64));

    // Bit-slice activations into two's-complement planes
    let planes = bit_planes(&Xq_int, in_bits); // Vec<DMatrix<bool>> of length in_bits

    // 3) analog MAC per plane, digital accumulate weighted by plane values
    let mut acc = DMatrix::zeros(batch, out);
    let plane_ws = plane_weights(in_bits);

    for p in 0..in_bits {
        let weight = plane_ws[p];
        // Convert bool plane to f64 (0.0 or 1.0) for MAC
        let plane_f64 = planes[p].map(|b| if b { 1.0 } else { 0.0 });
        // Analog MAC: plane_f64 @ Wq.T
        let mac_result = &plane_f64 * &Wq.transpose();
        // Weighted digital accumulation
        acc += &(mac_result * weight);
    }

    // Unscale back to real units
    let sX = X.iter().map(|v| v.abs()).fold(0.0_f64, |a, b| a.max(b)) + 1e-12;
    let sxs = sX / ((1 << (in_bits - 1)) - 1) as f64;
    acc = acc * sxs;

    // 4) ADC digitize accumulator
    let adc = AdcQuantizer::new(adc_enob, adc_fs, dither);
    let AdcResult { quantized: y, step, fs } = adc.digitize(&acc);

    QuantForwardResult {
        y,
        wq: Wq,  // Return the actual quantized weights
        weight_scale: 1.0,
        act_scale: sxs,
        adc_step: step,
        adc_fs: fs,
        weight_bits,
        in_bits,
        adc_enob,
        mac_ops: batch * out * in_bits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};

    #[test]
    fn test_plane_weights() {
        let w = plane_weights(4);
        assert_eq!(w, vec![1.0, 2.0, 4.0, -8.0]);
    }

    #[test]
    fn test_symmetric_q_units() {
        let x = DMatrix::from_row_slice(1, 4, &[0.5, -0.3, 1.0, -0.8]);
        let q = symmetric_q_units(&x, 8, None);
        assert_eq!(q.bits, 8);
        assert!(q.scale > 0.0);
    }

    #[test]
    fn test_adc_quantizer() {
        let adc = AdcQuantizer::new(8, Some(8.0), 0.0);
        let y = DMatrix::from_row_slice(1, 4, &[-100.0, -3.9, 0.0, 7.9]);
        let result = adc.digitize(&y);
        assert!(result.step > 0.0);
    }

    #[test]
    fn test_bit_planes_roundtrip() {
        let v = DMatrix::from_row_slice(1, 4, &[5i64, -3i64, 7i64, 0i64]);
        let planes = bit_planes(&v, 4);
        let back = reconstruct_planes(&planes, 4);
        assert_eq!(back, v);
    }
}