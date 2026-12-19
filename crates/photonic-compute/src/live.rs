//! P4 LIVE in-process decode-loop coprocessor — the Hermes hookup.
//!
//! Pure in-process: a SINGLETON PhaseRegisters (mmap-backed) handle is kept open
//! across calls in this process — NO Bridge/HTTP/RPC daemon is started on the live
//! path (that loopback server stays an optional one-shot command surface in
//! bridge.py). Each live LLM response triggers one `step()`:
//!
//!   P4  read  reg[0] (theta/phi) from the shared mmap
//!   P1  phase-rotate the weight rows by reg[0].theta, run coherent complex
//!       phase_matvec on a deterministic per-call activation -> |out| mean
//!   P2  run the fp32 bit-sliced + ADC quant layer (same weight vs the real
//!       activation) -> MAE vs float
//!   P3  schedule streaming that weight through the ring bank over the sub-ns
//!       interconnect -> link time + passes
//!   P4  write reg[0] phi advanced by phi_step, stamped (step, token=int step),
//!       flush mmap -> the next live call reads this call's write (lockstep)
//!
//! Cheap by design (tiny fixed weight 8x16) so it adds ~microseconds to a real
//! LLM turn. Deterministic; safe-degrade: any exception is swallowed by callers
//! so the host agent loop is never broken by this coprocessor.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::{Mutex, OnceLock};

use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::cgemm;
use crate::quant_forward;
use crate::phase_rotate;
use crate::phase_matvec;
use crate::feed_timing;
use crate::phase_registers::PhaseRegisters;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LiveRecord {
    pub ok: bool,
    pub step: usize,
    pub token: usize,
    pub session_id: String,
    pub model: String,
    pub platform: String,
    pub reg0_theta_deg: f64,
    pub reg0_phi_before: f64,
    pub reg0_phi_after: f64,
    pub complex_out_mag: f64,
    pub quant_mae_vs_float: f64,
    pub alu_link_ns: f64,
    pub refill_passes: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LiveStatus {
    pub ok: bool,
    pub armed: bool,
    pub path: std::path::PathBuf,
    pub log: std::path::PathBuf,
    pub n: usize,
    pub live_step: usize,
    pub bits: usize,
    pub adc_enob: usize,
    pub registers: Vec<RegisterInfo>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RegisterInfo {
    pub reg: usize,
    pub theta: f64,
    pub phi: f64,
    pub step: i64,
    pub token: i64,
}

const DEFAULT_PATH: &str = "photonic_live.phase_regs";
const DEFAULT_LOG: &str = "/tmp/photonic_compute_live.jsonl";

pub struct LiveCoprocessor {
    path: std::path::PathBuf,
    log_path: std::path::PathBuf,
    n: usize,
    bits: usize,
    adc_enob: usize,
    bank_capacity: usize,
    base_phi: f64,
    phi_step: f64,
    seed: u64,
    step_count: usize,
    closed: bool,
    regs: PhaseRegisters,
    W: DMatrix<f64>,
}

impl LiveCoprocessor {
    pub fn new(
        n_regs: usize,
        path: Option<&std::path::Path>,
        log_path: Option<&std::path::Path>,
        weight_shape: (usize, usize),
        bits: usize,
        adc_enob: usize,
        bank_capacity: usize,
        base_theta: f64,
        base_phi: f64,
        spread: f64,
        phi_step: f64,
        seed: u64,
    ) -> Result<Self, std::io::Error> {
        let path = path.unwrap_or_else(|| std::path::Path::new(DEFAULT_PATH)).to_path_buf();
        let log_path = log_path.unwrap_or_else(|| std::path::Path::new(DEFAULT_LOG)).to_path_buf();
        
        std::fs::create_dir_all(path.parent().unwrap_or_else(|| std::path::Path::new(".")))?;
        
        let n = n_regs;
        let bits = bits;
        let adc_enob = adc_enob;
        let bank_capacity = bank_capacity;
        let base_phi = base_phi;
        let phi_step = phi_step;
        let seed = seed;
        
        let mut regs = PhaseRegisters::new(n, Some(&path))?;
        
        // Initialize only if the backing file is all-zero (fresh)
        let is_fresh = regs.as_slice().iter().all(|r| r.theta == 0.0 && r.phi == 0.0);
        if is_fresh {
            regs.init_random(seed, base_theta, base_phi, spread);
        }
        
        // Deterministic weight (matches the token_driver's W)
        let mut rng = StdRng::seed_from_u64(123);
        let mut W = DMatrix::zeros(weight_shape.0, weight_shape.1);
        for i in 0..weight_shape.0 {
            for j in 0..weight_shape.1 {
                W[(i, j)] = rng.gen::<f64>() * 2.0 - 1.0;
            }
        }
        let max_abs = W.iter().map(|v| v.abs()).fold(0.0, f64::max);
        W /= max_abs + 1e-9;
        
        Ok(Self {
            path,
            log_path,
            n,
            bits,
            adc_enob,
            bank_capacity,
            base_phi,
            phi_step,
            seed,
            step_count: 0,
            closed: false,
            regs,
            W,
        })
    }
    
    /// Deterministic per-call pseudo-token vector from the live text
    fn activation(&self, text: &str) -> DVector<f64> {
        use sha2::{Sha256, Digest};
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        let hash = hasher.finalize();
        let h = u32::from_be_bytes([hash[0], hash[1], hash[2], hash[3]]);
        
        let mut rng = StdRng::seed_from_u64(h as u64);
        let mut x = DVector::zeros(self.W.ncols());
        for i in 0..self.W.ncols() {
            x[i] = rng.gen::<f64>() * 2.0 - 1.0;
        }
        let max_abs = x.iter().map(|v| v.abs()).fold(0.0, f64::max);
        x / (max_abs + 1e-9)
    }
    
    fn log(&self, rec: &LiveRecord) {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&self.log_path) {
            if let Ok(json) = serde_json::to_string(rec) {
                let _ = writeln!(file, "{}", json);
            }
        }
    }
    
    /// Advance the live coprocessor one optical step
    pub fn step(&mut self, text: &str, model: &str, platform: &str, session_id: &str) -> LiveRecord {
        let t = self.step_count;
        if self.closed {
            return LiveRecord {
                ok: false,
                step: t,
                token: t,
                session_id: session_id.to_string(),
                model: model.to_string(),
                platform: platform.to_string(),
                reg0_theta_deg: 0.0,
                reg0_phi_before: 0.0,
                reg0_phi_after: 0.0,
                complex_out_mag: 0.0,
                quant_mae_vs_float: 0.0,
                alu_link_ns: 0.0,
                refill_passes: 0,
            };
        }
        
        // P4 read (reg[0])
        let theta_deg = self.regs.get(0).theta;
        let phi0 = self.regs.get(0).phi;
        
        // P1 coherent complex phase-rotated matvec
        let Wc: DMatrix<Complex64> = self.W.map(|v| Complex64::new(v, v * 0.1));
        let th_rad = theta_deg.to_radians();
        let Wc_rotated = phase_rotate(&Wc, &DVector::from_element(self.W.nrows(), th_rad), 0);
        
        let x = self.activation(text);
        let xc = x.map(|v| Complex64::new(v, 0.0));
        let (mag, _arg) = phase_matvec(&Wc_rotated, &xc);
        let out_mag = mag.iter().map(|v| v.abs()).sum::<f64>() / mag.len() as f64;
        
        // P2 fp32 bit-sliced + ADC quant layer (real path)
        let xr = DMatrix::from_row_slice(1, self.W.ncols(), x.transpose().as_slice());
        let yq = quant_forward(&self.W, &xr, self.bits, self.bits, self.adc_enob, None, 0.0).y;
        let yq_len = yq.len();
        let qerr = (yq - (&xr * &self.W.transpose())).iter().map(|v| v.abs()).sum::<f64>() / yq_len as f64;
        
        // P3 ring-bank / sub-ns interconnect schedule
        let ft = feed_timing(self.W.shape(), self.bank_capacity, 0.05, 0.02, 1, 4);
        
        // P4 write (reg[0]) advanced + stamped to this step
        let new_phi = phi0 + self.phi_step * (t + 1) as f64;
        self.regs.set(0, None, Some(new_phi), Some(t as i64), Some(t as i64));
        self.step_count += 1;
        
        let rec = LiveRecord {
            ok: true,
            step: t,
            token: t,
            session_id: session_id.to_string(),
            model: model.to_string(),
            platform: platform.to_string(),
            reg0_theta_deg: (theta_deg * 1000.0).round() / 1000.0,
            reg0_phi_before: (phi0 * 1000.0).round() / 1000.0,
            reg0_phi_after: (new_phi * 1000.0).round() / 1000.0,
            complex_out_mag: (out_mag * 1_000_000.0).round() / 1_000_000.0,
            quant_mae_vs_float: (qerr * 100_000_000.0).round() / 100_000_000.0,
            alu_link_ns: (ft.total_link_ns * 1_000_000.0).round() / 1_000_000.0,
            refill_passes: ft.passes,
        };
        
        self.log(&rec);
        rec
    }
    
    pub fn status(&self) -> LiveStatus {
        if self.closed {
            return LiveStatus {
                ok: false,
                armed: false,
                path: self.path.clone(),
                log: self.log_path.clone(),
                n: self.n,
                live_step: self.step_count,
                bits: self.bits,
                adc_enob: self.adc_enob,
                registers: vec![],
            };
        }
        LiveStatus {
            ok: true,
            armed: true,
            path: self.path.clone(),
            log: self.log_path.clone(),
            n: self.n,
            live_step: self.step_count,
            bits: self.bits,
            adc_enob: self.adc_enob,
            registers: self.regs.as_list().into_iter().map(|r| RegisterInfo {
                reg: r.reg,
                theta: r.theta,
                phi: r.phi,
                step: r.step,
                token: r.token,
            }).collect(),
        }
    }
    
    pub fn reset(&mut self) -> LiveStatus {
        if self.closed {
            return LiveStatus { ok: false, ..Default::default() };
        }
        self.regs.init_random(self.seed, 180.0, 0.0, 40.0);
        self.step_count = 0;
        self.status()
    }
    
    pub fn close(&mut self) {
        if !self.closed {
            self.closed = true;
        }
    }
    
    /// Get the phase registers
    pub fn regs(&self) -> &PhaseRegisters {
        &self.regs
    }
    
    pub fn regs_mut(&mut self) -> &mut PhaseRegisters {
        &mut self.regs
    }
}

impl Default for LiveStatus {
    fn default() -> Self {
        Self {
            ok: false,
            armed: false,
            path: std::path::PathBuf::new(),
            log: std::path::PathBuf::new(),
            n: 0,
            live_step: 0,
            bits: 0,
            adc_enob: 0,
            registers: vec![],
        }
    }
}

// Module-level singleton (persists across hook fires within one process)
static LIVE_INSTANCE: OnceLock<Mutex<Option<LiveCoprocessor>>> = OnceLock::new();

fn get_live() -> std::sync::MutexGuard<'static, Option<LiveCoprocessor>> {
    LIVE_INSTANCE.get_or_init(|| Mutex::new(None)).lock().unwrap()
}

pub fn live_step(text: &str, model: &str, platform: &str, session_id: &str) -> LiveRecord {
    let mut guard = get_live();
    if guard.is_none() {
        *guard = Some(LiveCoprocessor::new(
            8, None, None, (8, 16), 8, 10, 64, 180.0, 0.0, 40.0, 7.0, 7
        ).unwrap());
    }
    guard.as_mut().unwrap().step(text, model, platform, session_id)
}

pub fn live_status() -> LiveStatus {
    let guard = get_live();
    if let Some(ref live) = *guard {
        live.status()
    } else {
        LiveStatus { ok: false, ..Default::default() }
    }
}

pub fn reset_live() -> LiveStatus {
    let mut guard = get_live();
    if let Some(ref mut live) = *guard {
        live.reset()
    } else {
        LiveStatus { ok: false, ..Default::default() }
    }
}

pub fn close_live() {
    let mut guard = get_live();
    if let Some(ref mut live) = *guard {
        live.close();
    }
    *guard = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    
    #[test]
    fn test_live_coprocessor_basic() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("live.phase_regs");
        let log = dir.path().join("live.jsonl");
        
        let mut live = LiveCoprocessor::new(
            8, Some(&path), Some(&log), (8, 16), 8, 10, 64, 180.0, 0.0, 40.0, 7.0, 7
        ).unwrap();
        
        let rec = live.step("hello", "deepseek", "cli", "sess-a");
        assert!(rec.ok);
        assert_eq!(rec.step, 0);
        assert_eq!(rec.token, 0);
        assert!(rec.reg0_phi_after > rec.reg0_phi_before);
        
        let rec2 = live.step("continue", "deepseek", "cli", "sess-a");
        assert!(rec2.ok);
        assert_eq!(rec2.step, 1);
        assert!(rec2.reg0_phi_after > rec2.reg0_phi_before);
        
        // Lockstep: next phi_before == prior phi_after
        assert!((rec2.reg0_phi_before - rec.reg0_phi_after).abs() < 1e-6);
    }
    
    #[test]
    fn test_live_determinism() {
        let dir = tempdir().unwrap();
        let path1 = dir.path().join("a.phase_regs");
        let path2 = dir.path().join("b.phase_regs");
        let log1 = dir.path().join("a.jsonl");
        let log2 = dir.path().join("b.jsonl");
        
        let script = vec![
            ("hello", "deepseek-v4", "cli", "sess-a"),
            ("continue the derivation", "deepseek-v4", "cli", "sess-a"),
            ("photonic compute", "", "cli", ""),
            ("", "", "", ""),
            ("second activation text", "gemini", "telegram", "sess-b"),
            ("final tail", "deepseek", "webhook", "sess-c"),
        ];
        
        let mut live1 = LiveCoprocessor::new(
            8, Some(&path1), Some(&log1), (8, 16), 8, 10, 64, 180.0, 0.0, 40.0, 7.0, 7
        ).unwrap();
        let mut live2 = LiveCoprocessor::new(
            8, Some(&path2), Some(&log2), (8, 16), 8, 10, 64, 180.0, 0.0, 40.0, 7.0, 7
        ).unwrap();
        
        let recs1: Vec<_> = script.iter().map(|(t, m, p, s)| live1.step(t, m, p, s)).collect();
        let recs2: Vec<_> = script.iter().map(|(t, m, p, s)| live2.step(t, m, p, s)).collect();
        
        // Must be bit-identical
        assert_eq!(recs1.len(), recs2.len());
        for (r1, r2) in recs1.iter().zip(recs2.iter()) {
            assert_eq!(r1.reg0_theta_deg, r2.reg0_theta_deg);
            assert_eq!(r1.reg0_phi_before, r2.reg0_phi_before);
            assert_eq!(r1.reg0_phi_after, r2.reg0_phi_after);
            assert_eq!(r1.complex_out_mag, r2.complex_out_mag);
            assert_eq!(r1.quant_mae_vs_float, r2.quant_mae_vs_float);
            assert_eq!(r1.alu_link_ns, r2.alu_link_ns);
            assert_eq!(r1.refill_passes, r2.refill_passes);
        }
        
        // Lockstep and monotone
        for i in 0..recs1.len() - 1 {
            assert!((recs1[i + 1].reg0_phi_before - recs1[i].reg0_phi_after).abs() < 1e-6);
        }
        for r in &recs1 {
            assert!(r.reg0_phi_after > r.reg0_phi_before);
        }
    }
}