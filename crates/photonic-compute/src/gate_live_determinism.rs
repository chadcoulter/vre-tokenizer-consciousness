//! Live coprocessor determinism / reproducibility gate (hermetic).
//!
//! The live decode-loop coprocessor (`LiveCoprocessor`) is the actual Hermes hook
//! that an agent exercises each LLM turn. Unlike token_driver, it has no determinism
//! gate. Its state machine: phi advances `phi_next = phi + phi_step*(step+1)`; the
//! per-call activation is a pure sha256-hash->unit-vector; weights are fixed. So,
//! GIVEN a clean register reset + a fixed call script, the per-step records must be
//! EXACTLY reproducible on a second fresh-reset replay — the reproducibility
//! contract the live path must hold.
//!
//! Hermetic: always a TEMP mmap path (never /run/photonic_live.phase_regs the live
//! box uses), so this never touches production live registers.
//! [1] replay determinism — run a 6-call script twice on fresh resets; the two
//!     record sequences must match bit-identically.
//! [2] lockstep — next call's phi_before == prior call's phi_after.
//! [3] monotone phi advance per step.

use tempfile::tempdir;

use crate::live::{LiveCoprocessor, LiveRecord};

fn script() -> Vec<(&'static str, &'static str, &'static str, &'static str)> {
    vec![
        ("hello", "deepseek-v4", "cli", "sess-a"),
        ("continue the derivation", "deepseek-v4", "cli", "sess-a"),
        ("photonic compute", "", "cli", ""),
        ("", "", "", ""),
        ("second activation text", "gemini", "telegram", "sess-b"),
        ("final tail", "deepseek", "webhook", "sess-c"),
    ]
}

fn pickable(r: &LiveRecord) -> (f64, f64, f64, f64, f64, f64, usize, bool) {
    (r.reg0_theta_deg, r.reg0_phi_before, r.reg0_phi_after,
     r.complex_out_mag, r.quant_mae_vs_float, r.alu_link_ns,
     r.refill_passes, r.ok)
}

fn run_script(path: &std::path::Path, script: &[(&str, &str, &str, &str)]) -> (Vec<LiveRecord>, f64) {
    let mut lc = LiveCoprocessor::new(
        8, Some(path), None, (8, 16), 8, 10, 64, 180.0, 0.0, 40.0, 7.0, 7
    ).unwrap();
    let recs: Vec<_> = script.iter().map(|(t, m, p, s)| lc.step(t, m, p, s)).collect();
    let final_phi = lc.regs().get(0).phi;
    lc.close();
    (recs, final_phi)
}

pub fn gate_replay_determinism() -> (bool, Vec<(f64, f64, f64, f64, f64, f64, usize, bool)>, f64) {
    let dir = tempdir().unwrap();
    let path1 = dir.path().join("a.phase_regs");
    let path2 = dir.path().join("b.phase_regs");
    
    let (ra, fa) = run_script(&path1, &script());
    let (rb, fb) = run_script(&path2, &script());
    
    let seq_a: Vec<_> = ra.iter().map(pickable).collect();
    let seq_b: Vec<_> = rb.iter().map(pickable).collect();
    
    let identical = seq_a == seq_b && (fa - fb).abs() < 1e-9;
    (identical, seq_a, fa)
}

pub fn run() -> i32 {
    let script_vec = script();
    let (identical, seq, final_phi) = gate_replay_determinism();
    
    let phis_before: Vec<f64> = seq.iter().map(|r| r.1).collect();
    let phis_after: Vec<f64> = seq.iter().map(|r| r.2).collect();
    
    let lockstep_ok = (0..seq.len()-1).all(|i| (phis_before[i+1] - phis_after[i]).abs() < 1e-6);
    let monotone_ok = (0..seq.len()).all(|i| phis_after[i] > phis_before[i]);
    
    println!("[{}] live replay reproducible bit-identical ({} steps on fresh reset)", 
             if identical { "PASS" } else { "FAIL" }, seq.len());
    println!("[{}] live lockstep: next phi_before == prior phi_after", 
             if lockstep_ok { "PASS" } else { "FAIL" });
    println!("[{}] live phi advances monotonically each step", 
             if monotone_ok { "PASS" } else { "FAIL" });
    
    let ok = identical && lockstep_ok && monotone_ok;
    println!("\nlive determinism gate: {}  (final phi {:.4})", 
             if ok { "HOLDS" } else { "BROKEN" }, final_phi);
    
    if ok { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_live_determinism() {
        assert_eq!(run(), 0);
    }
}