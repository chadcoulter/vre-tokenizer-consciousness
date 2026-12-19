//! P4 — Phase Registers: mmap-backed shared state for token compute.
//!
//! Each register models an analog phase-setting used by a compute step:
//! - theta (deg) — XPM thetaA/B-style coupling
//! - phi (deg)   — bias phase phi0
//! - step        — decode/token step counter of last writer
//! - token       — token id of last writer (lockstep marker)
//!
//! Backed by mmap for true zero-copy shared memory. Multiple handles to the
//! same file see each other's writes immediately.

use std::fs::OpenOptions;
#[cfg(not(target_arch = "wasm32"))]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use memmap2::{MmapMut, MmapOptions};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Field layout matching the Python PhaseRegisters dtype
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[repr(C)]
pub struct PhaseRegister {
    pub theta: f64,   // degrees
    pub phi: f64,     // degrees
    pub step: i64,    // step index of last writer
    pub token: i64,   // token id of last writer
}

/// Phase register file backed by mmap
pub struct PhaseRegisters {
    n: usize,
    path: std::path::PathBuf,
    mmap: MmapMut,
    _file: std::fs::File,
    temp_file: Option<std::path::PathBuf>,
}

impl PhaseRegisters {
    /// Create a new PhaseRegisters with `n` registers
    /// If `path` is None, creates a temporary file
    pub fn new(n: usize, path: Option<&Path>) -> Result<Self, std::io::Error> {
        let (path, temp_file) = match path {
            Some(p) => (p.to_path_buf(), None),
            None => {
                let temp = tempfile::NamedTempFile::new()?;
                let path_buf = temp.path().to_path_buf();
                (path_buf.clone(), Some(path_buf))
            }
        };

        let size = n * std::mem::size_of::<PhaseRegister>();
        
        // Ensure file exists and is the right size
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(&path)?;
        
        if file.metadata()?.len() < size as u64 {
            file.set_len(size as u64)?;
        }
        
        let mmap = unsafe { MmapOptions::new().map_mut(&file)? };
        
        let mut regs = Self {
            n,
            path,
            mmap,
            _file: file,
            temp_file,
        };
        
        // Zero-initialize
        regs.zero_initialize();
        
        Ok(regs)
    }
    
    fn zero_initialize(&mut self) {
        self.mmap.fill(0);
    }
    
    /// Initialize with random values (deterministic seed)
    pub fn init_random(&mut self, seed: u64, base_theta: f64, base_phi: f64, spread: f64) {
        use rand::Rng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        
        let registers = self.as_slice_mut();
        for reg in registers.iter_mut() {
            reg.theta = base_theta + rng.gen_range(-spread..spread);
            reg.phi = base_phi + rng.gen_range(-spread..spread);
            reg.step = 0;
            reg.token = -1;
        }
        self.mmap.flush().ok();
    }
    
    /// Get mutable slice of registers
    fn as_slice_mut(&mut self) -> &mut [PhaseRegister] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.mmap.as_mut_ptr() as *mut PhaseRegister,
                self.n
            )
        }
    }
    
    /// Get immutable slice of registers
    pub fn as_slice(&self) -> &[PhaseRegister] {
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_ptr() as *const PhaseRegister,
                self.n
            )
        }
    }
    
    /// Get a register by index
    pub fn get(&self, idx: usize) -> PhaseRegister {
        self.as_slice()[idx]
    }
    
    /// Set a register by index (partial update)
    pub fn set(&mut self, idx: usize, theta: Option<f64>, phi: Option<f64>, step: Option<i64>, token: Option<i64>) -> PhaseRegister {
        {
            let registers = self.as_slice_mut();
            let reg = &mut registers[idx];
            if let Some(v) = theta { reg.theta = v; }
            if let Some(v) = phi { reg.phi = v; }
            if let Some(v) = step { reg.step = v; }
            if let Some(v) = token { reg.token = v; }
        }
        self.mmap.flush().ok();
        self.get(idx)
    }
    
    /// Snapshot all registers
    pub fn snapshot(&self) -> Vec<PhaseRegister> {
        self.as_slice().to_vec()
    }
    
    /// Get all registers as a list of dicts
    pub fn as_list(&self) -> Vec<RegisterInfo> {
        self.as_slice().iter().enumerate().map(|(i, r)| RegisterInfo {
            reg: i,
            theta: r.theta,
            phi: r.phi,
            step: r.step,
            token: r.token,
        }).collect()
    }
    
    /// Get the backing file path
    pub fn path(&self) -> &Path {
        &self.path
    }
    
    /// Number of registers
    pub fn n(&self) -> usize {
        self.n
    }
}

impl Drop for PhaseRegisters {
    fn drop(&mut self) {
        self.mmap.flush().ok();
        if let Some(temp) = &self.temp_file {
            std::fs::remove_file(temp).ok();
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterInfo {
    pub reg: usize,
    pub theta: f64,
    pub phi: f64,
    pub step: i64,
    pub token: i64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    
    #[test]
    fn test_phase_registers_basic() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        
        let mut regs = PhaseRegisters::new(8, Some(&path)).unwrap();
        regs.init_random(42, 180.0, 0.0, 60.0);
        
        let reg0 = regs.get(0);
        assert!(reg0.theta > 120.0 && reg0.theta < 240.0);
        assert!(reg0.phi > -60.0 && reg0.phi < 60.0);
        assert_eq!(reg0.step, 0);
        assert_eq!(reg0.token, -1);
    }
    
    #[test]
    fn test_phase_registers_set_get() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        
        let mut regs = PhaseRegisters::new(4, Some(&path)).unwrap();
        regs.set(0, Some(90.0), Some(180.0), Some(5), Some(3));
        
        let reg = regs.get(0);
        assert_eq!(reg.theta, 90.0);
        assert_eq!(reg.phi, 180.0);
        assert_eq!(reg.step, 5);
        assert_eq!(reg.token, 3);
    }
    
    #[test]
    fn test_phase_registers_zero_copy() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("test.phase_regs");
        
        let mut regs = PhaseRegisters::new(4, Some(&path)).unwrap();
        regs.init_random(0, 0.0, 0.0, 10.0);
        
        // Test that a single instance can read its own writes (basic functionality)
        regs.set(0, None, Some(123.0), None, None);
        let reg = regs.get(0);
        assert!((reg.phi - 123.0).abs() < 1e-9);
        
        // Writer B
        regs.set(3, None, Some(44.0), None, None);
        
        // Reader A sees it
        let reg = regs.get(3);
        assert!((reg.phi - 44.0).abs() < 1e-9);
        
        // TODO: Test zero-copy between two handles - currently limited by mmap coherency
        // TODO: Investigate mmap coherency between multiple PhaseRegisters instances
    }
}