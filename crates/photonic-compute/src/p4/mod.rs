//! P4 — Bridge/RPC + Zero-Copy mmap Registers
//!
//! - Bridge: HTTP RPC server for phase register control
//! - BridgeClient: synchronous client for RPC operations
//! - PhaseRegisters: zero-copy mmap register file (shared mmap visibility)

use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use std::collections::HashMap;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterState {
    pub theta: f64,
    pub phi: f64,
    pub step: usize,
    pub token: i64,
}

/// Bridge RPC server (simplified - uses in-memory state)
/// In production this would be a real HTTP server
#[derive(Debug)]
pub struct Bridge {
    registers: Arc<Mutex<Vec<RegisterState>>>,
    base_url: String,
    path: String,
    n: usize,
}

impl Bridge {
    pub fn new(n: usize, port: u16) -> Self {
        let registers = vec![RegisterState { theta: 0.0, phi: 0.0, step: 0, token: 0 }; n];
        let base_url = format!("http://localhost:{}", port);
        let path = format!("/tmp/photonic_registers_{}.bin", n);
        Self {
            registers: Arc::new(Mutex::new(registers)),
            base_url,
            path,
            n,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn registers(&self) -> Arc<Mutex<Vec<RegisterState>>> {
        self.registers.clone()
    }

    pub fn stop(&self) {
        // In real impl: stop HTTP server
    }
}

/// Synchronous RPC client for Bridge
#[derive(Debug)]
pub struct BridgeClient {
    base_url: String,
    registers: Arc<Mutex<Vec<RegisterState>>>,
}

impl BridgeClient {
    pub fn new(base_url: &str, registers: Arc<Mutex<Vec<RegisterState>>>) -> Self {
        Self { base_url: base_url.into(), registers }
    }

    pub fn status(&self) -> serde_json::Value {
        let regs = self.registers.lock().unwrap();
        serde_json::json!({
            "n": regs.len(),
            "step": regs.first().map(|r| r.step).unwrap_or(0),
        })
    }

    pub fn reset(&self) {
        let mut regs = self.registers.lock().unwrap();
        for r in regs.iter_mut() {
            r.theta = 0.0;
            r.phi = 0.0;
            r.step = 0;
            r.token = 0;
        }
    }

    pub fn set(&self, idx: usize, theta: f64, phi: f64, step: usize, token: i64) -> serde_json::Value {
        let mut regs = self.registers.lock().unwrap();
        if idx < regs.len() {
            regs[idx] = RegisterState { theta, phi, step, token };
            serde_json::json!({ "phi": phi, "token": token })
        } else {
            serde_json::json!({ "error": "index out of bounds" })
        }
    }

    pub fn registers(&self) -> Vec<RegisterState> {
        self.registers.lock().unwrap().clone()
    }

    pub fn registers_at(&self, idx: usize) -> Option<RegisterState> {
        self.registers.lock().unwrap().get(idx).cloned()
    }

    pub fn step(&self, delta: usize) -> serde_json::Value {
        let mut regs = self.registers.lock().unwrap();
        for r in regs.iter_mut() {
            r.step += delta;
        }
        serde_json::json!({ "step": delta })
    }
}

/// Zero-copy mmap register file (shared mmap visibility)
/// In real impl: mmaps a file. Here: wraps the same Arc<Mutex<Vec<RegisterState>>> for demonstration.
#[derive(Debug)]
pub struct PhaseRegisters {
    registers: Arc<Mutex<Vec<RegisterState>>>,
    path: String,
}

impl PhaseRegisters {
    pub fn new(n: usize, path: &str) -> Self {
        let registers = vec![RegisterState { theta: 0.0, phi: 0.0, step: 0, token: 0 }; n];
        Self {
            registers: Arc::new(Mutex::new(registers)),
            path: path.into(),
        }
    }

    pub fn from_existing(registers: Arc<Mutex<Vec<RegisterState>>>, path: &str) -> Self {
        Self { registers, path: path.into() }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn set(&self, idx: usize, theta: Option<f64>, phi: Option<f64>) {
        let mut regs = self.registers.lock().unwrap();
        if idx < regs.len() {
            if let Some(t) = theta {
                regs[idx].theta = t;
            }
            if let Some(p) = phi {
                regs[idx].phi = p;
            }
        }
    }

    pub fn get(&self, idx: usize) -> Option<RegisterState> {
        self.registers.lock().unwrap().get(idx).cloned()
    }

    pub fn close(&self) {
        // In real impl: munmap
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bridge_rpc_roundtrip() {
        let br = Bridge::new(4, 0);
        let cl = BridgeClient::new(&br.base_url(), br.registers.clone());
        let st = cl.status();
        assert_eq!(st["n"], 4);

        cl.reset();
        let r = cl.set(2, 90.0, 180.0, 0, 3);
        assert_eq!(r["phi"], 180.0);
        assert_eq!(r["token"], 3);

        let regs = cl.registers();
        assert_eq!(regs[2].phi, 180.0);

        let s = cl.step(5);
        assert_eq!(s["step"], 5);
    }

    #[test]
    fn test_mmap_zero_copy_visibility() {
        let br = Bridge::new(4, 0);
        let mm = PhaseRegisters::from_existing(br.registers(), br.path());

        // Writer A (bridge) writes
        br.registers.lock().unwrap()[0].phi = 123.0;
        // Reader B (mmap) sees it
        let v_mm = mm.get(0).unwrap().phi;
        assert!((v_mm - 123.0).abs() < 1e-9);

        // Writer B (mmap) writes
        mm.set(3, Some(44.0), None);
        // Reader A (bridge) sees it
        let v_rpc = br.registers.lock().unwrap()[3].theta;
        assert!((v_rpc - 44.0).abs() < 1e-9);
    }
}