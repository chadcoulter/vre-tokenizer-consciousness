//! P3 — Ring Buffer + Optical Interconnect (sub-ns)
//!
//! Three cooperating pieces:
//! - RingBuffer: a circular FIFO bank (head/tail/count) holding weight or activation words
//! - OpticalInterconnect: a sub-ns link model. Moving one word bank->ALU costs a link latency plus serialization
//! - feed_timing(): honest scheduling of moving a full weight tensor from off-chip through the on-chip ring bank into the ALU

use serde::{Deserialize, Serialize};
use nalgebra::DVector;

pub const DEFAULT_WORD_BYTES: usize = 4; // fp32

/// Circular FIFO bank of `capacity` numeric words
#[derive(Debug, Clone)]
pub struct RingBuffer {
    capacity: usize,
    store: Vec<f32>,
    head: usize,
    tail: usize,
    count: usize,
}

impl RingBuffer {
    pub fn new(capacity: usize, fill: f32) -> Self {
        Self {
            capacity,
            store: vec![fill; capacity],
            head: 0,
            tail: 0,
            count: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn free(&self) -> usize {
        self.capacity - self.count
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn occupancy(&self) -> usize {
        self.count
    }

    pub fn reset(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.count = 0;
        self.store.fill(0.0);
    }

    /// Enqueue up to `free` words; returns (written, dropped). FIFO order preserved across wrap.
    pub fn put(&mut self, words: &[f32]) -> (usize, usize) {
        let written = words.len().min(self.free());
        if written > 0 {
            let i0 = self.head;
            let end = (i0 + written).min(self.capacity);
            self.store[i0..end].copy_from_slice(&words[..end - i0]);
            if end - i0 < written {
                self.store[0..written - (end - i0)].copy_from_slice(&words[end - i0..written]);
            }
            self.head = (self.head + written) % self.capacity;
            self.count += written;
        }
        (written, words.len() - written)
    }

    /// Dequeue up to `n` oldest words (FIFO); returns the array (len <= n)
    pub fn get(&mut self, n: usize) -> Vec<f32> {
        let n = n.min(self.count);
        if n == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0; n];
        let i0 = self.tail;
        let end = (i0 + n).min(self.capacity);
        out[..end - i0].copy_from_slice(&self.store[i0..end]);
        if end - i0 < n {
            out[end - i0..].copy_from_slice(&self.store[0..n - (end - i0)]);
        }
        self.tail = (self.tail + n) % self.capacity;
        self.count -= n;
        out
    }
}

/// Sub-ns optical link: per-word propagation `link_lat_ns` plus serialization `word_ns` across `lanes`
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OpticalInterconnect {
    pub link_lat_ns: f64,
    pub word_ns: f64,
    pub lanes: usize,
}

impl OpticalInterconnect {
    pub fn new(link_lat_ns: f64, word_ns: f64, lanes: usize) -> Self {
        assert!(lanes >= 1);
        assert!(link_lat_ns < 1.0, "interconnect must be sub-nanosecond");
        Self { link_lat_ns, word_ns, lanes }
    }

    /// Pipelined wall time for `words`:
    /// First word appears after `link_lat_ns`; a lane moves one word per `word_ns`;
    /// words are striped across lanes.
    pub fn transfer_ns(&self, words: usize) -> f64 {
        if words == 0 {
            return 0.0;
        }
        let per_lane = (words + self.lanes - 1) / self.lanes; // ceil
        self.link_lat_ns + (per_lane - 1) as f64 * self.word_ns
    }

    pub fn bandwidth_words_per_ns(&self) -> f64 {
        self.lanes as f64 / self.word_ns
    }
}

/// Result of feed_timing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedTimingResult {
    pub ok: bool,
    pub reason: Option<String>,
    pub w_shape: (usize, usize),
    pub words: usize,
    pub capacity_words: usize,
    pub passes: usize,
    pub per_pass_words: usize,
    pub words_across_alu_link: usize,
    pub dram_refill_words: usize,
    pub link_lat_ns: f64,
    pub word_ns: f64,
    pub lanes: usize,
    pub word_bytes: usize,
    pub total_link_ns: f64,
    pub per_pass_link_ns: f64,
    pub bandwidth_words_per_ns: f64,
    pub sub_ns: bool,
}

/// Honest schedule to deliver a weight tensor of `W_shape` (di x do) into the ALU
/// through an on-chip ring bank of `capacity` words over a sub-ns interconnect.
/// If the tensor exceeds bank capacity, it is streamed in refill passes.
pub fn feed_timing(
    w_shape: (usize, usize),
    capacity: usize,
    link_lat_ns: f64,
    word_ns: f64,
    lanes: usize,
    word_bytes: usize,
) -> FeedTimingResult {
    let (di, do_) = w_shape;
    let words = di * do_;
    let cap = capacity;
    let passes = if cap > 0 { (words + cap - 1) / cap } else { 0 };

    if passes == 0 {
        return FeedTimingResult {
            ok: false,
            reason: Some("zero-capacity bank".into()),
            w_shape: (di, do_),
            words,
            capacity_words: cap,
            passes: 0,
            per_pass_words: 0,
            words_across_alu_link: 0,
            dram_refill_words: 0,
            link_lat_ns,
            word_ns,
            lanes,
            word_bytes,
            total_link_ns: 0.0,
            per_pass_link_ns: 0.0,
            bandwidth_words_per_ns: 0.0,
            sub_ns: link_lat_ns < 1.0,
        };
    }

    let per_pass_words = if cap < words { cap } else { words };
    let link = OpticalInterconnect::new(link_lat_ns, word_ns, lanes);
    let per_pass_inter = link.transfer_ns(per_pass_words);
    let total_words_across_alu = passes * per_pass_words;
    let total_link_ns = passes as f64 * per_pass_inter;
    let dram_words = passes * per_pass_words - words; // extra off-chip reads

    FeedTimingResult {
        ok: true,
        reason: None,
        w_shape: (di, do_),
        words,
        capacity_words: cap,
        passes,
        per_pass_words,
        words_across_alu_link: total_words_across_alu,
        dram_refill_words: dram_words,
        link_lat_ns,
        word_ns,
        lanes,
        word_bytes,
        total_link_ns,
        per_pass_link_ns: per_pass_inter,
        bandwidth_words_per_ns: link.bandwidth_words_per_ns(),
        sub_ns: link.link_lat_ns < 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ring_fifo_and_overflow() {
        let mut rb = RingBuffer::new(8, 0.0);
        let (w, d) = rb.put(&[0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!((w, d), (5, 0));
        let got = rb.get(5);
        assert_eq!(got, vec![0.0, 1.0, 2.0, 3.0, 4.0]);

        // wrap-around: fill to full, read some, write more
        let mut rb2 = RingBuffer::new(6, 0.0);
        rb2.put(&[0.0, 1.0, 2.0, 3.0]);
        rb2.get(2);
        let (w3, d3) = rb2.put(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        // free after put4/get2 = 4; put10 -> written4, dropped6; count = 4-2+4 = 6
        assert_eq!((w3, d3), (4, 6));
        assert_eq!(rb2.count(), 6);
    }

    #[test]
    fn test_link_monotonic_and_subns() {
        let inter = OpticalInterconnect::new(0.05, 0.02, 1);
        let t100 = inter.transfer_ns(100);
        let t1000 = inter.transfer_ns(1000);
        assert!(t1000 > t100);
        assert!(inter.link_lat_ns < 1.0);

        // lanes speed it up
        let t_lanes = OpticalInterconnect::new(0.05, 0.02, 8).transfer_ns(1000);
        assert!(t_lanes < t1000);
    }

    #[test]
    fn test_feed_timing_pass_overhead() {
        // big weight matrix not fitting a small bank -> multi-pass refill overhead
        let small = feed_timing((64, 64), 500, 0.05, 0.02, 1, 4); // 4096 words > 500 -> 9 passes
        let big = feed_timing((64, 64), 8192, 0.05, 0.02, 1, 4);  // fits -> 1 pass

        assert_eq!(small.passes, 9);
        assert!(small.dram_refill_words > 0);
        assert_eq!(big.passes, 1);
        assert_eq!(big.dram_refill_words, 0);
    }

    #[test]
    fn test_optical_interconnect_bandwidth() {
        let inter = OpticalInterconnect::new(0.05, 0.02, 4);
        assert_eq!(inter.bandwidth_words_per_ns(), 4.0 / 0.02);
    }
}