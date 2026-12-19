//! Replay buffer of compact positions; encoding happens when a batch is sampled.

use crate::encode::{encode, legal_mask, GLOBALS, PLANE_LEN};
use crate::game::Game;
use crate::rng::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Sample {
    pub game: Game,
    pub me: u8,
    /// Policy target in the unmirrored relative frame (forward, left, right).
    pub policy: [f32; 3],
    /// Value targets in value_order(game, me).
    pub value: [f32; 4],
}

#[derive(Serialize, Deserialize)]
pub struct Replay {
    pub buf: Vec<Sample>,
    pub cap: usize,
    pub next: usize,
    pub total_added: u64,
}

pub struct Batch {
    pub planes: Vec<u8>,
    pub glob: Vec<f32>,
    pub policy: Vec<f32>,
    pub value: Vec<f32>,
    pub mask: Vec<f32>,
}

impl Replay {
    pub fn new(cap: usize) -> Replay {
        Replay { buf: Vec::new(), cap, next: 0, total_added: 0 }
    }
    pub fn len(&self) -> usize {
        self.buf.len()
    }
    pub fn set_cap(&mut self, cap: usize) {
        if cap < self.buf.len() {
            // keep the most recent `cap` samples
            let mut v: Vec<Sample> = Vec::with_capacity(cap);
            let n = self.buf.len();
            for k in 0..cap {
                let idx = (self.next + n - cap + k) % n;
                v.push(self.buf[idx].clone());
            }
            self.buf = v;
            self.next = 0;
        }
        self.cap = cap;
    }
    pub fn add(&mut self, s: Sample) {
        self.total_added += 1;
        if self.buf.len() < self.cap {
            self.buf.push(s);
            self.next = self.buf.len() % self.cap.max(1);
        } else {
            self.buf[self.next] = s;
            self.next = (self.next + 1) % self.cap;
        }
    }
    pub fn sample(&self, batch: usize, rng: &mut Rng, mirror_aug: bool) -> Batch {
        let n = self.buf.len();
        let picks: Vec<(usize, bool)> = (0..batch)
            .map(|_| (rng.below(n as u32) as usize, mirror_aug && rng.below(2) == 1))
            .collect();
        encode_samples(&self.buf, &picks)
    }
    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let f = std::io::BufWriter::new(std::fs::File::create(path)?);
        bincode::serialize_into(f, self).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }
    pub fn load(path: &str) -> std::io::Result<Replay> {
        let f = std::io::BufReader::new(std::fs::File::open(path)?);
        bincode::deserialize_from(f).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
    }
}

pub fn encode_samples(buf: &[Sample], picks: &[(usize, bool)]) -> Batch {
    let b = picks.len();
    let mut out = Batch {
        planes: vec![0u8; b * PLANE_LEN],
        glob: vec![0f32; b * GLOBALS],
        policy: vec![0f32; b * 3],
        value: vec![0f32; b * 4],
        mask: vec![0f32; b * 3],
    };
    out.planes
        .par_chunks_mut(PLANE_LEN)
        .zip(out.glob.par_chunks_mut(GLOBALS))
        .zip(out.policy.par_chunks_mut(3))
        .zip(out.value.par_chunks_mut(4))
        .zip(out.mask.par_chunks_mut(3))
        .zip(picks.par_iter())
        .for_each(|(((((pl, gl), po), va), ma), &(i, mir))| {
            let s = &buf[i];
            encode(&s.game, s.me as usize, mir, pl, gl);
            let p = s.policy;
            let p = if mir { [p[0], p[2], p[1]] } else { p };
            po.copy_from_slice(&p);
            va.copy_from_slice(&s.value);
            let m = legal_mask(&s.game, s.me as usize, mir);
            for a in 0..3 {
                ma[a] = if m[a] { 1.0 } else { 0.0 };
            }
        });
    out
}
