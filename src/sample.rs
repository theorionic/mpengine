//! Choosing the next token from the logits.

use crate::kernels::softmax_inplace;

#[derive(Clone, Debug)]
pub struct Sampler {
    /// 0 = greedy
    pub temperature: f32,
    /// keep the smallest set of tokens whose probability sums to top_p (1 = off)
    pub top_p: f32,
    /// keep the top_k most likely tokens (0 = off)
    pub top_k: usize,
    /// CTRL repetition penalty for tokens already in the text (1 = off),
    /// as memory_pool_model.generate.penalize_repeats
    pub repetition_penalty: f32,
    rng: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, top_k: usize, repetition_penalty: f32, seed: u64) -> Self {
        Sampler { temperature, top_p, top_k, repetition_penalty, rng: seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1 }
    }

    pub fn greedy() -> Self {
        Self::new(0.0, 1.0, 0, 1.0, 0)
    }

    fn uniform(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        ((self.rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn pick(&mut self, logits: &[f32], seen: &[u32]) -> u32 {
        let mut l = logits.to_vec();
        if self.repetition_penalty != 1.0 {
            let p = self.repetition_penalty;
            let mut done = vec![false; l.len()];
            for &t in seen {
                let t = t as usize;
                if !std::mem::replace(&mut done[t], true) {
                    l[t] = if l[t] > 0.0 { l[t] / p } else { l[t] * p };
                }
            }
        }
        if self.temperature <= 0.0 {
            // first index of the maximum, like argmax
            let mut best = 0;
            for (i, &v) in l.iter().enumerate() {
                if v > l[best] {
                    best = i;
                }
            }
            return best as u32;
        }
        let mut idx: Vec<u32> = (0..l.len() as u32).collect();
        idx.sort_unstable_by(|&a, &b| l[b as usize].total_cmp(&l[a as usize]));
        if self.top_k > 0 {
            idx.truncate(self.top_k);
        }
        let mut p: Vec<f32> = idx.iter().map(|&i| l[i as usize] / self.temperature).collect();
        softmax_inplace(&mut p);
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            let keep = p.iter().position(|&x| {
                acc += x;
                acc >= self.top_p
            });
            let n = keep.map_or(p.len(), |k| k + 1);
            p.truncate(n);
            let s: f32 = p.iter().sum();
            p.iter_mut().for_each(|x| *x /= s);
        }
        let mut u = self.uniform();
        for (j, &x) in p.iter().enumerate() {
            u -= x;
            if u <= 0.0 {
                return idx[j];
            }
        }
        idx[p.len() - 1]
    }
}
