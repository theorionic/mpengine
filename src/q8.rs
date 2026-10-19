//! Q8 weights packed for dot-product instructions.
//!
//! Values are int8 in blocks of 32 along a row, one f32 scale per block (as
//! `format::quantize_q8`). Rows are stored in groups of 4, interleaved so a
//! single SDOT (by element) yields 4 rows' partial sums for one token:
//!
//! ```text
//! group g, block b (128 bytes): for chunk j in 0..8 (4 values each):
//!     row 4g+0 [4 bytes], row 4g+1 [4], row 4g+2 [4], row 4g+3 [4]
//! scales: [group][block][4 rows]
//! ```
//!
//! No horizontal sums are needed, unlike row-major dot products: on a
//! Cortex-A77 the 4-row x 4-token tile runs ~43 multiply-adds per vector
//! instruction instead of ~18.

use crate::format::Q8_BLOCK;

pub const GROUP: usize = 4;
const GROUP_BLOCK_BYTES: usize = GROUP * Q8_BLOCK; // 128

/// Pack row-major int8 [rows, cols] and scales [rows, cols / 32] (rows % 4 == 0).
pub fn pack(q: &[i8], s: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(rows % GROUP == 0 && cols % Q8_BLOCK == 0);
    let nb = cols / Q8_BLOCK;
    let mut pq = vec![0i8; q.len()];
    let mut ps = vec![0f32; s.len()];
    for g in 0..rows / GROUP {
        for b in 0..nb {
            let dst = &mut pq[(g * nb + b) * GROUP_BLOCK_BYTES..(g * nb + b + 1) * GROUP_BLOCK_BYTES];
            for j in 0..8 {
                for i in 0..GROUP {
                    let src = (GROUP * g + i) * cols + b * Q8_BLOCK + j * 4;
                    dst[(j * GROUP + i) * 4..(j * GROUP + i) * 4 + 4].copy_from_slice(&q[src..src + 4]);
                }
            }
            for i in 0..GROUP {
                ps[(g * nb + b) * GROUP + i] = s[(GROUP * g + i) * nb + b];
            }
        }
    }
    (pq, ps)
}

/// Row `r` of a packed tensor back as f32.
pub fn unpack_row(pq: &[i8], ps: &[f32], cols: usize, r: usize, out: &mut [f32]) {
    let nb = cols / Q8_BLOCK;
    let (g, i) = (r / GROUP, r % GROUP);
    for b in 0..nb {
        let blk = &pq[(g * nb + b) * GROUP_BLOCK_BYTES..];
        let sc = ps[(g * nb + b) * GROUP + i];
        for j in 0..8 {
            for k in 0..4 {
                out[b * Q8_BLOCK + j * 4 + k] = blk[(j * GROUP + i) * 4 + k] as f32 * sc;
            }
        }
    }
}

/// One group of 4 rows (its packed blocks `w` and scales `ws`) against T
/// tokens: x[t] int8 rows, xs4 the tokens' block scales [block][4] (for
/// T < 4 only the first T lanes are used). out[t][i] = row i . token t.
pub fn group_dot<const T: usize>(w: &[i8], ws: &[f32], x: [&[i8]; T], xs4: &[f32], out: &mut [[f32; 4]; T]) {
    debug_assert!(T <= 4 && w.len() == x[0].len() * GROUP && ws.len() * 32 == w.len());
    #[cfg(target_arch = "aarch64")]
    if crate::kernels::has_dotprod() {
        return unsafe { neon::group_dot::<T>(w, ws, x, xs4, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() {
        return unsafe { avx2::group_dot::<T>(w, ws, x, xs4, out) };
    }
    group_dot_scalar::<T>(w, ws, x, xs4, out)
}

pub fn group_dot_scalar<const T: usize>(w: &[i8], ws: &[f32], x: [&[i8]; T], xs4: &[f32], out: &mut [[f32; 4]; T]) {
    let nb = ws.len() / GROUP;
    *out = [[0.0; 4]; T];
    for b in 0..nb {
        let blk = &w[b * GROUP_BLOCK_BYTES..(b + 1) * GROUP_BLOCK_BYTES];
        for t in 0..T {
            let xb = &x[t][b * Q8_BLOCK..(b + 1) * Q8_BLOCK];
            for i in 0..GROUP {
                let mut d = 0i32;
                for j in 0..8 {
                    for k in 0..4 {
                        d += blk[(j * GROUP + i) * 4 + k] as i32 * xb[j * 4 + k] as i32;
                    }
                }
                out[t][i] += d as f32 * ws[b * GROUP + i] * xs4[b * 4 + t];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    macro_rules! sdot_lane {
        ($acc:ident, $w:expr, $x:expr, $lane:literal) => {
            std::arch::asm!(concat!("sdot {a:v}.4s, {w:v}.16b, {x:v}.4b[", $lane, "]"),
                            a = inout(vreg) $acc, w = in(vreg) $w, x = in(vreg) $x, options(pure, nomem, nostack))
        };
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn group_dot<const T: usize>(w: &[i8], ws: &[f32], x: [&[i8]; T], xs4: &[f32], out: &mut [[f32; 4]; T]) {
        let nb = ws.len() / GROUP;
        let mut acc = [vdupq_n_f32(0.0); T];
        for b in 0..nb {
            let p = w.as_ptr().add(b * GROUP_BLOCK_BYTES);
            let wv: [int8x16_t; 8] = std::array::from_fn(|j| vld1q_s8(p.add(j * 16)));
            let s4 = vld1q_f32(ws.as_ptr().add(b * GROUP));
            let xsv = vld1q_f32(xs4.as_ptr().add(b * 4));
            for t in 0..T {
                let x0 = vld1q_s8(x[t].as_ptr().add(b * Q8_BLOCK));
                let x1 = vld1q_s8(x[t].as_ptr().add(b * Q8_BLOCK + 16));
                let mut d = vdupq_n_s32(0);
                sdot_lane!(d, wv[0], x0, 0);
                sdot_lane!(d, wv[1], x0, 1);
                sdot_lane!(d, wv[2], x0, 2);
                sdot_lane!(d, wv[3], x0, 3);
                sdot_lane!(d, wv[4], x1, 0);
                sdot_lane!(d, wv[5], x1, 1);
                sdot_lane!(d, wv[6], x1, 2);
                sdot_lane!(d, wv[7], x1, 3);
                let sc = match t {
                    0 => vmulq_laneq_f32::<0>(s4, xsv),
                    1 => vmulq_laneq_f32::<1>(s4, xsv),
                    2 => vmulq_laneq_f32::<2>(s4, xsv),
                    _ => vmulq_laneq_f32::<3>(s4, xsv),
                };
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(d), sc);
            }
        }
        for t in 0..T {
            vst1q_f32(out[t].as_mut_ptr(), acc[t]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn group_dot<const T: usize>(w: &[i8], ws: &[f32], x: [&[i8]; T], xs4: &[f32], out: &mut [[f32; 4]; T]) {
        let nb = ws.len() / GROUP;
        let mut acc = [_mm_setzero_ps(); T];
        let ones = _mm256_set1_epi16(1);
        // lanes 0-3 take 4-byte chunk 2p of x, lanes 4-7 chunk 2p + 1
        let idx: [__m256i; 4] = std::array::from_fn(|p| {
            let (a, c) = (2 * p as i32, 2 * p as i32 + 1);
            _mm256_setr_epi32(a, a, a, a, c, c, c, c)
        });
        for b in 0..nb {
            let p = w.as_ptr().add(b * GROUP_BLOCK_BYTES) as *const __m256i;
            let wv: [__m256i; 4] = std::array::from_fn(|k| _mm256_loadu_si256(p.add(k)));
            let s4 = _mm_loadu_ps(ws.as_ptr().add(b * GROUP));
            for t in 0..T {
                let xv = _mm256_loadu_si256(x[t].as_ptr().add(b * Q8_BLOCK) as *const __m256i);
                let mut d = _mm256_setzero_si256();
                for k in 0..4 {
                    let xb = _mm256_permutevar8x32_epi32(xv, idx[k]);
                    // maddubs needs one unsigned side: |x| and w with x's sign
                    let prod = _mm256_maddubs_epi16(_mm256_sign_epi8(xb, xb), _mm256_sign_epi8(wv[k], xb));
                    d = _mm256_add_epi32(d, _mm256_madd_epi16(prod, ones));
                }
                let d4 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
                let sc = _mm_mul_ps(s4, _mm_set1_ps(*xs4.get_unchecked(b * 4 + t)));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(d4), sc, acc[t]);
            }
        }
        for t in 0..T {
            _mm_storeu_ps(out[t].as_mut_ptr(), acc[t]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::quantize_q8;

    #[test]
    fn packed_kernels_match_the_unpacked_math() {
        let (rows, cols) = (12usize, 96usize);
        let mut x = 7u64;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        };
        let wf: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
        let mut q = vec![0i8; wf.len()];
        let mut s = vec![0f32; wf.len() / 32];
        quantize_q8(&wf, &mut q, &mut s);
        let (pq, ps) = pack(&q, &s, rows, cols);
        let nb = cols / 32;
        let toks: Vec<(Vec<i8>, Vec<f32>)> = (0..4)
            .map(|_| {
                let v: Vec<f32> = (0..cols).map(|_| rnd()).collect();
                let mut tq = vec![0i8; cols];
                let mut ts = vec![0f32; nb];
                quantize_q8(&v, &mut tq, &mut ts);
                (tq, ts)
            })
            .collect();
        let mut xs4 = vec![0f32; nb * 4];
        for b in 0..nb {
            for t in 0..4 {
                xs4[b * 4 + t] = toks[t].1[b];
            }
        }
        let mut row = vec![0f32; cols];
        for g in 0..rows / 4 {
            let w = &pq[g * nb * 128..(g + 1) * nb * 128];
            let ws = &ps[g * nb * 4..(g + 1) * nb * 4];
            let mut o4 = [[0f32; 4]; 4];
            group_dot::<4>(w, ws, [&toks[0].0, &toks[1].0, &toks[2].0, &toks[3].0], &xs4, &mut o4);
            let mut o1 = [[0f32; 4]; 1];
            let xs1: Vec<f32> = (0..nb).flat_map(|b| [toks[2].1[b], 0.0, 0.0, 0.0]).collect();
            group_dot::<1>(w, ws, [&toks[2].0], &xs1, &mut o1);
            for i in 0..4 {
                let r = 4 * g + i;
                unpack_row(&pq, &ps, cols, r, &mut row);
                for (j, v) in row.iter().enumerate() {
                    assert!((v - q[r * cols + j] as f32 * s[r * nb + j / 32]).abs() < 1e-6);
                }
                for t in 0..4 {
                    let want: f32 = (0..cols).map(|j| row[j] * toks[t].0[j] as f32 * toks[t].1[j / 32]).sum();
                    assert!((o4[t][i] - want).abs() < 1e-3 * (1.0 + want.abs()), "row {r} token {t}: {} vs {want}", o4[t][i]);
                }
                assert!((o1[0][i] - o4[2][i]).abs() < 1e-4 * (1.0 + o4[2][i].abs()));
            }
        }
    }
}
