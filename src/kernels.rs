//! CPU kernels: dot products of f32 activations with f32 or bf16 weight
//! rows, picked at run time (AVX2 + FMA on x86-64, NEON on aarch64, plain
//! Rust elsewhere). Decoding one token is bound by reading the weights, so
//! the bf16 paths read half the bytes and widen to f32 in registers.

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round to nearest even (NaN stays NaN).
#[inline]
pub fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if f.is_nan() {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = match (e, m) {
        (0, 0) => s,
        (0, _) => {
            // subnormal: renormalise
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            s | (e << 23) | ((m & 0x3ff) << 13)
        }
        (31, _) => s | 0x7f80_0000 | (m << 13),
        _ => s | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        0 => {
            let ok = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            S.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
        s => s == 2,
    }
}

/// Name of the kernel set in use, for logs.
pub fn isa() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return "avx2+fma";
    }
    #[cfg(target_arch = "aarch64")]
    return if has_dotprod() { "neon+dotprod" } else { "neon" };
    #[allow(unreachable_code)]
    "scalar"
}

// ------------------------------------------------------------------ scalar

fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let n = a.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for j in 0..8 {
            s[j] += a[i + j] * b[i + j];
        }
    }
    let mut t: f32 = s.iter().sum();
    for i in n..a.len() {
        t += a[i] * b[i];
    }
    t
}

fn dot_bf16_scalar(w: &[u16], x: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let n = w.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for j in 0..8 {
            s[j] += bf16_to_f32(w[i + j]) * x[i + j];
        }
    }
    let mut t: f32 = s.iter().sum();
    for i in n..w.len() {
        t += bf16_to_f32(w[i]) * x[i];
    }
    t
}

// -------------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn load_bf16(p: *const u16) -> __m256 {
        let h = _mm_loadu_si128(p as *const __m128i);
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), s1);
            i += 16;
        }
        if i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), s0);
            i += 8;
        }
        let mut t = hsum(_mm256_add_ps(s0, s1));
        while i < n {
            t += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        t
    }

    /// Four weight rows against one x (x is loaded once per step).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4_bf16(w: [&[u16]; 4], x: &[f32]) -> [f32; 4] {
        let n = x.len();
        let px = x.as_ptr();
        let p = [w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr()];
        let mut s = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(px.add(i));
            for r in 0..4 {
                s[r] = _mm256_fmadd_ps(load_bf16(p[r].add(i)), xv, s[r]);
            }
            i += 8;
        }
        let mut out = [hsum(s[0]), hsum(s[1]), hsum(s[2]), hsum(s[3])];
        while i < n {
            for r in 0..4 {
                out[r] += super::bf16_to_f32(*p[r].add(i)) * *px.add(i);
            }
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4_f32(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
        let n = x.len();
        let px = x.as_ptr();
        let p = [w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr()];
        let mut s = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(px.add(i));
            for r in 0..4 {
                s[r] = _mm256_fmadd_ps(_mm256_loadu_ps(p[r].add(i)), xv, s[r]);
            }
            i += 8;
        }
        let mut out = [hsum(s[0]), hsum(s[1]), hsum(s[2]), hsum(s[3])];
        while i < n {
            for r in 0..4 {
                out[r] += *p[r].add(i) * *px.add(i);
            }
            i += 1;
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tile4x4_f32(a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
        let n = a[0].len();
        let mut acc = [[_mm256_setzero_ps(); 4]; 4];
        let mut k = 0;
        while k + 8 <= n {
            let av: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(a[i].as_ptr().add(k)));
            let bv: [__m256; 4] = std::array::from_fn(|j| _mm256_loadu_ps(b[j].as_ptr().add(k)));
            for i in 0..4 {
                for j in 0..4 {
                    acc[i][j] = _mm256_fmadd_ps(av[i], bv[j], acc[i][j]);
                }
            }
            k += 8;
        }
        let mut out = [[0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                out[i][j] = hsum(acc[i][j]);
                for kk in k..n {
                    out[i][j] += a[i][kk] * b[j][kk];
                }
            }
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_bf16(acc: &mut [f32], a: f32, row: &[u16]) {
        let n = acc.len();
        let (pa, pr) = (acc.as_mut_ptr(), row.as_ptr());
        let av = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(pa.add(i), _mm256_fmadd_ps(av, load_bf16(pr.add(i)), _mm256_loadu_ps(pa.add(i))));
            i += 8;
        }
        while i < n {
            *pa.add(i) += a * super::bf16_to_f32(*pr.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_f32(acc: &mut [f32], a: f32, row: &[f32]) {
        let n = acc.len();
        let (pa, pr) = (acc.as_mut_ptr(), row.as_ptr());
        let av = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(pa.add(i), _mm256_fmadd_ps(av, _mm256_loadu_ps(pr.add(i)), _mm256_loadu_ps(pa.add(i))));
            i += 8;
        }
        while i < n {
            *pa.add(i) += a * *pr.add(i);
            i += 1;
        }
    }
}

// -------------------------------------------------------------------- NEON

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(always)]
    unsafe fn load_bf16(p: *const u16) -> float32x4_t {
        vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(p)))
    }

    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0;
        while i + 8 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            i += 8;
        }
        let mut t = vaddvq_f32(vaddq_f32(s0, s1));
        while i < n {
            t += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        t
    }

    pub unsafe fn dot4_bf16(w: [&[u16]; 4], x: &[f32]) -> [f32; 4] {
        let n = x.len();
        let px = x.as_ptr();
        let p = [w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr()];
        let mut s = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 4 <= n {
            let xv = vld1q_f32(px.add(i));
            for r in 0..4 {
                s[r] = vfmaq_f32(s[r], load_bf16(p[r].add(i)), xv);
            }
            i += 4;
        }
        let mut out = [vaddvq_f32(s[0]), vaddvq_f32(s[1]), vaddvq_f32(s[2]), vaddvq_f32(s[3])];
        while i < n {
            for r in 0..4 {
                out[r] += super::bf16_to_f32(*p[r].add(i)) * *px.add(i);
            }
            i += 1;
        }
        out
    }

    pub unsafe fn dot4_f32(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
        let n = x.len();
        let px = x.as_ptr();
        let p = [w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr()];
        let mut s = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 4 <= n {
            let xv = vld1q_f32(px.add(i));
            for r in 0..4 {
                s[r] = vfmaq_f32(s[r], vld1q_f32(p[r].add(i)), xv);
            }
            i += 4;
        }
        let mut out = [vaddvq_f32(s[0]), vaddvq_f32(s[1]), vaddvq_f32(s[2]), vaddvq_f32(s[3])];
        while i < n {
            for r in 0..4 {
                out[r] += *p[r].add(i) * *px.add(i);
            }
            i += 1;
        }
        out
    }

    /// out[i][j] = a[i] . b[j] (length a multiple of 4)
    pub unsafe fn tile4x4_f32(a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
        let n = a[0].len();
        let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
        let mut k = 0;
        while k + 4 <= n {
            let av = [vld1q_f32(a[0].as_ptr().add(k)), vld1q_f32(a[1].as_ptr().add(k)), vld1q_f32(a[2].as_ptr().add(k)), vld1q_f32(a[3].as_ptr().add(k))];
            let bv = [vld1q_f32(b[0].as_ptr().add(k)), vld1q_f32(b[1].as_ptr().add(k)), vld1q_f32(b[2].as_ptr().add(k)), vld1q_f32(b[3].as_ptr().add(k))];
            for i in 0..4 {
                for j in 0..4 {
                    acc[i][j] = vfmaq_f32(acc[i][j], av[i], bv[j]);
                }
            }
            k += 4;
        }
        let mut out = [[0f32; 4]; 4];
        for i in 0..4 {
            // lane-sum 4 accumulators at once: pairwise adds give [s0, s1, s2, s3]
            let s = vpaddq_f32(vpaddq_f32(acc[i][0], acc[i][1]), vpaddq_f32(acc[i][2], acc[i][3]));
            vst1q_f32(out[i].as_mut_ptr(), s);
        }
        out
    }

    pub unsafe fn axpy_bf16(acc: &mut [f32], a: f32, row: &[u16]) {
        let n = acc.len();
        let (pa, pr) = (acc.as_mut_ptr(), row.as_ptr());
        let av = vdupq_n_f32(a);
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(pa.add(i), vfmaq_f32(vld1q_f32(pa.add(i)), av, load_bf16(pr.add(i))));
            i += 4;
        }
        while i < n {
            *pa.add(i) += a * super::bf16_to_f32(*pr.add(i));
            i += 1;
        }
    }

    pub unsafe fn axpy_f32(acc: &mut [f32], a: f32, row: &[f32]) {
        let n = acc.len();
        let (pa, pr) = (acc.as_mut_ptr(), row.as_ptr());
        let av = vdupq_n_f32(a);
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(pa.add(i), vfmaq_f32(vld1q_f32(pa.add(i)), av, vld1q_f32(pr.add(i))));
            i += 4;
        }
        while i < n {
            *pa.add(i) += a * *pr.add(i);
            i += 1;
        }
    }
}

// ---------------------------------------------------------------- dispatch

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::dot_f32(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { neon::dot_f32(a, b) };
    #[allow(unreachable_code)]
    dot_f32_scalar(a, b)
}

pub fn dot4_bf16(w: [&[u16]; 4], x: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::dot4_bf16(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { neon::dot4_bf16(w, x) };
    #[allow(unreachable_code)]
    [dot_bf16_scalar(w[0], x), dot_bf16_scalar(w[1], x), dot_bf16_scalar(w[2], x), dot_bf16_scalar(w[3], x)]
}

pub fn dot4_f32(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::dot4_f32(w, x) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { neon::dot4_f32(w, x) };
    #[allow(unreachable_code)]
    [dot_f32_scalar(w[0], x), dot_f32_scalar(w[1], x), dot_f32_scalar(w[2], x), dot_f32_scalar(w[3], x)]
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn has_dotprod() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        0 => {
            let ok = std::arch::is_aarch64_feature_detected!("dotprod");
            S.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
        s => s == 2,
    }
}

/// out[i][j] = a[i] . b[j] (4 queries x 4 keys: attention scores, routing)
pub fn tile4x4_f32(a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::tile4x4_f32(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if a[0].len() % 4 == 0 {
        return unsafe { neon::tile4x4_f32(a, b) };
    }
    std::array::from_fn(|i| std::array::from_fn(|j| dot_f32_scalar(a[i], b[j])))
}

pub fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    dot4_bf16([w, w, w, w], x)[0]
}

/// acc += a * row
pub fn axpy_bf16(acc: &mut [f32], a: f32, row: &[u16]) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::axpy_bf16(acc, a, row) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { neon::axpy_bf16(acc, a, row) };
    #[allow(unreachable_code)]
    for (o, &r) in acc.iter_mut().zip(row) {
        *o += a * bf16_to_f32(r);
    }
}

pub fn axpy_f32(acc: &mut [f32], a: f32, row: &[f32]) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { avx2::axpy_f32(acc, a, row) };
    }
    #[cfg(target_arch = "aarch64")]
    return unsafe { neon::axpy_f32(acc, a, row) };
    #[allow(unreachable_code)]
    for (o, &r) in acc.iter_mut().zip(row) {
        *o += a * r;
    }
}

// ------------------------------------------------------- elementwise ops

/// Flax LayerNorm (eps 1e-6): (x - mean) / sqrt(var + eps) * scale + bias.
pub fn layer_norm(x: &[f32], scale: &[f32], bias: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-6).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * scale[i] + bias[i];
    }
}

/// tanh as a rational function (Eigen's ptanh_float): relative error ~1e-7,
/// no branches or library calls, so loops over it vectorize. The system
/// tanhf costs ~30 ns on a phone core, which made GELU a large part of prefill.
#[inline(always)]
pub fn tanh_fast(x: f32) -> f32 {
    let x = x.clamp(-7.998_811_7, 7.998_811_7);
    let x2 = x * x;
    let p = x2 * -2.760_768_5e-16 + 2.000_187_9e-13;
    let p = x2 * p + -8.604_671_5e-11;
    let p = x2 * p + 5.122_297_1e-8;
    let p = x2 * p + 1.485_722_4e-5;
    let p = x2 * p + 6.372_619_3e-4;
    let p = x2 * p + 4.893_524_6e-3;
    let q = x2 * 1.198_258_4e-6 + 1.185_347_1e-4;
    let q = x2 * q + 2.268_434_6e-3;
    let q = x2 * q + 4.893_525_2e-3;
    x * p / q
}

/// exp by range reduction (x = n ln2 + r) and a degree-6 polynomial:
/// relative error ~2e-7, branch-free like tanh_fast.
#[inline(always)]
pub fn exp_fast(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 12_582_912.0) - 12_582_912.0; // round to nearest
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let p = r * (1.0 / 720.0) + 1.0 / 120.0;
    let p = r * p + 1.0 / 24.0;
    let p = r * p + 1.0 / 6.0;
    let p = r * p + 0.5;
    let p = r * r * p + r + 1.0;
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// Flax nn.gelu (tanh approximation).
#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2 / pi)
    0.5 * x * (1.0 + tanh_fast(C * (x + 0.044715 * x * x * x)))
}

pub fn gelu_inplace(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = gelu(*v));
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp_fast(-x))
}

pub fn softmax_inplace(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v = exp_fast(*v - m));
    let inv = 1.0 / x.iter().sum::<f32>();
    x.iter_mut().for_each(|v| *v *= inv);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_trip() {
        for &f in &[0.0f32, 1.0, -2.5, 3.140625, 2f32.powi(-60), 65280.0] {
            assert_eq!(bf16_to_f32(f32_to_bf16(f)), f);
        }
        // ties to even: 1 + 2^-8 is halfway between 1 and 1 + 2^-7
        assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 1.0 / 256.0)), 1.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    }

    #[test]
    fn fast_math_is_accurate() {
        let mut worst = (0f32, 0f32);
        for i in -20000..=20000 {
            let x = i as f32 * 0.001;
            let e = (tanh_fast(x) - x.tanh()).abs() / x.tanh().abs().max(1e-6);
            worst.0 = worst.0.max(if x.abs() < 1e-3 { 0.0 } else { e });
            let x = i as f32 * 0.004;
            worst.1 = worst.1.max((exp_fast(x) - x.exp()).abs() / x.exp());
        }
        assert!(worst.0 < 2e-6 && worst.1 < 1e-6, "tanh {:.1e}, exp {:.1e}", worst.0, worst.1);
        assert_eq!(exp_fast(-1000.0), (-87f32).exp().max(0.0) * 0.0 + exp_fast(-87.0));
    }

    #[test]
    fn simd_matches_scalar() {
        for n in [1usize, 7, 8, 15, 16, 33, 768] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.1).collect();
            let rows: Vec<Vec<f32>> = (0..4).map(|r| (0..n).map(|i| ((i + r) % 7) as f32 * 0.25 - 0.5).collect()).collect();
            let rows16: Vec<Vec<u16>> = rows.iter().map(|r| r.iter().map(|&v| f32_to_bf16(v)).collect()).collect();
            let want: Vec<f32> = rows.iter().map(|r| dot_f32_scalar(r, &x)).collect();
            let got = dot4_f32([&rows[0], &rows[1], &rows[2], &rows[3]], &x);
            let got16 = dot4_bf16([&rows16[0], &rows16[1], &rows16[2], &rows16[3]], &x);
            for r in 0..4 {
                assert!((got[r] - want[r]).abs() < 1e-4, "n={n}");
                assert!((got16[r] - want[r]).abs() < 1e-4, "n={n}"); // the values are exact in bf16
            }
            assert!((dot_f32(&rows[0], &x) - want[0]).abs() < 1e-4);
            let t = tile4x4_f32([&rows[0], &rows[1], &rows[2], &rows[3]], [&x, &rows[0], &rows[2], &x]);
            for i in 0..4 {
                for (j, other) in [&x, &rows[0], &rows[2], &x].iter().enumerate() {
                    let e = dot_f32_scalar(&rows[i], other);
                    assert!((t[i][j] - e).abs() < 1e-4 * (1.0 + e.abs()), "tile4x4 n={n}");
                }
            }
            let mut acc = vec![1.0f32; n];
            axpy_bf16(&mut acc, 2.0, &rows16[1]);
            for i in 0..n {
                assert!((acc[i] - (1.0 + 2.0 * rows[1][i])).abs() < 1e-6);
            }
        }
    }
}
