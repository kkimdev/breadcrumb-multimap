//! Hardware-dependent code (CPU architecture, cache, SIMD). (internal)
//!
//! `raw.rs` decides how the map stores data. This module only answers "how do we do that quickly on
//! this CPU".
//!
//! The CPU path is chosen by type (a zero-sized type implementing [`Cpu`]). The map takes that type
//! as a generic argument, so lookups and inserts never re-check CPU features and call only the path
//! fixed at compile time. CPU feature detection runs once, when the map is built, through
//! [`Cpu::detect`]. Every path produces the same results as [`Scalar`], and tests compare them.
//!
//! Assumptions that may need retuning per hardware:
//! - Cache line of 64 bytes (`CACHE_LINE_BYTES`). x86 and most arm64 servers use 64 bytes. Apple
//!   M-series uses 128 bytes, so two headers share one line, which does not affect correctness.
//! - Byte search: x86 compares 32 bytes at a time with AVX2, arm64 compares 16 bytes at a time with
//!   NEON.
//! - Bit select: x86 uses BMI2 `pdep`. arm64 has no equivalent instruction, so it uses the scalar
//!   path. On AMD Zen 1 and 2, `pdep` is very slow (microcoded), but we do not distinguish them for
//!   now.
//! - On x86, AVX2 and BMI2 are detected together. If either is missing, the scalar path is used.
//!   Both features arrived together with Haswell.
//! - Prefetch: `prefetcht0` on x86, `prfm pldl1keep` on arm64. Other architectures do nothing. The
//!   caller decides how many items ahead to prefetch (the prefetch distance).

/// Cache line size in bytes. The buffer start and the start of each separately placed region are
/// aligned to this unit.
pub(crate) const CACHE_LINE_BYTES: usize = 64;

/// The CPU path the map uses. A value of an implementing type is proof that this CPU can use that
/// path.
///
/// Values are obtained only through [`Cpu::detect`], so holding a SIMD path value makes executing
/// its instructions safe.
pub trait Cpu: Copy + Send + Sync + 'static {
    /// Returns a value if this CPU supports the path.
    fn detect() -> Option<Self>;

    /// Finds the first position in `plane[from..end]` equal to `byte`. Requires `end <=
    /// plane.len()`.
    fn find_byte(self, plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize>;

    /// Finds the position of the `k`-th set bit (counting from 0) in `word`. `word` must have more
    /// than `k` set bits.
    fn select_in_word(self, word: u64, k: u32) -> u32;
}

/// The scalar path, usable on every architecture. The reference for the other paths.
#[derive(Clone, Copy, Debug)]
pub struct Scalar;

impl Cpu for Scalar {
    fn detect() -> Option<Self> {
        Some(Scalar)
    }

    #[inline]
    fn find_byte(self, plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize> {
        find_byte_scalar(plane, from, end, byte)
    }

    #[inline]
    fn select_in_word(self, word: u64, k: u32) -> u32 {
        select_in_word_scalar(word, k)
    }
}

/// The x86-64 AVX2 (byte search) and BMI2 (bit select) path. A value is created only when both
/// features are present.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug)]
pub struct Avx2Bmi2(());

#[cfg(target_arch = "x86_64")]
impl Cpu for Avx2Bmi2 {
    fn detect() -> Option<Self> {
        (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("bmi2")).then_some(Self(()))
    }

    #[inline]
    fn find_byte(self, plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize> {
        // SAFETY: `self` exists only when `detect` has confirmed AVX2.
        unsafe { find_byte_avx2(plane, from, end, byte) }
    }

    #[inline]
    fn select_in_word(self, word: u64, k: u32) -> u32 {
        // SAFETY: `self` exists only when `detect` has confirmed BMI2.
        unsafe { select_in_word_bmi2(word, k) }
    }
}

/// The arm64 NEON path. NEON is always present on arm64, so detection always succeeds. Bit select
/// uses the scalar path.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug)]
pub struct Neon;

#[cfg(target_arch = "aarch64")]
impl Cpu for Neon {
    fn detect() -> Option<Self> {
        Some(Neon)
    }

    #[inline]
    fn find_byte(self, plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize> {
        find_byte_neon(plane, from, end, byte)
    }

    #[inline]
    fn select_in_word(self, word: u64, k: u32) -> u32 {
        select_in_word_scalar(word, k)
    }
}

/// The fastest path on this architecture. If this CPU does not support it, the map uses [`Scalar`].
#[cfg(target_arch = "x86_64")]
pub type Simd = Avx2Bmi2;
#[cfg(target_arch = "aarch64")]
pub type Simd = Neon;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub type Simd = Scalar;

/// Hints that the cache line at `p` should be prefetched into the cache. An invalid address neither
/// reads memory nor faults.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn prefetch_read(p: *const u8) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    // SAFETY: A prefetch is only a hint, so an invalid address causes no read or fault.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p as *const i8) }
}

/// Hints that the cache line at `p` should be prefetched into the L1 cache (`prfm pldl1keep`).
#[cfg(target_arch = "aarch64")]
#[inline]
pub(crate) fn prefetch_read(p: *const u8) {
    // SAFETY: PRFM is a hint instruction, so an invalid address causes no fault and it changes no
    // registers or memory.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) p,
            options(nostack, readonly, preserves_flags)
        );
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
pub(crate) fn prefetch_read(_p: *const u8) {}

/// Finds the position of the `k`-th set bit in `word` with `pdep` (BMI2, which deposits bits at
/// mask positions).
///
/// # Safety
/// The caller must verify that BMI2 is supported.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn select_in_word_bmi2(word: u64, k: u32) -> u32 {
    use std::arch::x86_64::_pdep_u64;
    // Depositing `1 << k` into the set-bit positions of `word` leaves only the `k`-th set bit.
    _pdep_u64(1u64 << k, word).trailing_zeros()
}

/// Finds the position of the `k`-th set bit in `word`: first its byte, from the number of set bits
/// up to each byte, then the bit within it.
fn select_in_word_scalar(word: u64, k: u32) -> u32 {
    const BYTES: u64 = 0x0101_0101_0101_0101;
    let pairs = word - ((word >> 1) & (0x55 * BYTES));
    let nibbles = (pairs & (0x33 * BYTES)) + ((pairs >> 2) & (0x33 * BYTES));
    // Byte `b` holds the number of set bits in bytes `0..=b`.
    let ones = ((nibbles + (nibbles >> 4)) & (0x0f * BYTES)).wrapping_mul(BYTES);
    // The top bit of byte `b` is set where that number is above `k`. A count is at most 64, so no
    // byte carries into the next.
    let above = (ones + u64::from(127 - k) * BYTES) & (0x80 * BYTES);
    assert!(above != 0, "word has no bit {k}");
    let start = above.trailing_zeros() - 7;
    let before = ((ones << 8) >> start) as u8;
    let mut rest = word >> start;
    for _ in u32::from(before)..k {
        rest &= rest - 1;
    }
    start + rest.trailing_zeros()
}

/// Finds the first position in `plane[from..end]` equal to `byte`, one byte at a time.
fn find_byte_scalar(plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize> {
    (from..end).find(|&pos| plane[pos] == byte)
}

/// Finds the first position in `plane[from..end]` equal to `byte` with AVX2, 32 bytes at a time.
///
/// # Safety
/// The caller must verify that AVX2 is supported.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_byte_avx2(plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
    };

    let mut pos = from;
    while pos < end {
        if pos + 32 > plane.len() {
            return find_byte_scalar(plane, pos, end, byte);
        }
        // SAFETY: `pos + 32 <= plane.len()`, so the 32-byte read lies inside `plane`. The read is
        // unaligned.
        let mask = unsafe {
            let v = _mm256_loadu_si256(plane.as_ptr().add(pos).cast::<__m256i>());
            let needle = _mm256_set1_epi8(byte as i8);
            _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, needle)) as u32
        };
        // Discard slots past `end`.
        let width = end - pos;
        let mask = if width < 32 {
            mask & ((1u32 << width) - 1)
        } else {
            mask
        };
        if mask != 0 {
            return Some(pos + mask.trailing_zeros() as usize);
        }
        pos += 32;
    }
    None
}

/// Finds the first position in `plane[from..end]` equal to `byte` with NEON, 16 bytes at a time.
/// NEON is always present on arm64.
///
/// arm64 has no x86 `movemask`. Instead, the comparison result (16 bytes, 0xFF where equal) is
/// viewed as 16-bit lanes and narrowed by a right shift of 4 bits (SHRN), producing a 64-bit mask
/// with 4 bits per byte. The first match position is `trailing_zeros / 4`.
#[cfg(target_arch = "aarch64")]
fn find_byte_neon(plane: &[u8], from: usize, end: usize, byte: u8) -> Option<usize> {
    use std::arch::aarch64::{
        vceqq_u8, vdupq_n_u8, vget_lane_u64, vld1q_u8, vreinterpret_u64_u8, vreinterpretq_u16_u8,
        vshrn_n_u16,
    };

    let mut pos = from;
    while pos < end {
        if pos + 16 > plane.len() {
            return find_byte_scalar(plane, pos, end, byte);
        }
        // SAFETY: `pos + 16 <= plane.len()`, so the 16-byte read lies inside `plane`. NEON is a
        // baseline arm64 feature.
        let mask = unsafe {
            let v = vld1q_u8(plane.as_ptr().add(pos));
            let equal = vceqq_u8(v, vdupq_n_u8(byte));
            let narrowed = vshrn_n_u16::<4>(vreinterpretq_u16_u8(equal));
            vget_lane_u64::<0>(vreinterpret_u64_u8(narrowed))
        };
        // Discard slots past `end`. Each slot is 4 mask bits.
        let width = end - pos;
        let mask = if width < 16 {
            mask & ((1u64 << (4 * width)) - 1)
        } else {
            mask
        };
        if mask != 0 {
            return Some(pos + (mask.trailing_zeros() / 4) as usize);
        }
        pos += 16;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random number.
    fn next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    /// The SIMD path of this CPU. The test machine must support a SIMD path so that the tests
    /// exercise it.
    fn simd() -> Simd {
        Simd::detect().expect("tests need this architecture's SIMD path (AVX2 and BMI2 on x86-64)")
    }

    #[test]
    fn select_in_word_matches_scalar() {
        let cpu = simd();
        let mut state = 0x0123_4567_89ab_cdefu64;
        let random = (0..2000).map(|_| next(&mut state));
        for word in [1, 1 << 63, u64::MAX].into_iter().chain(random) {
            for k in 0..word.count_ones() {
                let expected = Scalar.select_in_word(word, k);
                assert_eq!((word >> expected) & 1, 1, "word {word:#x} k {k}");
                let below = word & ((1u64 << expected) - 1);
                assert_eq!(below.count_ones(), k, "word {word:#x} k {k}");
                assert_eq!(
                    cpu.select_in_word(word, k),
                    expected,
                    "word {word:#x} k {k}"
                );
            }
        }
    }

    #[test]
    fn find_byte_matches_scalar_on_random_planes() {
        let cpu = simd();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        // 49 is the front bucket slot count. It is not a multiple of 16 or 32, so it exercises the
        // tail handling of the SIMD paths.
        for len in [1usize, 15, 16, 17, 31, 32, 33, 49, 64] {
            let mut plane = vec![0u8; len];
            for trial in 0..400 {
                for byte in plane.iter_mut() {
                    *byte = (next(&mut state) >> 56) as u8 & 0x0f;
                }
                let from = trial % len;
                let end = (from + trial % 40).min(len);
                let needle = (trial % 16) as u8;
                let expected = Scalar.find_byte(&plane, from, end, needle);
                assert_eq!(
                    cpu.find_byte(&plane, from, end, needle),
                    expected,
                    "{len} {trial}"
                );
            }
        }
    }

    #[test]
    fn prefetch_accepts_any_address() {
        let data = [0u8; 4];
        prefetch_read(data.as_ptr());
        prefetch_read(std::ptr::null());
        prefetch_read(usize::MAX as *const u8);
    }
}
