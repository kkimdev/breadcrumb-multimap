//! Exact multimap core (`RawMap`) with a BCF (breadcrumb filter) layout.
//!
//! This module is an implementation detail that is not part of the public API. Keys and values
//! are treated only as `u64` bits. The public type is `BreadcrumbMultimap<K, V>` in `map.rs`, which
//! wraps this core.
//!
//! A key is a `key_bits`-bit integer. From the low bits up it is `[remainder (R bits)][mini field
//! (6 bits)][front bucket index (f bits)]`. Here `R = key_bits - f - 6`, and any R of at least 1
//! bit is accepted. All three fields are stored, so two different keys always occupy different
//! slots. There is no approximation. `new` returns an error if `key_bits < f + 6 + 1`.
//!
//! The front bucket is the first tier. The back bucket is the second tier, which holds slots that
//! overflow when the front is full. If the configuration has a stash, entries of a group whose
//! front and both back buckets are full go to an RSQF (`Stash`) shared by the whole map.
//! So `Full` occurs only when the stash is full too, not when a single group fills up. The price is
//! that groups are no longer isolated from each other. If keys cluster in a few buckets or one key
//! has many values, they can use the whole stash alone, and `Full` occurs the moment any other
//! group overflows. The stash entries of such a group form a long RSQF run, so lookups with the
//! same quotient and promotions of that front bucket slow down in proportion to the run length.
//!
//! A value is a `value_bits`-bit integer, stored LSB (least significant bit) first in its record.
//!
//! The structure matches the BCF of the paper, except that there are 64 mini-buckets (groups of
//! slots with the same mini value). The 6-bit field must be fully usable as a mini for the map to
//! be exact.
//!
//! A bucket header (metadata + low remainder bits + tags (a 4-bit marker on every back slot)) is at
//! most 64 bytes. The header stores the low `min(R, 8)` bits of each slot's remainder as
//! concatenated fields. The slot count is whatever fits in the header, so when R is below 8 the
//! fields are narrower and there are more slots (the cap of 64 slots for R of 6 or less); for R of
//! 8 or more the slot count is a constant 49. The cap of 64 slots lets the metadata fit in one
//! `u128` (`MAX_SLOTS`). When R exceeds 8, the high bits above that (the suffix) go in front of the
//! slot record `[suffix | value]` in the value area. A lookup compares the header fields first and
//! checks the suffix and tag only for candidates whose field matches. With an 8-bit field the array
//! is a byte plane, so AVX2 (x86) or NEON (arm64) compares it; with a narrower field, a single
//! 64-bit word compares several fields at once with SWAR (a technique that processes several fields
//! at once with integer arithmetic). Without SIMD the same result comes from a scalar path (code
//! that handles one value at a time without vector instructions).
//!
//! The metadata is unary (write `0`s and end each group with a separator `1`). For mini `m`, write
//! one `0` per slot, then a separator `1`. Separator `m` is at position `(slot count up to mini m)
//! + m`, so knowing which separator it is gives the range directly. Inserting or removing a slot
//! does not unpack the metadata; it inserts or removes a single `0` bit before that mini's
//! separator. The metadata is `MINI + slot count` bits, and at most 113 bits when the remainder is
//! 8 bits or more. So each operation reads it as one `u128`, finds separators and shifts bits in a
//! register, and writes back the metadata bytes only if it changed (`Meta`).
//!
//! Each bucket's value area follows its header inside the bucket block.
//!
//! Values inserted under the same key come back as many times as inserted (duplicates are allowed).
//! Order is not guaranteed. Memory is allocated once in `new`, and no operation uses the heap
//! (dynamically allocated memory).

use crate::arch::{CACHE_LINE_BYTES, Cpu, prefetch_read};
use crate::full_risk::OverflowModel;
use crate::rsqf::{self, Rsqf, RsqfFull, RsqfSizing};
use crate::{read_bits, write_bits};

/// Maximum size of one bucket header in bytes. Equal to the cache-line size so that a lookup reads
/// the header as a single cache line. The slot count is derived from this size, so changing it
/// changes the bucket structure and memory use together.
const HEADER_BYTES: usize = CACHE_LINE_BYTES;
/// Number of mini-buckets. The 6-bit mini field of a key is the mini index as is.
const MINI_FIELD_BITS: usize = 6;
const MINI: usize = 1 << MINI_FIELD_BITS;
/// Lower bound on the remainder bits. Without a remainder, every slot in a mini range would be the
/// same key and lookup would need a separate path, so it is not accepted.
const MIN_REM_BITS: u32 = 1;
/// Upper bound on the slot count of one bucket. The metadata (`MINI + slot count` bits) must fit in
/// one `u128`.
const MAX_SLOTS: usize = u128::BITS as usize - MINI;
/// Number of tag bits on a back slot. It consists of 1 choice bit (first/second back bucket) and
/// the crumb (the front bucket index modulo `C`, `log2(C) = 3` bits).
const TAG_BITS: usize = 4;
/// `C` front buckets share one back group.
const C: usize = 8;
/// Maximum key width the map accepts. A key is a `u64`.
const MAX_KEY_BITS: u32 = 64;
/// Upper bound on the value width. A value is at most 64 bits.
const MAX_VALUE_BITS: u32 = 64;

/// Upper bound on the low remainder bits kept in the header. If the remainder is wider, the extra
/// bits go in front of the slot record.
const HEAD_MAX_BITS: usize = 8;

/// Error returned when a key exceeds the map's key width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("key does not fit in {key_bits} bits")]
pub struct KeyOutOfRange {
    /// The map's key width in bits.
    pub key_bits: u32,
}

/// Error returned when a value exceeds the map's value width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("value does not fit in {value_bits} bits")]
pub struct ValueOutOfRange {
    /// The map's value width in bits.
    pub value_bits: u32,
}

/// Error of `insert`.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum InsertError {
    /// The front bucket and both back buckets are full, and there is no stash or the stash is full
    /// too. The map is unchanged.
    #[error("the bucket group and the stash are full")]
    Full,
    /// The key exceeds the map's key width.
    #[error("{0}")]
    KeyOutOfRange(#[source] KeyOutOfRange),
    /// The value exceeds the map's value width.
    #[error("{0}")]
    ValueOutOfRange(#[source] ValueOutOfRange),
}

impl<C: Cpu> std::fmt::Debug for RawMap<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RawMap")
            .field("key_bits", &self.geom.key_bits())
            .field("value_bits", &self.geom.value_bits)
            .field("heap_bytes", &self.heap_bytes())
            .field("stash_len", &self.stash.as_ref().map(|s| s.rsqf.len()))
            .finish()
    }
}

/// Map configuration. (public)
///
/// Values are written by field name, so argument order cannot be mixed up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Number of front buckets. A value of 8 or more is accepted even if not a power of two (it is
    /// divided with fastrange, `Geometry::split`).
    pub fronts: usize,
    /// Key width in bits. It is `floor(log2 fronts) + 6 + R`.
    pub key_bits: u32,
    /// Value width in bits. At least 0.
    pub value_bits: u32,
    /// Stash that receives overflowed entries. If `None`, inserting a key whose front and both
    /// back buckets are full fails with `Full`.
    pub stash: Option<StashConfig>,
}

/// Configuration of the RSQF stash that receives entries of groups whose front and both back
/// buckets are full. (public)
///
/// If `mini_bits` is 0 or more, the RSQF quotient is the front bucket index followed by the top
/// `mini_bits` bits of the mini. So the number of quotients is `2^mini_bits` times the number of
/// front buckets, and the stash entries of one front bucket are gathered into `2^mini_bits`
/// consecutive quotients in mini order. The remaining key bits (low mini bits and remainder) are
/// stored as the RSQF remainder.
///
/// If `mini_bits` is negative `-k`, `2^k` front buckets share one quotient (the number of quotients
/// is `ceil(front count / 2^k)`). The quotient is the high bits of the front index, and the low `k`
/// bits of the front index go at the top of the remainder. This saves memory when the stash may be
/// smaller than one slot per front (overflow is rare).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StashConfig {
    /// Number of high mini bits appended to the quotient. From -3 to 6; if negative,
    /// `2^-mini_bits` front buckets share one quotient.
    pub mini_bits: i32,
    /// Upper bound on the entries the RSQF can hold. Expressed in permille of the number of
    /// quotients, from 1 to 1000.
    pub load_permille: u32,
}

impl StashConfig {
    /// The default. The quotient count is twice the front bucket count, so the RSQF is about 3.8%
    /// of the BCMM slots, and it is filled to 95% of that. Chosen as the balance point between the
    /// number of entries that fit before the first `Full` and the share of RSQF operations just
    /// before `Full`.
    pub const DEFAULT: StashConfig = StashConfig {
        mini_bits: 1,
        load_permille: 950,
    };
}

/// Size of one core configuration. Computed without allocating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawSizing {
    /// Buffer size in bytes. Equal to the size (`heap_bytes`) that `RawMap::new` allocates.
    pub bytes: usize,
    /// Upper bound on the entries that fit. The front and back slot count, plus the entries the
    /// stash can accept if there is one.
    pub slots: usize,
    /// Buffer size in bytes of a map with twice as many front buckets. It is computed regardless
    /// of the key width limit, so the size may not be constructible in practice. `None` if it
    /// cannot be represented as `usize`.
    pub doubled_bytes: Option<usize>,
    /// The structure (front count and slot counts, back and stash slot counts) used to compute the
    /// entries up to the first `Full`.
    pub(crate) model: OverflowModel,
}

/// Error in a map configuration.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// The front bucket count must be at least 8 (8 front buckets per back group).
    #[error("fronts {fronts} must be at least 8")]
    Fronts { fronts: usize },
    /// The key width cannot hold the front bucket index, the mini field, and the minimum 8
    /// remainder bits.
    #[error("key_bits {key_bits} must be at least {min_bits}")]
    KeyTooNarrow { key_bits: u32, min_bits: u32 },
    /// The key width exceeds 64 bits.
    #[error("key_bits {key_bits} exceeds 64")]
    KeyTooWide { key_bits: u32 },
    /// The value width exceeds 64 bits.
    #[error("value_bits {value_bits} exceeds 64")]
    ValueTooWide { value_bits: u32 },
    /// The map buffer exceeds `isize::MAX` bytes. Reduce the configuration.
    #[error("fronts {fronts} with value_bits {value_bits} needs more than isize::MAX bytes")]
    TooLarge { fronts: usize, value_bits: u32 },
    /// The stash configuration is out of range. `mini_bits` must be from -3 to 6 and
    /// `load_permille` from 1 to 1000.
    #[error("stash mini_bits {mini_bits} or load_permille {load_permille} is out of range")]
    Stash { mini_bits: i32, load_permille: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    Front,
    Back,
}

/// Checks that a value fits in `bits` bits. (internal)
fn check_value(value: u64, bits: usize) -> Result<(), ValueOutOfRange> {
    let value_bits = bits as u32;
    if value.unbounded_shr(value_bits) == 0 {
        Ok(())
    } else {
        Err(ValueOutOfRange { value_bits })
    }
}

/// Byte size of a bucket header. It holds the metadata, the low-remainder field array (`head_bits`
/// per slot), and the tags (back only), in that order. (internal)
fn header_bytes(tier: Tier, cap: usize, head_bits: usize) -> usize {
    let meta = (MINI + cap).div_ceil(8);
    let rems = (cap * head_bits).div_ceil(8);
    let tags = match tier {
        Tier::Front => 0,
        Tier::Back => (cap * TAG_BITS).div_ceil(8),
    };
    meta + rems + tags
}

/// Size information of one tier. It is computed once when the map is created, and lookups and
/// inserts only read it. (internal)
#[derive(Clone, Copy)]
struct TierGeom {
    cap: usize,
    // Metadata size in bytes.
    meta_bytes: usize,
    header_bits: usize,
    // Bits one bucket occupies (header + value, in whole bytes).
    block_bits: usize,
}

/// Placement rule for one part of a bucket (metadata, body, value). The start bit of bucket `b` is
/// `base + b * stride`. (internal)
#[derive(Clone, Copy)]
struct Part {
    base: usize,
    stride: usize,
}

impl Part {
    fn at(&self, bucket: usize) -> usize {
        self.base + bucket * self.stride
    }
}

/// Where the three parts of a bucket sit in one tier. (internal)
///
/// The three parts are the metadata, the body (remainder plane and the back tags), and the value
/// area.
#[derive(Clone, Copy)]
struct Placement {
    meta: Part,
    body: Part,
    value: Part,
}

impl Placement {
    fn new(meta: (usize, usize), body: (usize, usize), value: (usize, usize)) -> Self {
        let part = |(base, stride)| Part { base, stride };
        Placement {
            meta: part(meta),
            body: part(body),
            value: part(value),
        }
    }
}

/// Determines the `Placement` of both tiers and the total bit count. `None` if the size exceeds
/// `usize`.
///
/// Appends a `[meta body value]` block per bucket in each tier.
fn place_tiers(tiers: [(&TierGeom, usize); 2]) -> Option<([Placement; 2], usize)> {
    let mut cursor = 0usize;
    let mut places = [Placement::new((0, 0), (0, 0), (0, 0)); 2];
    for (i, (tg, buckets)) in tiers.into_iter().enumerate() {
        let meta_bits = tg.meta_bytes * 8;
        let region = |stride: usize| buckets.checked_mul(stride);
        let start = cursor;
        cursor = start.checked_add(region(tg.block_bits)?)?;
        places[i] = Placement::new(
            (start, tg.block_bits),
            (start + meta_bits, tg.block_bits),
            (start + tg.header_bits, tg.block_bits),
        );
    }
    Some((places, cursor))
}

/// Multiplicative inverse for dividing a 64-bit integer by a fixed number `d`. `join` and
/// `first_key_of` keep it to avoid a division instruction. (internal)
///
/// Granlund–Montgomery round-up method. If `d` is not a power of two and `2^(l-1) < d < 2^l`, let
/// `m = floor(2^64 * (2^l - d) / d) + 1` (fits in 64 bits) and `t = (m * n) >> 64`; then
/// `floor(n / d) = (t + ((n - t) >> 1)) >> (l - 1)` is exact for every 64-bit `n`. If `d` is a
/// power of two, it is a shift.
#[derive(Clone, Copy, Debug)]
struct Divisor {
    d: u64,
    magic: u64,
    shift: u32,
}

impl Divisor {
    fn new(d: u64) -> Self {
        assert!(d > 0);
        if d.is_power_of_two() {
            return Divisor {
                d,
                magic: 0,
                shift: d.ilog2(),
            };
        }
        let l = d.ilog2() + 1;
        let magic = ((((1u128 << l) - u128::from(d)) << 64) / u128::from(d) + 1) as u64;
        Divisor {
            d,
            magic,
            shift: l - 1,
        }
    }

    /// `ceil(n / d)`.
    #[inline]
    fn div_ceil(self, n: u64) -> u64 {
        let q = if self.magic == 0 {
            n >> self.shift
        } else {
            let t = ((u128::from(self.magic) * u128::from(n)) >> 64) as u64;
            (t + ((n - t) >> 1)) >> self.shift
        };
        q + u64::from(q.wrapping_mul(self.d) != n)
    }
}

/// Bit layout rules. One per map; all buckets use the same rules. (internal)
struct Geometry {
    front: TierGeom,
    back: TierGeom,
    // Positions of the bucket parts per tier, in `[front, back]` order.
    places: [Placement; 2],
    // Bit count of the whole buffer.
    total_bits: usize,
    key_bits: u32,
    // `floor(log2 front_buckets)`. The number of bits dropped from the low part of the fastrange
    // product when splitting a key.
    front_log: u32,
    // Remainder bits stored in a slot. `key_bits - front_log - 6`.
    // remainder = header field (low `head_bits`) | suffix (high `suffix_bits`) << `head_bits`.
    rem_bits: usize,
    // Low remainder bits kept in the header. `min(rem_bits, 8)`. If 8, the field array is a byte
    // plane.
    head_bits: usize,
    // Mask used for the header field comparison (`equal_fields`). `field_lows(head_bits)`.
    head_lows: u64,
    // Values `find_next` uses when the header is narrower than 8 bits: the number of fields read
    // at once, `57 / head_bits`, and the reciprocal `2^16 / head_bits + 1` that turns a bit
    // position into a field index. Precomputed so lookups do not divide.
    head_per_load: usize,
    head_recip: u32,
    // Number of high remainder bits placed in front of the slot record. `rem_bits - head_bits`.
    suffix_bits: usize,
    // Slot record size in bits. `suffix_bits + value_bits`.
    record_bits: usize,
    value_bits: usize,
    front_cap: usize,
    back_cap: usize,
    front_buckets: usize,
    back_buckets: usize,
    // Masks `split` uses on every key. Computed once when the map is created. `key_mask` is the
    // low `key_bits` bits and `rem_mask` is the low `rem_bits` bits.
    key_mask: u128,
    rem_mask: u64,
    // Threshold `9 * MINI * front_cap * front_buckets` for `speculates`. Precomputed so
    // lookups do not multiply.
    speculation_threshold: u64,
    // Multiplicative inverse for dividing by `front_buckets` (`join`, `RawMap::first_key_of`).
    front_div: Divisor,
}

impl Geometry {
    fn new(fronts: usize, key_bits: u32, value_bits: usize) -> Result<Self, ConfigError> {
        if fronts < C {
            return Err(ConfigError::Fronts { fronts });
        }
        let front_log = fronts.ilog2();
        if value_bits > MAX_VALUE_BITS as usize {
            return Err(ConfigError::ValueTooWide {
                value_bits: value_bits as u32,
            });
        }
        if key_bits > MAX_KEY_BITS {
            return Err(ConfigError::KeyTooWide { key_bits });
        }
        let structure_bits = front_log + MINI_FIELD_BITS as u32;
        let min_bits = structure_bits + MIN_REM_BITS;
        if key_bits < min_bits {
            return Err(ConfigError::KeyTooNarrow { key_bits, min_bits });
        }
        let rem_bits = (key_bits - structure_bits) as usize;
        // The header keeps only up to the low 8 bits. So even when the remainder exceeds 8 bits,
        // the slot count and load factor stay the same, and the extra bits are read from the record
        // only for candidates whose header field matches. Below 8 bits the fields are narrower, so
        // there are more slots.
        let head_bits = rem_bits.min(HEAD_MAX_BITS);
        let suffix_bits = rem_bits - head_bits;
        let record_bits = suffix_bits + value_bits;

        // Fit the slot count so the header does not exceed 64 bytes. Start from the initial value
        // derived from bits per slot and decrease one at a time.
        let fit = |tier: Tier, mut cap: usize| {
            while header_bytes(tier, cap, head_bits) > HEADER_BYTES {
                cap -= 1;
            }
            cap
        };
        // Keep the slot count at or below `MAX_SLOTS` so the metadata (`MINI + slot count` bits)
        // fits in one `u128`. This cap applies only when the header field is under 6 bits. More
        // slots would split metadata operations across several words, and the memory saved that way
        // is about 2% per entry for a 2-bit remainder and a 32-bit value.
        let front_cap = fit(
            Tier::Front,
            ((HEADER_BYTES * 8 - MINI) / (head_bits + 1)).min(MAX_SLOTS),
        );
        let back_cap = fit(
            Tier::Back,
            ((HEADER_BYTES * 8 - MINI) / (head_bits + TAG_BITS + 1)).min(MAX_SLOTS),
        );
        // `Meta` gets the metadata as one `u128` by reading the first `META_LOAD_BYTES` bytes of
        // the header. The metadata fits because the slot count is at most `MAX_SLOTS`, and the
        // header is at least 16 bytes when the remainder is at least 1 bit.
        for (tier, cap) in [(Tier::Front, front_cap), (Tier::Back, back_cap)] {
            assert!(MINI + cap <= u128::BITS as usize);
            assert!(header_bytes(tier, cap, head_bits) >= META_LOAD_BYTES);
        }

        let front_buckets = fronts;
        let back_buckets = back_buckets_for(front_buckets);

        // Size computations check for overflow, so an oversized configuration fails before any
        // memory is allocated.
        let too_large = || ConfigError::TooLarge {
            fronts,
            value_bits: value_bits as u32,
        };
        // Blocks are aligned to a byte, so a header may straddle two cache lines.
        let tier_geom = |cap: usize, tier: Tier| -> Result<TierGeom, ConfigError> {
            let meta_bytes = (MINI + cap).div_ceil(8);
            let header_bytes = header_bytes(tier, cap, head_bits);
            let header_bits = 8 * header_bytes;
            let value_region_bits = cap.checked_mul(record_bits).ok_or_else(too_large)?;
            let used_bits = header_bits
                .checked_add(value_region_bits)
                .ok_or_else(too_large)?;
            Ok(TierGeom {
                cap,
                meta_bytes,
                header_bits,
                block_bits: used_bits.div_ceil(8) * 8,
            })
        };
        let front = tier_geom(front_cap, Tier::Front)?;
        let back = tier_geom(back_cap, Tier::Back)?;
        let tiers = [(&front, front_buckets), (&back, back_buckets)];
        let placed = place_tiers(tiers);
        let (places, total_bits) = placed.ok_or_else(too_large)?;
        if total_bits.div_ceil(8) > isize::MAX as usize - CACHE_LINE_BYTES {
            return Err(too_large());
        }
        Ok(Self {
            front,
            back,
            places,
            total_bits,
            key_bits,
            front_log,
            rem_bits,
            head_bits,
            head_lows: field_lows(head_bits),
            head_per_load: 57 / head_bits,
            head_recip: (1 << 16) / head_bits as u32 + 1,
            suffix_bits,
            record_bits,
            value_bits,
            front_cap,
            back_cap,
            front_buckets,
            back_buckets,
            key_mask: low_bits(key_bits as usize),
            rem_mask: u64::MAX >> (64 - rem_bits),
            speculation_threshold: (9 * MINI as u64 * front_cap as u64)
                .saturating_mul(front_buckets as u64),
            front_div: Divisor::new(front_buckets as u64),
        })
    }

    fn key_bits(&self) -> u32 {
        self.key_bits
    }

    /// Splits a key into `(front bucket index, mini, remainder)`. The key must fit in `key_bits`
    /// bits.
    ///
    /// Splits with fastrange. With `P = key * F` (F = front bucket count, 128-bit product), the
    /// front is `P >> key_bits`, and the stored part `q` is the low `key_bits` bits of `P` with the
    /// bottom `front_log` bits dropped. `q` is split from the top into the 6-bit mini and the
    /// `rem_bits`-bit remainder.
    /// - Two keys in the same front differ in `P` by a multiple of `F`, and `2^front_log <= F`, so
    ///   their `q` differs too. That makes it exact. The key is recovered with `join`.
    /// - The low part of `q` is uniformly spread, so the mini and remainder are too. The waste is
    ///   `log2 F - front_log` (under 1) bits per key.
    /// - If `F` is a power of two, this is the same layout as top key bits = front, next 6 bits =
    ///   mini, rest = remainder.
    /// - Key order matches front order. As the key grows, the front index never decreases.
    fn split(&self, key: u64) -> (usize, usize, u64) {
        let p = key as u128 * self.front_buckets as u128;
        let front = (p >> self.key_bits) as usize;
        let q = ((p & self.key_mask) >> self.front_log) as u64;
        let rem = q & self.rem_mask;
        let mini = ((q >> self.rem_bits) & (MINI as u64 - 1)) as usize;
        (front, mini, rem)
    }

    /// Inverse of `split`. Recovers the key stored as `(front, mini, rem)`.
    ///
    /// `P = key * F` lies in a range of size `2^front_log` ending at or above `front * 2^key_bits +
    /// (q << front_log)`. That range is at most `F`, so it contains exactly one multiple of `F`,
    /// and that multiple divided by `F` (rounded up) is the key.
    fn join(&self, front: usize, mini: usize, rem: u64) -> u64 {
        let q = ((mini as u128) << self.rem_bits) | rem as u128;
        let p = ((front as u128) << self.key_bits) | (q << self.front_log);
        // A rebuild calls this function for every entry. If `P` fits in 64 bits (key width + front
        // bits at most 64), divide with the precomputed multiplicative inverse; use the 128-bit
        // division (a library call) only on overflow.
        match u64::try_from(p) {
            Ok(p) => self.front_div.div_ceil(p),
            Err(_) => p.div_ceil(self.front_buckets as u128) as u64,
        }
    }

    fn tg(&self, tier: Tier) -> &TierGeom {
        match tier {
            Tier::Front => &self.front,
            Tier::Back => &self.back,
        }
    }

    fn cap(&self, tier: Tier) -> usize {
        self.tg(tier).cap
    }

    fn place(&self, tier: Tier) -> &Placement {
        match tier {
            Tier::Front => &self.places[0],
            Tier::Back => &self.places[1],
        }
    }

    /// Bit position where a bucket's metadata starts. Always a multiple of 8.
    fn meta_offset(&self, tier: Tier, bucket: usize) -> usize {
        self.place(tier).meta.at(bucket)
    }

    /// Bit position where a bucket's body starts (the remainder plane, and for back the tag array
    /// after it). Always a multiple of 8.
    fn body_offset(&self, tier: Tier, bucket: usize) -> usize {
        self.place(tier).body.at(bucket)
    }

    /// Where the record (`[suffix | value]`) of slot `pos` starts. Slots are `record_bits` apart by
    /// slot index.
    fn record_offset(&self, tier: Tier, bucket: usize, pos: usize) -> usize {
        self.place(tier).value.at(bucket) + pos * self.record_bits
    }

    /// Where the value bits of slot `pos` start. They follow the suffix in the record.
    fn value_offset(&self, tier: Tier, bucket: usize, pos: usize) -> usize {
        self.record_offset(tier, bucket, pos) + self.suffix_bits
    }

    fn total_bits(&self) -> usize {
        self.total_bits
    }

    /// Size of a map with this geometry. Equal to the buffer size `RawMap::new` allocates.
    fn sizing(&self) -> RawSizing {
        RawSizing {
            bytes: self.total_bits().div_ceil(8) + CACHE_LINE_BYTES,
            slots: self.front_buckets * self.front_cap + self.back_buckets * self.back_cap,
            doubled_bytes: self.doubled_bytes(),
            model: OverflowModel {
                front_buckets: self.front_buckets as u64,
                front_cap: self.front_cap as u64,
                back_slots: (self.back_buckets * self.back_cap) as u64,
                stash_slots: 0,
            },
        }
    }

    /// Buffer size in bytes of a map with twice as many front buckets. The back bucket count
    /// follows the same rule as `Geometry::new`.
    fn doubled_bytes(&self) -> Option<usize> {
        let front_buckets = self.front_buckets.checked_mul(2)?;
        let back_buckets = back_buckets_for(front_buckets);
        let tiers = [(&self.front, front_buckets), (&self.back, back_buckets)];
        let placed = place_tiers(tiers);
        let (_, total_bits) = placed?;
        total_bits.div_ceil(8).checked_add(CACHE_LINE_BYTES)
    }

    /// Gets the two back buckets and the tag for front bucket `f`. The tag is `crumb << 1 |
    /// choice`.
    ///
    /// If `f = C * b0 + f0`, the first choice is `(b0, f0)`. The second choice moves `b0` by a
    /// shift (bucket displacement): `((b0 + shift(f0)) mod M, f0)`. Here `M` is the back bucket
    /// count and `shift(f0) = 1 + f0 mod (C - 1)` is in `1..C`. Within each choice, `(bucket,
    /// crumb)` determines `f`, so a slot whose tag matches points to exactly one front bucket.
    /// The two buckets are always different. Since `M >= C`, `shift` is nonzero modulo `M`.
    fn back_targets(&self, f: usize) -> [(usize, u32); 2] {
        let b0 = f / C;
        let f0 = f % C;
        // The back bucket count is at least `C` and the shift is at most `C - 1`, so the sum is
        // less than twice the back bucket count. Subtract once instead of taking a remainder, to
        // avoid dividing by the back bucket count (if the front count is not a power of two,
        // neither is the back bucket count).
        let b1 = wrap_below(b0 + back_shift(f0), self.back_buckets);
        [(b0, (f0 as u32) << 1), (b1, ((f0 as u32) << 1) | 1)]
    }

    /// Gets the front bucket that owns back slot `(bucket, tag)`. The inverse of `back_targets`.
    fn owner(&self, bucket: usize, tag: u32) -> usize {
        let f0 = (tag >> 1) as usize;
        let b0 = if tag & 1 == 0 {
            bucket
        } else {
            wrap_below(
                bucket + self.back_buckets - back_shift(f0),
                self.back_buckets,
            )
        };
        b0 * C + f0
    }
}

/// Number of back buckets that receive `fronts` front buckets.
///
/// `C` front buckets share one back bucket as their first choice, so `ceil(fronts / C)` are needed.
/// The last group may have fewer than `C` fronts. To give the second choice `C - 1` distinct
/// shifts, keep at least `C` buckets.
fn back_buckets_for(fronts: usize) -> usize {
    fronts.div_ceil(C).max(C)
}

/// Shift of the second back choice for crumb `f0`. It is in `1..C`, so it is never 0 for `M >= C`.
fn back_shift(f0: usize) -> usize {
    1 + f0 % (C - 1)
}

/// `x % n` for `x` less than `2 * n`. A single subtraction, no division.
#[inline]
fn wrap_below(x: usize, n: usize) -> usize {
    debug_assert!(x < 2 * n);
    if x >= n { x - n } else { x }
}

/// Lower bound of `StashConfig::mini_bits`. One quotient is shared by up to 8 front buckets. The
/// remainder is 3 front bits, 6 mini bits, and the key remainder (at most 55 bits), so it fits the
/// RSQF's 64-bit limit.
const MIN_STASH_MINI_BITS: i32 = -3;

/// Checks that the stash configuration is in range.
fn check_stash(cfg: StashConfig) -> Result<(), ConfigError> {
    if !(MIN_STASH_MINI_BITS..=MINI_FIELD_BITS as i32).contains(&cfg.mini_bits)
        || !(1..=1000).contains(&cfg.load_permille)
    {
        return Err(ConfigError::Stash {
            mini_bits: cfg.mini_bits,
            load_permille: cfg.load_permille,
        });
    }
    Ok(())
}

/// RSQF configuration `(quotient count, remainder bits, maximum load)` used by the stash of a map
/// with `front_buckets` front buckets.
fn stash_shape(
    geom: &Geometry,
    cfg: StashConfig,
    front_buckets: usize,
) -> Result<(usize, u32, f64), ConfigError> {
    check_stash(cfg)?;
    let too_large = || ConfigError::TooLarge {
        fronts: geom.front_buckets,
        value_bits: geom.value_bits as u32,
    };
    let (front_bits, quotient_mini_bits) = split_stash_bits(cfg.mini_bits);
    let quotients = (front_buckets.div_ceil(1 << front_bits))
        .checked_mul(1 << quotient_mini_bits)
        .ok_or_else(too_large)?;
    // The low bits of the shared front, the low mini bits, and the key remainder become the RSQF
    // remainder.
    let remainder_bits =
        front_bits + MINI_FIELD_BITS as u32 - quotient_mini_bits + geom.rem_bits as u32;
    Ok((
        quotients,
        remainder_bits,
        f64::from(cfg.load_permille) / 1000.0,
    ))
}

/// Splits `StashConfig::mini_bits` into `(front bits sharing a quotient, mini bits appended to the
/// quotient)`. At most one of the two can be nonzero.
fn split_stash_bits(mini_bits: i32) -> (u32, u32) {
    ((-mini_bits).max(0) as u32, mini_bits.max(0) as u32)
}

/// Stash size of a map with `front_buckets` front buckets. Does not allocate.
fn stash_sizing(
    geom: &Geometry,
    cfg: StashConfig,
    front_buckets: usize,
) -> Result<RsqfSizing, ConfigError> {
    let (quotients, remainder_bits, load) = stash_shape(geom, cfg, front_buckets)?;
    let too_large = || ConfigError::TooLarge {
        fronts: geom.front_buckets,
        value_bits: geom.value_bits as u32,
    };
    let sizing = rsqf::sizing(quotients, remainder_bits, geom.value_bits as u32, load)
        .map_err(|_| too_large())?;
    // The same limit as the BCMM buffer. Reject above it before allocating so `Vec` does not panic.
    if sizing.bytes > isize::MAX as usize - CACHE_LINE_BYTES {
        return Err(too_large());
    }
    Ok(sizing)
}

/// The RSQF that receives entries of groups whose front and both back buckets are full, and its key
/// transform. (internal)
///
/// Stash entries follow the same invariant as back entries: their front bucket is full and the mini
/// is at least the front's maximum mini. So a lookup consults the stash only when it looks at back,
/// and promotion lifts the entry with the smallest mini across back and stash. Whether front `f`
/// has stash entries is known directly from the RSQF occupied bit, so it is not marked separately.
struct Stash<C> {
    rsqf: Rsqf<C>,
    mini_bits: i32,
    // `split_stash_bits(mini_bits)`. The front bits that share a quotient and the mini bits
    // appended to the quotient.
    front_bits: u32,
    quotient_mini_bits: u32,
    rem_bits: usize,
    load_permille: u32,
}

impl<C: Cpu> Stash<C> {
    fn new(geom: &Geometry, cfg: StashConfig, cpu: C) -> Result<Self, ConfigError> {
        // Check the size limit before allocating.
        stash_sizing(geom, cfg, geom.front_buckets)?;
        let (quotients, remainder_bits, load) = stash_shape(geom, cfg, geom.front_buckets)?;
        let rsqf = Rsqf::new(quotients, remainder_bits, geom.value_bits as u32, load, cpu)
            .map_err(|_| ConfigError::TooLarge {
                fronts: geom.front_buckets,
                value_bits: geom.value_bits as u32,
            })?;
        let (front_bits, quotient_mini_bits) = split_stash_bits(cfg.mini_bits);
        Ok(Stash {
            rsqf,
            mini_bits: cfg.mini_bits,
            front_bits,
            quotient_mini_bits,
            rem_bits: geom.rem_bits,
            load_permille: cfg.load_permille,
        })
    }

    /// Number of low mini bits that go to the remainder rather than the quotient.
    fn mini_low_bits(&self) -> u32 {
        MINI_FIELD_BITS as u32 - self.quotient_mini_bits
    }

    /// RSQF `(quotient, remainder)` of key `(f, mini, rem)`. From the top, the remainder is the low
    /// front bits, the low mini bits, and the key remainder.
    fn key(&self, f: usize, mini: usize, rem: u64) -> (usize, u64) {
        let low = self.mini_low_bits();
        let q = ((f >> self.front_bits) << self.quotient_mini_bits) | (mini >> low);
        let front_low = (f & ((1 << self.front_bits) - 1)) as u64;
        let r = (((front_low << low) | (mini as u64 & ((1 << low) - 1))) << self.rem_bits) | rem;
        (q, r)
    }

    /// The mini of RSQF entry `(q, r)`.
    fn mini_of(&self, q: usize, r: u64) -> usize {
        let low = self.mini_low_bits();
        let top = q & ((1 << self.quotient_mini_bits) - 1);
        (top << low) | ((r >> self.rem_bits) & ((1 << low) - 1)) as usize
    }

    /// The front bucket index of RSQF entry `(q, r)`.
    fn front_of(&self, q: usize, r: u64) -> usize {
        let front_low = (r >> (self.rem_bits as u32 + self.mini_low_bits())) as usize;
        ((q >> self.quotient_mini_bits) << self.front_bits) | front_low
    }

    /// The key remainder from RSQF remainder `r`.
    fn rem_of(&self, r: u64) -> u64 {
        r & (u64::MAX >> (64 - self.rem_bits))
    }

    /// Range of quotients that hold the stash entries of front `f`. An earlier quotient means a
    /// smaller mini. If quotients are shared, entries of other fronts are also present, so filter
    /// with `front_of`.
    fn quotients_of(&self, f: usize) -> std::ops::Range<usize> {
        let first = (f >> self.front_bits) << self.quotient_mini_bits;
        first..first + (1 << self.quotient_mini_bits)
    }

    /// `(mini, quotient, slot)` of the entry with the smallest mini among the stash entries of
    /// front `f`. Quotients are in order of the high mini bits, so look only inside the run of the
    /// first quotient that has an entry of front `f`.
    fn smallest_of(&self, f: usize) -> Option<(usize, usize, usize)> {
        self.quotients_of(f)
            .filter(|&q| self.rsqf.is_occupied(q))
            .find_map(|q| {
                let (start, end) = self.rsqf.slots_of(q)?;
                (start..=end)
                    .map(|i| (q, i, self.rsqf.remainder_at(i)))
                    .filter(|&(q, _, r)| self.front_of(q, r) == f)
                    .map(|(q, i, r)| (self.mini_of(q, r), q, i))
                    .min_by_key(|&(mini, _, _)| mini)
            })
    }
}

/// Bit width of the piece used for reading and writing values. Even with the start bit position (0
/// to 7) added it stays within 64 bits, so `read_bits` and `write_bits` take their fast path.
const COPY_CHUNK: usize = 56;

/// Reads `width` bits (at most 128) from `start` as an LSB-first integer. Reads with at most two
/// `COPY_CHUNK`-bit pieces.
#[inline]
fn read_wide(data: &[u8], start: usize, width: usize) -> u128 {
    if width <= COPY_CHUNK {
        return read_bits(data, start, width as u32);
    }
    let low = read_bits(data, start, COPY_CHUNK as u32);
    low | read_wide(data, start + COPY_CHUNK, width - COPY_CHUNK) << COPY_CHUNK
}

/// Writes the low `width` bits (at most 128) of `value` LSB-first from `start`. The inverse of
/// `read_wide`.
#[inline]
fn write_wide(data: &mut [u8], start: usize, width: usize, value: u128) {
    if width <= COPY_CHUNK {
        write_bits(data, start, width as u32, value);
        return;
    }
    write_bits(data, start, COPY_CHUNK as u32, value);
    write_wide(
        data,
        start + COPY_CHUNK,
        width - COPY_CHUNK,
        value >> COPY_CHUNK,
    );
}

/// Moves `width` bits from bit position `from` of `data` to position `to`. The two ranges may
/// overlap. (internal)
///
/// If all three values are on byte boundaries, one memory move does it. Otherwise it splits the
/// destination into a head up to the first byte boundary, 64-bit words, and a tail under 64 bits,
/// and moves in place. If the destination is earlier, it goes forward from the head; if later,
/// backward from the tail. Then destination bits already written are always beyond the source bits
/// still to be read, so reading the source and then writing each piece is safe even when they
/// overlap.
fn copy_bits(data: &mut [u8], from: usize, to: usize, width: usize) {
    if from == to || width == 0 {
        return;
    }
    if from.is_multiple_of(8) && to.is_multiple_of(8) && width.is_multiple_of(8) {
        let n = width / 8;
        data.copy_within(from / 8..from / 8 + n, to / 8);
        return;
    }
    // From destination bit `to + head` on, it is a byte boundary, so a word uses all 8 bytes
    // without a mask.
    let head = ((8 - to % 8) % 8).min(width);
    let words = (width - head) / 64;
    let tail = width - head - 64 * words;
    let word_off = |j: usize| head + 64 * j;
    let load = |data: &[u8], off: usize| load_u64_at(data, from + off);
    let store_word = |data: &mut [u8], j: usize, word: u64| {
        let at = (to + word_off(j)) / 8;
        data[at..at + 8].copy_from_slice(&word.to_le_bytes());
    };
    // The head is inside the first destination byte. Rewrite only that byte.
    let write_head = |data: &mut [u8], bits: u64| {
        let shift = to % 8;
        let mask = (((1u16 << head) - 1) as u8) << shift;
        let byte = &mut data[to / 8];
        *byte = (*byte & !mask) | ((bits as u8) << shift & mask);
    };
    let write_tail = |data: &mut [u8], bits: u64| {
        write_bits(data, to + word_off(words), tail as u32, u128::from(bits));
    };
    if to < from {
        if head > 0 {
            write_head(data, load(data, 0));
        }
        for j in 0..words {
            store_word(data, j, load(data, word_off(j)));
        }
        if tail > 0 {
            write_tail(data, load(data, word_off(words)));
        }
        return;
    }
    // When moving backward, read the next (earlier) word before writing the current one. This is
    // because if the 9-byte source read overlaps the destination byte just written, store-to-load
    // forwarding fails and it stalls. The source bits that the earlier word reads and writes are
    // before the current destination, so moving the order earlier reads the same values. The head
    // and the first word are read first for the same reason.
    let head_bits = if head > 0 { load(data, 0) } else { 0 };
    let mut word = if words > 0 {
        load(data, word_off(words - 1))
    } else {
        0
    };
    if tail > 0 {
        write_tail(data, load(data, word_off(words)));
    }
    for j in (0..words).rev() {
        let next = if j > 0 {
            load(data, word_off(j - 1))
        } else {
            0
        };
        store_word(data, j, word);
        word = next;
    }
    if head > 0 {
        write_head(data, head_bits);
    }
}

/// Reads 64 bits LSB-first from bit position `at` of `data`. Bits beyond the end of the buffer are
/// 0. (internal)
#[inline]
fn load_u64_at(data: &[u8], at: usize) -> u64 {
    let (byte, shift) = (at / 8, (at % 8) as u32);
    if byte + 9 <= data.len() {
        let low = u64::from_le_bytes(data[byte..byte + 8].try_into().unwrap());
        return (low >> shift) | u64::from(data[byte + 8]).unbounded_shl(64 - shift);
    }
    let mut bytes = [0u8; 16];
    let rest = &data[byte..];
    bytes[..rest.len()].copy_from_slice(rest);
    (u128::from_le_bytes(bytes) >> shift) as u64
}

/// Number of bytes `View::meta` reads at once to get the metadata. Every header is longer than
/// this.
const META_LOAD_BYTES: usize = 16;

/// Mask with the low `n` bits set. `n` is from 0 to 128.
#[inline]
fn low_bits(n: usize) -> u128 {
    1u128.checked_shl(n as u32).map_or(u128::MAX, |bit| bit - 1)
}

/// Position of the `k`-th (counting from 0) 1 bit of `bits`. Such a bit must exist. (internal)
fn select128<C: Cpu>(cpu: C, bits: u128, k: usize) -> usize {
    let low = bits as u64;
    let low_ones = low.count_ones() as usize;
    if k < low_ones {
        cpu.select_in_word(low, k as u32) as usize
    } else {
        64 + cpu.select_in_word((bits >> 64) as u64, (k - low_ones) as u32) as usize
    }
}

/// The whole metadata of one bucket. Bit `i` of `bits` is the `i`-th bit of the metadata.
/// (internal)
///
/// The metadata is `len = MINI + slot count` bits, and bits of `bits` above it are always 0. There
/// are always `MINI` separators, so the highest 1 bit is the last separator, and the metadata bits
/// above it are empty slots, which are 0. `View::meta` reads and `View::set_meta` writes. The
/// remaining operations do not re-read the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Meta {
    bits: u128,
    len: usize,
}

impl Meta {
    /// Built from the low `len` bits of `raw`. Bits above that (the bytes after the metadata in the
    /// header) are dropped.
    fn new(raw: u128, len: usize) -> Self {
        Meta {
            bits: raw & low_bits(len),
            len,
        }
    }

    /// The form stored in the buffer. It is the metadata as is.
    fn stored(self) -> u128 {
        self.bits
    }

    /// The inverse of `stored`. Bits of `raw` above `len` (the following plane bytes) are dropped.
    ///
    /// The metadata always has `MINI` separators, so it can never be 0. So 0 is read as an empty
    /// bucket that has never been written. A zero-allocated buffer is directly an empty map, so
    /// creating a map does not have to write every header (that is, every page). It adds a single
    /// comparison, so lookup cost is unchanged.
    fn from_stored(raw: u128, len: usize) -> Self {
        let bits = raw & low_bits(len);
        Meta {
            bits: if bits == 0 { low_bits(MINI) } else { bits },
            len,
        }
    }

    /// Position of the separator of mini `m`.
    fn sep<C: Cpu>(self, cpu: C, m: usize) -> usize {
        select128(cpu, self.bits, m)
    }

    /// `(start, end)` slot positions of the range of mini `m`. The end is exclusive.
    ///
    /// The range is the 0 bits from just after separator `m - 1` to just before separator `m`. Only
    /// the earlier separator is found with select, and the next separator comes from the number of
    /// 0 bits after it (`trailing_zeros`). Subtracting `i` from the position of separator `i` gives
    /// the slot position.
    fn run<C: Cpu>(self, cpu: C, m: usize) -> (usize, usize) {
        let from = if m == 0 { 0 } else { self.sep(cpu, m - 1) + 1 };
        let sep = from + (self.bits >> from).trailing_zeros() as usize;
        (from - m, sep - m)
    }

    /// Passes every slot to `f(slot position, mini)` in position order. Scans the metadata from the
    /// front exactly once.
    ///
    /// The number of consecutive 0 bits before separator `m` is the slot count of mini `m`, so one
    /// `trailing_zeros` per separator gives the range.
    fn for_each_slot(self, mut f: impl FnMut(usize, usize)) {
        let mut rest = self.bits;
        let mut pos = 0;
        for mini in 0..MINI {
            let run = rest.trailing_zeros() as usize;
            for _ in 0..run {
                f(pos, mini);
                pos += 1;
            }
            rest = rest.checked_shr(run as u32 + 1).unwrap_or(0);
        }
    }

    /// Number of slots in the bucket. The position of the last separator `MINI - 1` is `slot count
    /// + MINI - 1`.
    fn used(self) -> usize {
        (u128::BITS - 1 - self.bits.leading_zeros()) as usize - (MINI - 1)
    }

    /// The mini that slot `pos` belongs to. `pos` must be an in-use slot.
    /// A slot is one 0 bit, so the number of separators before the position of the `pos`-th 0 bit
    /// (the position minus `pos`) is the mini.
    fn mini_of<C: Cpu>(self, cpu: C, pos: usize) -> usize {
        select128(cpu, !self.bits & low_bits(self.len), pos) - pos
    }

    /// True if the bucket is full and `mini` is at least the mini of the last slot. This is the
    /// condition under which a back slot of this mini may exist for a front bucket.
    ///
    /// Only a full bucket has a separator (1) as its last bit. After the last slot come separators
    /// from that slot's mini up to 63, so if `t` is the number of trailing 1s, the last slot's mini
    /// is `MINI - t`. It is computed with one shift and `leading_ones`, without select.
    fn backed_by_back(self, mini: usize) -> bool {
        if (self.bits >> (self.len - 1)) & 1 == 0 {
            return false;
        }
        let trailing_ones = (self.bits << (u128::BITS as usize - self.len)).leading_ones() as usize;
        mini >= MINI - trailing_ones
    }

    /// Metadata with a `0` bit inserted before separator `sep`. The slot count of that mini grows
    /// by one. The bucket must have a free slot.
    fn insert_zero(self, sep: usize) -> Self {
        debug_assert!(self.used() < self.len - MINI, "insert into a full bucket");
        let low = low_bits(sep);
        Meta {
            bits: (self.bits & low) | ((self.bits & !low) << 1),
            len: self.len,
        }
    }

    /// Metadata with the `0` bit just before separator `sep` removed. The slot count of that mini
    /// shrinks by one.
    fn remove_zero(self, sep: usize) -> Self {
        debug_assert!(
            sep > 0 && (self.bits >> (sep - 1)) & 1 == 0,
            "no entry before separator at {sep}"
        );
        let low = low_bits(sep - 1);
        Meta {
            bits: (self.bits & low) | ((self.bits >> 1) & !low),
            len: self.len,
        }
    }
}

/// Finds with SWAR the fields equal to `value` among `n` `width`-bit fields from the low end of
/// `word`. (internal)
///
/// For each equal field, returns a mask with that field's top bit set. `width` is 1 to 7, and `n *
/// width` is at most 57. `lows` is the mask with each field's lowest bit set (`field_lows(width)`),
/// and only its first `n` are used. Adding `2^(width-1) - 1` to the low `width - 1` bits of a field
/// carries into the top bit only if the low bits are nonzero, and does not overflow out of the
/// field. ORing in the original value makes the top bit "field is nonzero". An exact comparison
/// with no approximation.
fn equal_fields(word: u64, value: u64, width: usize, n: usize, lows: u64) -> u64 {
    let low = lows & ((1u64 << (n * width)) - 1);
    let high = low << (width - 1);
    let x = word ^ (value * low);
    let nonzero = ((x & !high).wrapping_add(high - low)) | x;
    !nonzero & high
}

/// Mask with each field's lowest bit set, for as many `width`-bit fields as fit in 64 bits.
/// Computed once when the map is created. (internal)
fn field_lows(width: usize) -> u64 {
    (0..64 / width.max(1)).fold(0, |low, i| low | 1 << (i * width))
}

/// Calls `f(slot position)` in position order for each of the first `used` slots whose tag is
/// `tag`. Compares 16 slots at a time like `first_tag_match`.
fn for_each_tag_match(bytes: &[u8], used: usize, tag: u32, mut f: impl FnMut(usize)) {
    const LOW_BITS: u64 = 0x1111_1111_1111_1111;
    let pattern = LOW_BITS * tag as u64;
    let mut first = 0;
    while first < used {
        let byte_at = first / 2;
        let mut buf = [0u8; 8];
        let avail = bytes.len().saturating_sub(byte_at).min(8);
        buf[..avail].copy_from_slice(&bytes[byte_at..byte_at + avail]);
        let diff = u64::from_le_bytes(buf) ^ pattern;
        let nonzero = (diff | (diff >> 1) | (diff >> 2) | (diff >> 3)) & LOW_BITS;
        let mut equal = !nonzero & LOW_BITS;
        while equal != 0 {
            let pos = first + (equal.trailing_zeros() / 4) as usize;
            if pos >= used {
                return;
            }
            f(pos);
            equal &= equal - 1;
        }
        first += 16;
    }
}

/// Finds the first slot equal to `tag` among the first `used` tags stored 4 bits each in `bytes`.
/// (internal)
///
/// Looks at 64 bits (16 slots) at a time. For each slot, finds the slots whose XOR (exclusive OR)
/// with `tag` is 0 using bit operations.
fn first_tag_match(bytes: &[u8], used: usize, tag: u32) -> Option<usize> {
    const LOW_BITS: u64 = 0x1111_1111_1111_1111;
    let pattern = LOW_BITS * tag as u64;
    let mut first = 0;
    while first < used {
        let byte_at = first / 2;
        let mut buf = [0u8; 8];
        let avail = bytes.len().saturating_sub(byte_at).min(8);
        buf[..avail].copy_from_slice(&bytes[byte_at..byte_at + avail]);
        let diff = u64::from_le_bytes(buf) ^ pattern;
        // Gather into bit 0 of each slot whether that slot is nonzero. A slot with value 0 has bit
        // 0 cleared.
        let nonzero = (diff | (diff >> 1) | (diff >> 2) | (diff >> 3)) & LOW_BITS;
        let equal = !nonzero & LOW_BITS;
        if equal != 0 {
            let pos = first + (equal.trailing_zeros() / 4) as usize;
            return (pos < used).then_some(pos);
        }
        first += 16;
    }
    None
}

/// How to read the map buffer. A read-only view uses `&[u8]`, and a write view uses `&mut [u8]`.
/// (internal)
trait Bytes {
    fn bytes(&self) -> &[u8];
}

impl Bytes for &[u8] {
    fn bytes(&self) -> &[u8] {
        self
    }
}

impl Bytes for &mut [u8] {
    fn bytes(&self) -> &[u8] {
        self
    }
}

/// A view bundling the map buffer and the bit layout. Reading slots and buckets is available on
/// every view, and writing only on `&mut [u8]` views. (internal) `cpu` is the CPU path used for bit
/// selection and byte search. It is fixed by the type, so CPU features are not checked on every
/// call.
struct View<'a, D, C> {
    data: D,
    geom: &'a Geometry,
    cpu: C,
}

impl<D: Bytes, C: Cpu> View<'_, D, C> {
    /// Reads the bucket metadata. Reads the metadata starting at a byte boundary with one
    /// `META_LOAD_BYTES`-byte read, and `Meta::from_stored` drops the following plane bytes. The
    /// header is longer than this, so it never reads outside the buffer.
    fn meta(&self, tier: Tier, bucket: usize) -> Meta {
        let base = self.geom.meta_offset(tier, bucket) / 8;
        let raw: [u8; META_LOAD_BYTES] = self.data.bytes()[base..base + META_LOAD_BYTES]
            .try_into()
            .expect("slice is META_LOAD_BYTES long");
        Meta::from_stored(u128::from_le_bytes(raw), MINI + self.geom.cap(tier))
    }

    /// `(start, end)` slot positions of the range of mini `m`. The end is exclusive.
    fn run(&self, tier: Tier, bucket: usize, m: usize) -> (usize, usize) {
        self.meta(tier, bucket).run(self.cpu, m)
    }

    /// Number of slots in the bucket.
    fn used(&self, tier: Tier, bucket: usize) -> usize {
        self.meta(tier, bucket).used()
    }

    /// The mini that slot `pos` belongs to. `pos` must be an in-use slot.
    fn mini_of(&self, tier: Tier, bucket: usize, pos: usize) -> usize {
        self.meta(tier, bucket).mini_of(self.cpu, pos)
    }

    /// Byte range occupied by the tag array of a back bucket.
    fn tag_bytes(&self, bucket: usize) -> &[u8] {
        let base = self.tag_array_offset(Tier::Back, bucket) / 8;
        let nbytes = (self.geom.back.cap * TAG_BITS).div_ceil(8);
        &self.data.bytes()[base..base + nbytes]
    }

    /// Bit position where the header field of slot `pos` (the low `head_bits` remainder bits)
    /// starts. The field array is at the very start of the header body.
    fn head_offset(&self, tier: Tier, bucket: usize, pos: usize) -> usize {
        self.geom.body_offset(tier, bucket) + pos * self.geom.head_bits
    }

    /// Start bit position of the tag array. Only back headers have it, and it starts at a byte
    /// boundary after the header field array.
    fn tag_array_offset(&self, tier: Tier, bucket: usize) -> usize {
        let head_bytes = (self.geom.tg(tier).cap * self.geom.head_bits).div_ceil(8);
        self.geom.body_offset(tier, bucket) + 8 * head_bytes
    }

    fn rem_at(&self, tier: Tier, bucket: usize, pos: usize) -> u64 {
        let (head, suffix) = (self.geom.head_bits, self.geom.suffix_bits);
        let at = self.head_offset(tier, bucket, pos);
        let mut rem = read_bits(self.data.bytes(), at, head as u32) as u64;
        if suffix > 0 {
            let at = self.geom.record_offset(tier, bucket, pos);
            let high = read_bits(self.data.bytes(), at, suffix as u32) as u64;
            rem |= high << head;
        }
        rem
    }

    /// `(remainder, value)` of slot `pos`. The record (suffix and value) is read at once. The value
    /// is an LSB-first integer.
    fn entry_at(&self, tier: Tier, bucket: usize, pos: usize) -> (u64, u64) {
        let geom = self.geom;
        let data = self.data.bytes();
        let head = read_bits(
            data,
            self.head_offset(tier, bucket, pos),
            geom.head_bits as u32,
        ) as u64;
        let record = read_wide(
            data,
            geom.record_offset(tier, bucket, pos),
            geom.record_bits,
        );
        let suffix = (record & low_bits(geom.suffix_bits)) as u64;
        let value = (record >> geom.suffix_bits) as u64;
        (head | suffix.unbounded_shl(geom.head_bits as u32), value)
    }

    fn tag_at(&self, tier: Tier, bucket: usize, pos: usize) -> u32 {
        match tier {
            Tier::Front => 0,
            Tier::Back => {
                let at = self.tag_array_offset(tier, bucket) + pos * TAG_BITS;
                read_bits(self.data.bytes(), at, TAG_BITS as u32) as u32
            }
        }
    }

    /// Finds the first slot in `[from, end)` whose remainder is `rem` (and, for back, whose tag is
    /// also `tag`).
    ///
    /// If the header field is 8 bits, it is a byte plane, so scan with `Cpu::find_byte` and check
    /// the record's suffix and the tag only for candidates. If narrower than 8 bits, the whole
    /// remainder is in the header, so compare several fields in one 64-bit read with SWAR and check
    /// only the tag. A mini range averages 1 to 3 slots, so a single read usually suffices.
    fn find_next(
        &self,
        tier: Tier,
        bucket: usize,
        from: usize,
        end: usize,
        rem: u64,
        tag: Option<u32>,
    ) -> Option<usize> {
        let matches_tag = |pos: usize| tag.is_none_or(|t| self.tag_at(tier, bucket, pos) == t);
        if from >= end {
            return None;
        }
        let head = self.geom.head_bits;
        if head < HEAD_MAX_BITS {
            // Read `57 / head` fields at a time so the result stays within 64 bits even with the
            // start bit position (0 to 7) added.
            debug_assert_eq!(self.geom.suffix_bits, 0);
            let per_load = self.geom.head_per_load;
            let mut pos = from;
            while pos < end {
                let n = (end - pos).min(per_load);
                let at = self.head_offset(tier, bucket, pos);
                let word = read_bits(self.data.bytes(), at, (n * head) as u32) as u64;
                let mut equal = equal_fields(word, rem, head, n, self.geom.head_lows);
                while equal != 0 {
                    // The bit position is below 64 and `head` is at most 7, so multiplying by the
                    // round-up reciprocal and shifting down 16 bits equals `/ head`.
                    let field = (equal.trailing_zeros() * self.geom.head_recip) >> 16;
                    debug_assert_eq!(field, equal.trailing_zeros() / head as u32);
                    let found = pos + field as usize;
                    if matches_tag(found) {
                        return Some(found);
                    }
                    equal &= equal - 1;
                }
                pos += n;
            }
            return None;
        }
        let cap = self.geom.cap(tier);
        let plane0_start = self.head_offset(tier, bucket, 0) / 8;
        let plane0 = &self.data.bytes()[plane0_start..plane0_start + cap];
        let needle = (rem & 0xff) as u8;
        // `find_byte` has already matched the header byte, so for a candidate compare only the
        // record's suffix.
        let suffix = self.geom.suffix_bits;
        let suffix_matches = |pos: usize| {
            suffix == 0
                || read_bits(
                    self.data.bytes(),
                    self.geom.record_offset(tier, bucket, pos),
                    suffix as u32,
                ) as u64
                    == rem >> HEAD_MAX_BITS
        };
        let mut pos = from;
        while let Some(found) = self.cpu.find_byte(plane0, pos, end, needle) {
            if suffix_matches(found) && matches_tag(found) {
                return Some(found);
            }
            pos = found + 1;
        }
        None
    }

    fn get_value(&self, tier: Tier, bucket: usize, pos: usize) -> u64 {
        let at = self.geom.value_offset(tier, bucket, pos);
        read_wide(self.data.bytes(), at, self.geom.value_bits) as u64
    }

    /// Chooses, among the two back buckets of `f`, the one that has room and is emptier. `None` if
    /// both are full.
    fn back_room(&self, f: usize) -> Option<(usize, u32)> {
        let mut best: Option<(usize, u32, usize)> = None;
        for (bucket, tag) in self.geom.back_targets(f) {
            let used = self.used(Tier::Back, bucket);
            if used < self.geom.back_cap && best.is_none_or(|(_, _, best_used)| used < best_used) {
                best = Some((bucket, tag, used));
            }
        }
        best.map(|(bucket, tag, _)| (bucket, tag))
    }

    /// Checks the invariant of promotion (lifting a back slot into the front), a condition that
    /// must always hold. (Active only in debug builds, that is, builds with checking code enabled.)
    ///
    /// If front `f` has back slots, the front must be full, and the mini of those slots must be at
    /// least the maximum mini in the front. If violated, a cursor can miss values, so panic
    /// immediately.
    #[cfg(debug_assertions)]
    fn check_invariant(&self, f: usize) {
        let front_used = self.used(Tier::Front, f);
        let front_max = if front_used == 0 {
            0
        } else {
            self.mini_of(Tier::Front, f, front_used - 1)
        };
        for (bucket, tag) in self.geom.back_targets(f) {
            let back_used = self.used(Tier::Back, bucket);
            for pos in 0..back_used {
                if self.tag_at(Tier::Back, bucket, pos) != tag {
                    continue;
                }
                assert_eq!(
                    front_used, self.geom.front_cap,
                    "back entry of front {f} while its front bucket is not full"
                );
                let mini = self.mini_of(Tier::Back, bucket, pos);
                assert!(
                    mini >= front_max,
                    "back entry of front {f} has mini {mini} below front max {front_max}"
                );
            }
        }
    }

    #[cfg(not(debug_assertions))]
    fn check_invariant(&self, _f: usize) {}
}

impl<C: Cpu> View<'_, &mut [u8], C> {
    /// When both back buckets of `f` are full, makes room by moving one entry in them to that
    /// entry's other back candidate.
    ///
    /// A back entry knows its original front bucket from its tag, and that front bucket has two
    /// back candidates. If it finds an entry whose other candidate has a free slot, it moves it and
    /// returns the back bucket of `f` that gained room and the tag. If none is found, it changes
    /// nothing and returns `None`. An entry moves only between the two candidates of its own front
    /// bucket and its mini stays the same, so the lookup (which sees both candidates) and promotion
    /// rules still hold. It runs only when `Full` would occur, so the normal insert cost does not
    /// increase.
    fn make_back_room(&mut self, f: usize) -> Option<(usize, u32)> {
        for (bucket, tag) in self.geom.back_targets(f) {
            for pos in 0..self.used(Tier::Back, bucket) {
                let entry_tag = self.tag_at(Tier::Back, bucket, pos);
                let owner = self.geom.owner(bucket, entry_tag);
                // The lowest bit of the tag is the first (0) / second (1) choice, so the opposite
                // choice is the entry's other candidate.
                let (other, other_tag) =
                    self.geom.back_targets(owner)[(entry_tag & 1 ^ 1) as usize];
                if self.used(Tier::Back, other) >= self.geom.back_cap {
                    continue;
                }
                let mini = self.mini_of(Tier::Back, bucket, pos);
                let rem = self.rem_at(Tier::Back, bucket, pos);
                // Insert into the other bucket first, copy the value, then erase the original slot.
                // The two buckets are always different.
                let new_pos = self.insert_slot(Tier::Back, other, mini, rem, other_tag);
                self.copy_value((Tier::Back, bucket, pos), (Tier::Back, other, new_pos));
                self.remove_slot(Tier::Back, bucket, pos);
                self.check_invariant(owner);
                return Some((bucket, tag));
            }
        }
        None
    }

    fn insert_unchecked(
        &mut self,
        f: usize,
        mini: usize,
        rem: u64,
        value: u64,
    ) -> Result<(Tier, usize, usize), NoBackRoom> {
        if self.used(Tier::Front, f) < self.geom.front_cap {
            let pos = self.insert_slot(Tier::Front, f, mini, rem, 0);
            self.set_value(Tier::Front, f, pos, value);
            return Ok((Tier::Front, f, pos));
        }

        let last = self.geom.front_cap - 1;
        let last_mini = self.mini_of(Tier::Front, f, last);
        let (bucket, tag) = match self.back_room(f) {
            Some(room) => room,
            None => self.make_back_room(f).ok_or(NoBackRoom { last_mini })?,
        };
        if mini >= last_mini {
            let pos = self.insert_slot(Tier::Back, bucket, mini, rem, tag);
            self.set_value(Tier::Back, bucket, pos, value);
            return Ok((Tier::Back, bucket, pos));
        }

        // Move the last slot to back. Erasing the last slot does not shift other slots, and the
        // value is copied before erasing.
        let evicted_rem = self.rem_at(Tier::Front, f, last);
        let back_pos = self.insert_slot(Tier::Back, bucket, last_mini, evicted_rem, tag);
        self.copy_value((Tier::Front, f, last), (Tier::Back, bucket, back_pos));

        self.remove_slot(Tier::Front, f, last);
        let pos = self.insert_slot(Tier::Front, f, mini, rem, 0);
        self.set_value(Tier::Front, f, pos, value);
        Ok((Tier::Front, f, pos))
    }

    /// Writes the bucket metadata. Writes only the metadata bytes, so the following plane bytes are
    /// unchanged. The stored form (`Meta::stored`) has 0 bits above `len`, so the spare bits of the
    /// last byte also stay 0.
    fn set_meta(&mut self, tier: Tier, bucket: usize, meta: Meta) {
        let base = self.geom.meta_offset(tier, bucket) / 8;
        let n = self.geom.tg(tier).meta_bytes;
        self.data[base..base + n].copy_from_slice(&meta.stored().to_le_bytes()[..n]);
    }

    /// Writes the fingerprint of a slot (remainder, and for back the tag). Does not touch the
    /// value.
    fn set_entry(&mut self, tier: Tier, bucket: usize, pos: usize, rem: u64, tag: u32) {
        let (head, suffix) = (self.geom.head_bits, self.geom.suffix_bits);
        let at = self.head_offset(tier, bucket, pos);
        write_bits(&mut *self.data, at, head as u32, rem as u128);
        if suffix > 0 {
            let at = self.geom.record_offset(tier, bucket, pos);
            write_bits(&mut *self.data, at, suffix as u32, (rem >> head) as u128);
        }
        if tier == Tier::Back {
            let at = self.tag_array_offset(tier, bucket) + pos * TAG_BITS;
            write_bits(&mut *self.data, at, TAG_BITS as u32, tag as u128);
        }
    }

    /// Writes `(remainder, value)` to front slot `pos`. The record (suffix and value) is written at
    /// once. The inverse of `entry_at`.
    fn set_front_slot(&mut self, f: usize, pos: usize, rem: u64, value: u64) {
        let geom = self.geom;
        let at = self.head_offset(Tier::Front, f, pos);
        write_bits(&mut *self.data, at, geom.head_bits as u32, u128::from(rem));
        let suffix = u128::from(rem.unbounded_shr(geom.head_bits as u32));
        let record = suffix | u128::from(value) << geom.suffix_bits;
        let at = geom.record_offset(Tier::Front, f, pos);
        write_wide(&mut *self.data, at, geom.record_bits, record);
    }

    fn set_value(&mut self, tier: Tier, bucket: usize, pos: usize, value: u64) {
        let at = self.geom.value_offset(tier, bucket, pos);
        write_wide(&mut *self.data, at, self.geom.value_bits, value.into());
    }

    /// Copies a slot record (suffix and value) to another slot's record. The ranges may overlap
    /// within the same bucket.
    fn copy_value(&mut self, from: (Tier, usize, usize), to: (Tier, usize, usize)) {
        let src = self.geom.record_offset(from.0, from.1, from.2);
        let dst = self.geom.record_offset(to.0, to.1, to.2);
        copy_bits(&mut *self.data, src, dst, self.geom.record_bits);
    }

    /// Moves `count` slots from slot `from` to `to`. Moves the fingerprint plane, the tags, and the
    /// value area range by range. The ranges may overlap within the same bucket.
    fn move_entries(&mut self, tier: Tier, bucket: usize, from: usize, to: usize, count: usize) {
        if count == 0 || from == to {
            return;
        }
        // If the header field is 8 bits, all three positions are on byte boundaries, so `copy_bits`
        // does it with one memory move.
        let src = self.head_offset(tier, bucket, from);
        let dst = self.head_offset(tier, bucket, to);
        copy_bits(&mut *self.data, src, dst, self.geom.head_bits * count);
        if tier == Tier::Back {
            let base = self.tag_array_offset(tier, bucket);
            copy_bits(
                &mut *self.data,
                base + TAG_BITS * from,
                base + TAG_BITS * to,
                TAG_BITS * count,
            );
        }
        let unit = self.geom.record_bits;
        let src = self.geom.record_offset(tier, bucket, from);
        let dst = self.geom.record_offset(tier, bucket, to);
        copy_bits(&mut *self.data, src, dst, unit * count);
    }

    /// Inserts a fingerprint after the slots of `mini` and returns its position. The caller writes
    /// the value right away. The caller must check that a slot is free before calling.
    fn insert_slot(&mut self, tier: Tier, bucket: usize, mini: usize, rem: u64, tag: u32) -> usize {
        let meta = self.meta(tier, bucket);
        let sep = meta.sep(self.cpu, mini);
        let pos = sep - mini;
        self.move_entries(tier, bucket, pos, pos + 1, meta.used() - pos);
        self.set_meta(tier, bucket, meta.insert_zero(sep));
        self.set_entry(tier, bucket, pos, rem, tag);
        pos
    }

    /// Erases slot `pos` and returns the mini of that slot. The following slots shift forward by
    /// one. The value being erased must be copied before calling.
    fn remove_slot(&mut self, tier: Tier, bucket: usize, pos: usize) -> usize {
        let meta = self.meta(tier, bucket);
        let mini = meta.mini_of(self.cpu, pos);
        let sep = meta.sep(self.cpu, mini);
        self.move_entries(tier, bucket, pos + 1, pos, meta.used() - pos - 1);
        self.set_meta(tier, bucket, meta.remove_zero(sep));
        mini
    }

    /// Inserts value `value` for fingerprint `(f, mini, rem)` and returns the position of the
    /// stored slot.
    ///
    /// If the front is full, the slot with the largest mini is pushed to back. If the new entry's
    /// mini is greater than or equal to that slot's mini, the new entry goes directly to back. Back
    /// room is checked before pushing, so the map is unchanged on failure.
    fn insert(
        &mut self,
        f: usize,
        mini: usize,
        rem: u64,
        value: u64,
    ) -> Result<(Tier, usize, usize), NoBackRoom> {
        let placed = self.insert_unchecked(f, mini, rem, value)?;
        self.check_invariant(f);
        Ok(placed)
    }

    /// `(mini, back bucket, slot)` of the back entry of front `f` with the smallest mini.
    /// Slots in a back bucket are sorted by mini, so the first slot whose tag matches has the
    /// smallest mini in that bucket.
    fn smallest_back(&self, f: usize) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (bucket, tag) in self.geom.back_targets(f) {
            let used = self.used(Tier::Back, bucket);
            let tags = self.tag_bytes(bucket);
            if let Some(pos) = first_tag_match(tags, used, tag) {
                let mini = self.mini_of(Tier::Back, bucket, pos);
                if best.is_none_or(|(best_mini, _, _)| mini < best_mini) {
                    best = Some((mini, bucket, pos));
                }
            }
        }
        best
    }

    /// Applies to the front an entry that overflowed into the stash. Inserts new entry `(mini, rem,
    /// value)` into front `f`, which had no room in back.
    ///
    /// If the new entry's mini is at least the mini of the front's last slot (`last_mini`), the new
    /// entry goes to the stash. Otherwise the last slot is sent to the stash and the new entry goes
    /// to the front. It inserts into the stash first and changes the front only after success, so
    /// on `RsqfFull` the map is unchanged. Returns the position of the new entry.
    fn insert_overflow(
        &mut self,
        stash: &mut Stash<C>,
        (f, mini, rem): (usize, usize, u64),
        value: u64,
        last_mini: usize,
    ) -> Result<Loc, RsqfFull> {
        if mini >= last_mini {
            let (q, r) = stash.key(f, mini, rem);
            return stash.rsqf.insert(q, r, value).map(Loc::Stash);
        }
        let last = self.geom.front_cap - 1;
        let evicted = self.get_value(Tier::Front, f, last);
        let (q, r) = stash.key(f, last_mini, self.rem_at(Tier::Front, f, last));
        stash.rsqf.insert(q, r, evicted)?;
        self.remove_slot(Tier::Front, f, last);
        let pos = self.insert_slot(Tier::Front, f, mini, rem, 0);
        self.set_value(Tier::Front, f, pos, value);
        Ok(Loc::Bcmm(Tier::Front, f, pos))
    }
}

/// The front and both back buckets are full, so no room could be made in the BCMM. The map is
/// unchanged. (internal)
///
/// `last_mini` is the mini of the front's last slot. If there is a stash, this value picks the
/// entry to send to the stash.
struct NoBackRoom {
    last_mini: usize,
}

/// When front `f` gains a free slot, lifts the entry with the smallest mini among the back and
/// stash entries of `f` into the front. (internal)
///
/// This keeps the invariant that the minis of overflowed entries (back and stash) are at least the
/// front's maximum mini. Insert into the front first, copy the value, then erase the original slot.
fn promote<C: Cpu>(view: &mut View<'_, &mut [u8], C>, stash: Option<&mut Stash<C>>, f: usize) {
    let back = view.smallest_back(f);
    let stashed = stash
        .as_deref()
        .and_then(|s| s.smallest_of(f))
        .filter(|&(mini, _, _)| back.is_none_or(|(back_mini, _, _)| mini < back_mini));
    match (stashed, stash) {
        (Some((mini, q, slot)), Some(stash)) => {
            let rem = stash.rem_of(stash.rsqf.remainder_at(slot));
            let pos = view.insert_slot(Tier::Front, f, mini, rem, 0);
            view.set_value(Tier::Front, f, pos, stash.rsqf.value_at(slot));
            stash.rsqf.remove_slot(q, slot);
        }
        _ => {
            if let Some((mini, bucket, pos)) = back {
                let rem = view.rem_at(Tier::Back, bucket, pos);
                let front_pos = view.insert_slot(Tier::Front, f, mini, rem, 0);
                view.copy_value((Tier::Back, bucket, pos), (Tier::Front, f, front_pos));
                view.remove_slot(Tier::Back, bucket, pos);
            }
        }
    }
}

/// Erases the entry at `loc`, which holds one value of the split key `(front, mini, rem)`.
/// (internal)
///
/// Erasing a slot of a full front lifts the overflowed entry with the smallest mini into the front
/// (`promote`), so the invariant holds again. Shared by `Cursor::remove_current` and the rollback of
/// `Reserved`. The caller updates the entry count.
fn remove_loc<C: Cpu>(
    view: &mut View<'_, &mut [u8], C>,
    mut stash: Option<&mut Stash<C>>,
    (front, mini, rem): (usize, usize, u64),
    loc: Loc,
) {
    match loc {
        Loc::Bcmm(Tier::Front, bucket, pos) => {
            let was_full = view.used(Tier::Front, bucket) == view.geom.front_cap;
            view.remove_slot(Tier::Front, bucket, pos);
            if was_full {
                promote(view, stash.as_deref_mut(), bucket);
            }
            check_stash_invariant(view, stash.as_deref(), bucket);
        }
        Loc::Bcmm(Tier::Back, bucket, pos) => {
            view.remove_slot(Tier::Back, bucket, pos);
        }
        Loc::Stash(slot) => {
            let stash = stash.expect("a stash location has a stash");
            let (q, _) = stash.key(front, mini, rem);
            stash.rsqf.remove_slot(q, slot);
        }
    }
}

/// Checks that the stash entries of front `f` obey the invariant. The back side is checked by
/// `View::check_invariant`. (Active only in debug builds.)
#[cfg(debug_assertions)]
fn check_stash_invariant<D: Bytes, C: Cpu>(
    view: &View<'_, D, C>,
    stash: Option<&Stash<C>>,
    f: usize,
) {
    view.check_invariant(f);
    let Some(stash) = stash else {
        return;
    };
    let front_used = view.used(Tier::Front, f);
    // Maximum mini when the front is full. Computed only once, on first meeting a stash entry of
    // this front.
    let mut front_max = None;
    for q in stash.quotients_of(f) {
        let Some((start, end)) = stash.rsqf.slots_of(q) else {
            continue;
        };
        for i in start..=end {
            let r = stash.rsqf.remainder_at(i);
            if stash.front_of(q, r) != f {
                continue;
            }
            let front_max = *front_max.get_or_insert_with(|| {
                assert_eq!(
                    front_used, view.geom.front_cap,
                    "stash entry of front {f} while its front bucket is not full"
                );
                view.mini_of(Tier::Front, f, front_used - 1)
            });
            let mini = stash.mini_of(q, r);
            assert!(
                mini >= front_max,
                "stash entry of front {f} has mini {mini} below front max {front_max}"
            );
        }
    }
}

#[cfg(not(debug_assertions))]
fn check_stash_invariant<D: Bytes, C: Cpu>(
    _view: &View<'_, D, C>,
    _stash: Option<&Stash<C>>,
    _f: usize,
) {
}

/// Position of one slot. Either `(tier, bucket, slot)` of the BCMM buffer or a slot of the stash
/// RSQF. (internal)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Loc {
    Bcmm(Tier, usize, usize),
    Stash(usize),
}

/// An entry that points to a writable slot. (public)
///
/// Returned by `Cursor::next`. Change the value with `set()`.
pub struct Entry<'a, C> {
    view: View<'a, &'a mut [u8], C>,
    stash: Option<&'a mut Rsqf<C>>,
    loc: Loc,
}

impl<C: Cpu> Entry<'_, C> {
    /// The value.
    pub fn get(&self) -> u64 {
        read_loc(&self.view, self.stash.as_deref(), self.loc)
    }

    /// Replaces this slot's value with `value`. An error leaves the slot unchanged.
    pub fn set(&mut self, value: u64) -> Result<(), ValueOutOfRange> {
        check_value(value, self.view.geom.value_bits)?;
        write_loc(&mut self.view, self.stash.as_deref_mut(), self.loc, value);
        Ok(())
    }
}

/// The value at position `loc`.
fn read_loc<D: Bytes, C: Cpu>(view: &View<'_, D, C>, stash: Option<&Rsqf<C>>, loc: Loc) -> u64 {
    match loc {
        Loc::Bcmm(tier, bucket, pos) => view.get_value(tier, bucket, pos),
        Loc::Stash(slot) => stash.expect("a stash location has a stash").value_at(slot),
    }
}

/// Writes `value` to the slot at position `loc`. The value has already been checked.
fn write_loc<C: Cpu>(
    view: &mut View<'_, &mut [u8], C>,
    stash: Option<&mut Rsqf<C>>,
    loc: Loc,
    value: u64,
) {
    match loc {
        Loc::Bcmm(tier, bucket, pos) => view.set_value(tier, bucket, pos, value),
        Loc::Stash(slot) => stash
            .expect("a stash location has a stash")
            .set_value(slot, value),
    }
}

// Debug output shows only the slot position and not the value.
impl<C> std::fmt::Debug for Entry<'_, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry").field("loc", &self.loc).finish()
    }
}

impl<C> std::fmt::Debug for Values<'_, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Values").finish_non_exhaustive()
    }
}

impl<C> std::fmt::Debug for Cursor<'_, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cursor").finish_non_exhaustive()
    }
}

/// Indicates which range a cursor is looking at. (internal)
#[derive(Clone, Copy)]
enum Stage {
    /// Looks at slots of the same mini in the front bucket.
    Front,
    /// Looks at the `i`-th back candidate of the front (`Geometry::back_targets`).
    Back(u8),
    /// Looks at the run of this key in the stash RSQF.
    Stash,
    Done,
}

/// Indicates that `Scan::front_run` has not been computed yet. Slot positions are at most
/// `MAX_SLOTS` (64), so they never collide.
const RUN_UNKNOWN: (u8, u8) = (u8::MAX, u8::MAX);

/// State that scans a key's slots in the order front -> first back -> second back -> stash.
/// (internal)
///
/// Kept here so the read-only `Values` and the writable `Cursor` use the same order.
///
/// It is created per lookup and passed by value, so it stays small (32 bytes). The back candidates
/// and the stash key are recomputed from the front index when needed, and the slot just returned is
/// known from the stage and `next`, so it is not stored.
struct Scan {
    front: usize,
    rem: u64,
    // Position of the next slot to look at. In the BCMM stage it is a slot within the bucket, in
    // the stash stage an RSQF slot. After returning a slot it is that slot + 1.
    next: usize,
    mini: u8,
    stage: Stage,
    // `(start, end)` of this mini's range in the front bucket. Computed only once at first
    // (`RUN_UNKNOWN` means not yet). `remove_current`, which changes the bucket, clears it.
    front_run: (u8, u8),
    // True if a slot was just returned. That slot is `next - 1` in the current stage.
    has_last: bool,
}

impl Scan {
    /// State that scans from the beginning the `(front, mini, rem)` determined by the key bits.
    fn new((front, mini, rem): (usize, usize, u64)) -> Self {
        Scan {
            front,
            rem,
            next: 0,
            mini: mini as u8,
            stage: Stage::Front,
            front_run: RUN_UNKNOWN,
            has_last: false,
        }
    }

    /// This key's stash `(quotient, remainder)`.
    fn stash_key<C: Cpu>(&self, stash: &Stash<C>) -> (usize, u64) {
        stash.key(self.front, self.mini as usize, self.rem)
    }

    /// The slot just returned. After returning it, nothing but `remove_current` changes the stage
    /// and `next`.
    fn last(&self, geom: &Geometry) -> Option<Loc> {
        if !self.has_last {
            return None;
        }
        let pos = self.next - 1;
        Some(match self.stage {
            Stage::Front => Loc::Bcmm(Tier::Front, self.front, pos),
            Stage::Back(i) => {
                Loc::Bcmm(Tier::Back, geom.back_targets(self.front)[i as usize].0, pos)
            }
            Stage::Stash => Loc::Stash(pos),
            Stage::Done => unreachable!("a returned slot is never in the done stage"),
        })
    }

    /// Returns the position of the next slot. `None` if there are no more.
    fn advance<D: Bytes, C: Cpu>(
        &mut self,
        view: &View<'_, D, C>,
        stash: Option<&Stash<C>>,
    ) -> Option<Loc> {
        self.has_last = false;
        loop {
            match self.stage {
                Stage::Front => {
                    let (front, mini) = (self.front, self.mini as usize);
                    if self.front_run == RUN_UNKNOWN {
                        let (start, end) = view.run(Tier::Front, front, mini);
                        self.front_run = (start as u8, end as u8);
                    }
                    let (start, end) = (self.front_run.0 as usize, self.front_run.1 as usize);
                    let from = self.next.max(start);
                    if let Some(pos) = view.find_next(Tier::Front, front, from, end, self.rem, None)
                    {
                        self.next = pos + 1;
                        self.has_last = true;
                        return Some(Loc::Bcmm(Tier::Front, front, pos));
                    }
                    // Back and stash have values only when the front is full and this mini is at
                    // least the front's maximum mini.
                    let meta = view.meta(Tier::Front, front);
                    let backed = meta.backed_by_back(mini);
                    debug_assert_eq!(
                        backed,
                        meta.used() == view.geom.front_cap
                            && mini >= meta.mini_of(view.cpu, view.geom.front_cap - 1),
                        "fast back check disagrees with select"
                    );
                    self.next = 0;
                    self.stage = if backed { Stage::Back(0) } else { Stage::Done };
                }
                Stage::Back(i) => {
                    let (bucket, tag) = view.geom.back_targets(self.front)[i as usize];
                    let (start, end) = view.run(Tier::Back, bucket, self.mini as usize);
                    let from = self.next.max(start);
                    if let Some(pos) =
                        view.find_next(Tier::Back, bucket, from, end, self.rem, Some(tag))
                    {
                        self.next = pos + 1;
                        self.has_last = true;
                        return Some(Loc::Bcmm(Tier::Back, bucket, pos));
                    }
                    self.next = 0;
                    // Look at the stash only when this key's quotient has entries. Decided with a
                    // single occupied bit, and read only after finishing the second back.
                    let stashed = || stash.is_some_and(|s| s.rsqf.is_occupied(self.stash_key(s).0));
                    self.stage = match i {
                        0 => Stage::Back(1),
                        _ if stashed() => Stage::Stash,
                        _ => Stage::Done,
                    };
                }
                Stage::Stash => {
                    let stash = stash.expect("the stash stage has a stash");
                    let (q, r) = self.stash_key(stash);
                    match stash.rsqf.find(q, r, self.next) {
                        Some(slot) => {
                            self.next = slot + 1;
                            self.has_last = true;
                            return Some(Loc::Stash(slot));
                        }
                        None => self.stage = Stage::Done,
                    }
                }
                Stage::Done => return None,
            }
        }
    }
}

/// Scans a key's values read-only. (public)
///
/// Returned by `RawMap::get`. To erase values, use the `Cursor` that `get_mut` returns.
pub struct Values<'a, C> {
    view: View<'a, &'a [u8], C>,
    stash: Option<&'a Stash<C>>,
    scan: Scan,
}

impl<C: Cpu> Iterator for Values<'_, C> {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        let loc = self.scan.advance(&self.view, self.stash)?;
        Some(read_loc(&self.view, self.stash.map(|s| &s.rsqf), loc))
    }
}

/// A cursor that points to a key's values one at a time and can erase the one just given. (public)
///
/// The order is front -> first back -> second back -> stash. Receive a value with `next()`,
/// and erase the one just received with `remove_current()`.
pub struct Cursor<'a, C> {
    view: View<'a, &'a mut [u8], C>,
    stash: Option<&'a mut Stash<C>>,
    // Number of entries in the map. `remove_current` decrements it when it erases.
    entries: &'a mut usize,
    scan: Scan,
}

impl<C: Cpu> Cursor<'_, C> {
    /// Returns the `Entry` that points to the key's next value. `None` if there are no more.
    // Does not implement `Iterator`: `Entry` borrows the cursor, so the lifetime of `Item` differs
    // on each `next()` call.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<Entry<'_, C>> {
        let loc = self.scan.advance(&self.view, self.stash.as_deref())?;
        Some(Entry {
            view: View {
                data: &mut *self.view.data,
                geom: self.view.geom,
                cpu: self.view.cpu,
            },
            stash: self.stash.as_deref_mut().map(|s| &mut s.rsqf),
            loc,
        })
    }

    /// Erases the slot just given by `next()`. Returns `true` if erased, `false` if no value was
    /// just given.
    ///
    /// Erasing a front slot, if the front had been full, lifts one slot with the smallest mini
    /// among back and stash. The lifted slot goes at or above the front's last mini, so if the
    /// front range is being scanned, it lands in a place not yet passed. Back and stash are looked
    /// at only after the front range ends, so the lifted slot is not seen twice. Erasing a stash
    /// slot shifts the following RSQF slots forward by one, so the next `next` looks starting from
    /// the same slot index.
    pub fn remove_current(&mut self) -> bool {
        let Some(loc) = self.scan.last(self.view.geom) else {
            return false;
        };
        self.scan.has_last = false;
        // Deleting and promoting change the range of the front bucket, so make the next `next`
        // recompute the range boundaries.
        self.scan.front_run = RUN_UNKNOWN;
        let key = (self.scan.front, self.scan.mini as usize, self.scan.rem);
        remove_loc(&mut self.view, self.stash.as_deref_mut(), key, loc);
        // The next slot moved into the erased position.
        self.scan.next = match loc {
            Loc::Bcmm(_, _, pos) | Loc::Stash(pos) => pos,
        };
        *self.entries -= 1;
        true
    }
}

/// A slot that `RawMap::reserve` took for a key, before its value is known. (internal)
///
/// `commit` writes the value into that slot without looking the key up again. Dropping it without
/// committing, including while a panic unwinds, erases the slot as `Cursor::remove_current` does,
/// so the map holds the same entries as before `reserve` (some may sit in other slots). It borrows
/// the map mutably, so nothing else can move the slot while it exists.
pub struct Reserved<'a, C: Cpu> {
    map: &'a mut RawMap<C>,
    key: (usize, usize, u64),
    loc: Loc,
}

impl<C: Cpu> Reserved<'_, C> {
    /// Writes `value` into the reserved slot and keeps it. If the value does not fit, the slot is
    /// erased.
    pub fn commit(self, value: u64) -> Result<(), ValueOutOfRange> {
        check_value(value, self.map.geom.value_bits)?;
        let (mut view, stash) = self.map.parts_mut();
        write_loc(&mut view, stash.map(|s| &mut s.rsqf), self.loc, value);
        // The slot is kept, so skip the erase in `drop`. `Reserved` owns nothing else to drop.
        std::mem::forget(self);
        Ok(())
    }
}

impl<C: Cpu> Drop for Reserved<'_, C> {
    fn drop(&mut self) {
        let (mut view, stash) = self.map.parts_mut();
        remove_loc(&mut view, stash, self.key, self.loc);
        self.map.entries -= 1;
    }
}

/// Size of the map built from `config` (buffer bytes, slot count). Only computed, no allocation.
/// The byte count equals the size `RawMap::new` actually allocates (`heap_bytes`), and includes the
/// stash RSQF if there is one. The slot count also includes the entries the stash can accept.
pub fn sizing_of(config: Config) -> Result<RawSizing, ConfigError> {
    let geom = Geometry::new(config.fronts, config.key_bits, config.value_bits as usize)?;
    let mut sizing = geom.sizing();
    if let Some(cfg) = config.stash {
        let stash = stash_sizing(&geom, cfg, geom.front_buckets)?;
        let too_large = || ConfigError::TooLarge {
            fronts: config.fronts,
            value_bits: config.value_bits,
        };
        sizing.bytes = sizing
            .bytes
            .checked_add(stash.bytes)
            .ok_or_else(too_large)?;
        sizing.slots = sizing
            .slots
            .checked_add(stash.capacity)
            .ok_or_else(too_large)?;
        sizing.model.stash_slots = stash.capacity as u64;
        // Doubling the front buckets also doubles the stash quotients.
        sizing.doubled_bytes = sizing.doubled_bytes.and_then(|bytes| {
            let front_buckets = geom.front_buckets.checked_mul(2)?;
            let doubled = stash_sizing(&geom, cfg, front_buckets).ok()?;
            bytes.checked_add(doubled.bytes)
        });
    }
    Ok(sizing)
}

/// Exact multimap with the BCF layout. (public)
///
/// `C` is the CPU path (`arch::Cpu`). Every operation uses the value given when the map was
/// created. With a stash, entries of groups whose front and both back buckets are full go to the
/// RSQF. So `Full` occurs when the RSQF reaches its maximum load. Rarely, the RSQF can fail before
/// that: when the end-side run uses up its spare slots, or the block offset reaches its limit.
pub struct RawMap<C> {
    geom: Geometry,
    // Bit buffer that holds all headers and values. Allocated only once in `new`.
    // `base` is the start position aligned to a 64-byte boundary within the buffer. A `Vec` does
    // not move after allocation, so this value stays valid.
    buf: Vec<u8>,
    base: usize,
    buf_len: usize,
    stash: Option<Stash<C>>,
    cpu: C,
    // Number of stored entries. Includes stash entries. Used to decide whether a lookup prefetches
    // overflow locations (`speculates`).
    entries: usize,
}

impl<C: Cpu> RawMap<C> {
    /// Creates an empty map for `config`. Every operation uses the `cpu` path.
    ///
    /// Returns `ConfigError` if the key width cannot hold the front bucket index and the mini
    /// field, or exceeds 64 bits.
    ///
    /// The buffer is allocated at once and zero-filled. If allocation fails, the process aborts as
    /// with `Vec`. A configuration whose size exceeds `isize::MAX` is rejected with
    /// `ConfigError::TooLarge` before allocating.
    pub fn new(config: Config, cpu: C) -> Result<Self, ConfigError> {
        let geom = Geometry::new(config.fronts, config.key_bits, config.value_bits as usize)?;
        let stash = config
            .stash
            .map(|cfg| Stash::new(&geom, cfg, cpu))
            .transpose()?;
        let buf_len = geom.total_bits().div_ceil(8);
        // Reserve one extra line to align the start position to a cache line.
        let buf = vec![0u8; buf_len + CACHE_LINE_BYTES];
        let base = (CACHE_LINE_BYTES - buf.as_ptr() as usize % CACHE_LINE_BYTES) % CACHE_LINE_BYTES;
        let map = Self {
            geom,
            buf,
            base,
            buf_len,
            stash,
            cpu,
            entries: 0,
        };
        // A zero-filled buffer is directly an empty map (`Meta::stored`). So headers are not
        // initialized, and the pages of a large buffer are obtained on first write.
        Ok(map)
    }

    /// Number of bytes of memory the map has allocated. The sum of the BCMM buffer and the stash
    /// RSQF, and it changes only when the stash grows (`grow_stash`).
    pub fn heap_bytes(&self) -> usize {
        self.buf.len() + self.stash.as_ref().map_or(0, |s| s.rsqf.heap_bytes())
    }

    /// Number of stored entries. Includes stash entries.
    pub fn len(&self) -> usize {
        self.entries
    }

    /// Number of entries in the stash. 0 if there is no stash.
    pub fn stash_len(&self) -> usize {
        self.stash.as_ref().map_or(0, |s| s.rsqf.len())
    }

    /// Number of front buckets.
    pub fn fronts(&self) -> usize {
        self.geom.front_buckets
    }

    /// Front bucket index where a key goes. As the key grows, the index never decreases
    /// (`Geometry::split`). The key must fit in `key_bits` bits.
    pub fn front_of(&self, key: u64) -> usize {
        self.geom.split(key).0
    }

    /// Slot count of front and back buckets. Does not include the stash.
    pub fn bucket_slots(&self) -> usize {
        self.geom.front_buckets * self.geom.front_cap + self.geom.back_buckets * self.geom.back_cap
    }

    /// Passes every entry belonging to front bucket `f` to `sink(key, value)`. Does not change the
    /// map.
    ///
    /// Scans in turn the slots of front `f`, the slots in the two back buckets of `f` whose tag
    /// points to `f`, and the quotient range of `f` in the stash. The key is recovered from the
    /// stored position and the remainder (`Geometry::join`). The value is an LSB-first integer.
    pub fn for_each_in_front(&self, f: usize, mut sink: impl FnMut(u64, u64)) {
        assert!(f < self.geom.front_buckets, "front {f} out of range");
        let view = self.view_ref();
        let geom = &self.geom;
        view.meta(Tier::Front, f).for_each_slot(|pos, mini| {
            let (rem, value) = view.entry_at(Tier::Front, f, pos);
            sink(geom.join(f, mini, rem), value);
        });
        // If back and stash have entries of front `f`, the front is full.
        if view.used(Tier::Front, f) < geom.front_cap {
            return;
        }
        // Back buckets are shared by several fronts, so compare the tags 16 slots at a time and
        // read only the matching slots.
        for (bucket, tag) in geom.back_targets(f) {
            let meta = view.meta(Tier::Back, bucket);
            for_each_tag_match(view.tag_bytes(bucket), meta.used(), tag, |pos| {
                let mini = meta.mini_of(view.cpu, pos);
                let (rem, value) = view.entry_at(Tier::Back, bucket, pos);
                sink(geom.join(f, mini, rem), value);
            });
        }
        if let Some(stash) = &self.stash {
            for q in stash.quotients_of(f) {
                for (r, value) in stash.rsqf.run(q) {
                    if stash.front_of(q, r) == f {
                        let key = geom.join(f, stash.mini_of(q, r), stash.rem_of(r));
                        sink(key, value);
                    }
                }
            }
        }
    }

    /// Passes every entry to `sink(key, value)`. The order is unspecified. Does not change the map.
    pub fn for_each(&self, mut sink: impl FnMut(u64, u64)) {
        for f in 0..self.geom.front_buckets {
            self.for_each_in_front(f, &mut sink);
        }
    }

    /// Erases every entry for which `keep(key, value)` is false and returns the number erased.
    ///
    /// For each front, first scan all of that front's entries (including back and stash) to choose
    /// what to erase, then erase. The promotion that erasing causes moves only entries of the same
    /// front, so the scan result stays valid while erasing.
    pub fn retain(&mut self, mut keep: impl FnMut(u64, u64) -> bool) -> usize {
        let mut doomed = Vec::new();
        let mut removed = 0;
        for f in 0..self.geom.front_buckets {
            doomed.clear();
            self.for_each_in_front(f, |key, value| {
                if !keep(key, value) {
                    doomed.push((key, value));
                }
            });
            for &(key, value) in &doomed {
                let found = self.remove_value(key, value);
                debug_assert!(found, "an enumerated entry is removable");
                removed += usize::from(found);
            }
        }
        removed
    }

    /// Erases every entry. The buffer is reallocated zeroed (an empty map), so even pages that were
    /// written go back to the operating system. The stash is emptied at its current size.
    pub fn clear(&mut self) {
        self.buf = vec![0u8; self.buf_len + CACHE_LINE_BYTES];
        self.base =
            (CACHE_LINE_BYTES - self.buf.as_ptr() as usize % CACHE_LINE_BYTES) % CACHE_LINE_BYTES;
        if let Some(stash) = &self.stash {
            let cfg = StashConfig {
                mini_bits: stash.mini_bits,
                load_permille: stash.load_permille,
            };
            self.stash = Some(
                Stash::new(&self.geom, cfg, self.cpu).expect("the same stash was built before"),
            );
        }
        self.entries = 0;
    }

    /// The smallest key that lands in front `f`. If `f == fronts()`, it is the end of the key space
    /// `2^key_bits`. Front indices follow key order, so the keys of front `f` are
    /// `[first_key_of(f), first_key_of(f + 1))`.
    pub fn first_key_of(&self, f: usize) -> u128 {
        let p = (f as u128) << self.geom.key_bits();
        // A rebuild calls this per front, so if it fits in 64 bits, divide with the multiplicative
        // inverse as `join` does.
        match u64::try_from(p) {
            Ok(p) => u128::from(self.geom.front_div.div_ceil(p)),
            Err(_) => p.div_ceil(self.geom.front_buckets as u128),
        }
    }

    /// Erases all values of `key` and returns the number erased.
    pub fn remove_all(&mut self, key: u64) -> usize {
        let mut cursor = self.get_mut(key).expect("checked key is in range");
        let mut removed = 0;
        while cursor.next().is_some() {
            cursor.remove_current();
            removed += 1;
        }
        removed
    }

    /// Erases one value of `key` equal to `target` (an LSB-first integer); returns `true` if one
    /// was erased.
    pub fn remove_value(&mut self, key: u64, target: u64) -> bool {
        let mut cursor = self.get_mut(key).expect("checked key is in range");
        while let Some(entry) = cursor.next() {
            if entry.get() == target {
                return cursor.remove_current();
            }
        }
        false
    }

    /// Inserts at once a batch `batch` of `(key, value)` pairs whose keys all land in front `f`. On
    /// failure (`Full`) the map is unchanged.
    ///
    /// This is the path that moves entries of the old map when resizing. Inserting one at a time
    /// fixes the metadata and shifts the following slots for every slot, but here it sorts the
    /// entries already in the front together with the batch in key order and writes the front
    /// header and values from scratch in one go. Key order is `(mini, remainder)` order, so the
    /// front takes the `front_cap` entries with the smallest mini, and the rest have a mini at
    /// least the front's maximum, so a normal insert puts them in back or stash. If the front is
    /// already full (back may also have entries of this front), it inserts them one at a time. The
    /// contents of `batch` are unspecified after the call.
    pub fn insert_front_batch(
        &mut self,
        f: usize,
        batch: &mut Vec<(u64, u64)>,
    ) -> Result<(), InsertError> {
        debug_assert!(batch.iter().all(|&(key, _)| self.front_of(key) == f));
        // The `insert` and `remove_value` called inside also change the entry count, so re-set it
        // at the end to match the result. `batch` grows inside, so measure its length first.
        let (entries_before, added) = (self.entries, batch.len());
        let result = self.insert_front_batch_inner(f, batch);
        self.entries = entries_before + if result.is_ok() { added } else { 0 };
        result
    }

    fn insert_front_batch_inner(
        &mut self,
        f: usize,
        batch: &mut Vec<(u64, u64)>,
    ) -> Result<(), InsertError> {
        let cap = self.geom.front_cap;
        let used = self.view_ref().used(Tier::Front, f);
        if used == cap {
            for (i, &(key, value)) in batch.iter().enumerate() {
                if self.insert(key, value).is_err() {
                    for &(key, value) in &batch[..i] {
                        self.remove_value(key, value);
                    }
                    return Err(InsertError::Full);
                }
            }
            return Ok(());
        }
        // The front is not full, so back and stash have no entries of this front. The existing
        // entries are only in the front.
        let mut existing = [(0u64, 0u64); MAX_SLOTS];
        let mut kept = 0;
        if used > 0 {
            self.for_each_in_front(f, |key, value| {
                existing[kept] = (key, value);
                kept += 1;
            });
        }
        batch.extend_from_slice(&existing[..kept]);
        let overflow = self.write_front(f, batch);
        for i in 0..overflow {
            let (key, value) = batch[i];
            if self.insert(key, value).is_err() {
                // Erasing the overflowed entries leaves the front full with back and stash empty,
                // and the front is rewritten with its original entries.
                for &(key, value) in &batch[..i] {
                    self.remove_value(key, value);
                }
                // The original entries are still in a stack array, so they are not copied to the
                // heap.
                self.write_front(f, &mut existing[..kept]);
                return Err(InsertError::Full);
            }
        }
        Ok(())
    }

    /// Writes the header and values of front `f` from scratch using the `front_cap` entries with
    /// the smallest mini among `entries` (all of whose keys land in front `f`). The previous
    /// contents are discarded, so back and stash must have no entries of `f`. The remaining entries
    /// are gathered at the front of `entries` and their count is returned. The mini of the
    /// remaining entries is at least the front's maximum mini.
    ///
    /// Counts per mini first (counting sort) to determine slot positions, so there is no comparison
    /// sort. The order of slots with the same mini does not matter.
    fn write_front(&mut self, f: usize, entries: &mut [(u64, u64)]) -> usize {
        let (mut view, _) = self.parts_mut();
        let geom = view.geom;
        let cap = geom.front_cap;
        // To do the key split (`split`) only once, keep `(mini, remainder)` for the first
        // `SPLIT_BUF` entries. A batch larger than that is a rare case of clustered keys, so
        // recompute.
        const SPLIT_BUF: usize = 2 * MAX_SLOTS;
        let mut minis = [0u8; SPLIT_BUF];
        let mut rems = [0u64; SPLIT_BUF];
        let mut counts = [0usize; MINI];
        for (i, &(key, _)) in entries.iter().enumerate() {
            let (_, mini, rem) = geom.split(key);
            counts[mini] += 1;
            if i < SPLIT_BUF {
                minis[i] = mini as u8;
                rems[i] = rem;
            }
        }
        // Fill the number of slots to put in the front in mini order. `take[m]` is the number taken
        // from mini `m` into the front, and the start position of its slots is `start[m]`.
        let mut take = [0usize; MINI];
        let mut start = [0usize; MINI];
        let mut placed = 0;
        for m in 0..MINI {
            start[m] = placed;
            take[m] = counts[m].min(cap - placed);
            placed += take[m];
        }
        // The metadata is, per mini, as many 0s as slots followed by separator 1. The position of
        // separator `m` is `(slot count up to mini m) + m`.
        let mut bits = 0u128;
        for m in 0..MINI {
            bits |= 1 << (start[m] + take[m] + m);
        }
        let mut overflow = 0;
        for i in 0..entries.len() {
            let (key, value) = entries[i];
            let (mini, rem) = if i < SPLIT_BUF {
                (minis[i] as usize, rems[i])
            } else {
                let (_, mini, rem) = geom.split(key);
                (mini, rem)
            };
            if take[mini] > 0 {
                take[mini] -= 1;
                view.set_front_slot(f, start[mini], rem, value);
                start[mini] += 1;
            } else {
                entries[overflow] = (key, value);
                overflow += 1;
            }
        }
        view.set_meta(Tier::Front, f, Meta::new(bits, MINI + cap));
        view.check_invariant(f);
        overflow
    }

    fn check_key(&self, key: u64) -> Result<(), KeyOutOfRange> {
        let key_bits = self.geom.key_bits();
        if key_bits == MAX_KEY_BITS || key >> key_bits == 0 {
            Ok(())
        } else {
            Err(KeyOutOfRange { key_bits })
        }
    }

    /// Read-only view. Sees only the buffer range that holds keys.
    fn view_ref(&self) -> View<'_, &[u8], C> {
        View {
            data: &self.buf[self.base..self.base + self.buf_len],
            geom: &self.geom,
            cpu: self.cpu,
        }
    }

    /// Borrows the write view and the stash together. The two fields can be borrowed separately, so
    /// operations that change both, like promotion, use it.
    fn parts_mut(&mut self) -> (View<'_, &mut [u8], C>, Option<&mut Stash<C>>) {
        let view = View {
            data: &mut self.buf[self.base..self.base + self.buf_len],
            geom: &self.geom,
            cpu: self.cpu,
        };
        (view, self.stash.as_mut())
    }

    /// Adds `value` under `key`.
    /// Errors: `KeyOutOfRange` if the key exceeds the map's key width, `ValueOutOfRange` if the
    /// value exceeds its value width. If the front bucket and both back buckets are full and there
    /// is no stash or the stash is full too, the error is `Full` and the map is unchanged.
    pub fn insert(&mut self, key: u64, value: u64) -> Result<(), InsertError> {
        self.insert_at(key, value).map(|_| ())
    }

    /// Takes a slot for `key` before its value is known, and returns it as a `Reserved` that
    /// either writes the value there (`commit`) or erases the slot when dropped. Errors are those
    /// of `insert`, and on an error the map is unchanged.
    ///
    /// The slot holds a zero value until `commit`. Writing it costs one store to a line the insert
    /// already touched, and keeps every slot's value defined.
    pub fn reserve(&mut self, key: u64) -> Result<Reserved<'_, C>, InsertError> {
        let loc = self.insert_at(key, 0)?;
        Ok(Reserved {
            key: self.geom.split(key),
            loc,
            map: self,
        })
    }

    /// `insert`, returning the position of the new entry. The position is valid until the map
    /// changes again.
    fn insert_at(&mut self, key: u64, value: u64) -> Result<Loc, InsertError> {
        self.check_key(key).map_err(InsertError::KeyOutOfRange)?;
        check_value(value, self.geom.value_bits).map_err(InsertError::ValueOutOfRange)?;
        let (front, mini, rem) = self.geom.split(key);
        let (mut view, mut stash) = self.parts_mut();
        let loc = match view.insert(front, mini, rem, value) {
            Ok((tier, bucket, pos)) => Loc::Bcmm(tier, bucket, pos),
            Err(NoBackRoom { last_mini }) => {
                let stash = stash.as_deref_mut().ok_or(InsertError::Full)?;
                view.insert_overflow(stash, (front, mini, rem), value, last_mini)
                    .map_err(|RsqfFull| InsertError::Full)?
            }
        };
        check_stash_invariant(&view, stash.as_deref(), front);
        self.entries += 1;
        Ok(loc)
    }

    /// Returns the values of `key` read-only. If the key is absent, `next()` returns `None`
    /// immediately. Error `KeyOutOfRange` if the key exceeds the map's key width.
    pub fn get(&self, key: u64) -> Result<Values<'_, C>, KeyOutOfRange> {
        self.check_key(key)?;
        let (front, mini, rem) = self.geom.split(key);
        // Requesting every line the lookup will read up front reduces dependent misses. The second
        // line of the front header and the value line are requested before reading the header,
        // and back and stash too if the key may have overflowed. If `prefetch` was called earlier,
        // this just requests the same lines again.
        self.prefetch_at(front, mini);
        Ok(Values {
            scan: Scan::new((front, mini, rem)),
            view: self.view_ref(),
            stash: self.stash.as_ref(),
        })
    }

    /// Upper bound on the number of values of `key`. Reads only one front header. If the key's
    /// values cannot be in back or stash (the front is not full or this mini is below the front's
    /// maximum mini), it is the front slot count; if they may be, it is `usize::MAX`.
    pub fn values_bound(&self, key: u64) -> Result<usize, KeyOutOfRange> {
        self.check_key(key)?;
        let (front, mini, _) = self.geom.split(key);
        Ok(
            if self
                .view_ref()
                .meta(Tier::Front, front)
                .backed_by_back(mini)
            {
                usize::MAX
            } else {
                self.geom.front_cap
            },
        )
    }

    /// Returns a cursor that scans and can erase the values of `key`. Key handling rules are the
    /// same as `get`.
    pub fn get_mut(&mut self, key: u64) -> Result<Cursor<'_, C>, KeyOutOfRange> {
        self.check_key(key)?;
        let scan = Scan::new(self.geom.split(key));
        // `parts_mut` borrows the whole map, so borrow the fields separately to also borrow the
        // entry count.
        let view = View {
            data: &mut self.buf[self.base..self.base + self.buf_len],
            geom: &self.geom,
            cpu: self.cpu,
        };
        Ok(Cursor {
            scan,
            view,
            stash: self.stash.as_mut(),
            entries: &mut self.entries,
        })
    }

    /// Requests that the memory a lookup of `key` will read be prefetched into cache. Has no effect
    /// on the result.
    ///
    /// When looking up many keys, calling it for a key a few ahead overlaps memory latency with
    /// lookups. If the key is out of range it does nothing. The address is computed from the key
    /// bits alone without reading memory, so this call itself does not wait.
    ///
    /// A lookup reads the whole metadata of the front bucket, this mini's range in plane 0, and the
    /// value of the slot it finds. So it requests four places.
    /// - The first and last byte of the `META_LOAD_BYTES` bytes that hold the metadata. This range
    ///   can straddle a cache-line boundary, so request both ends.
    /// - The position in plane 0 and the value area where this key's slot is predicted to be. The
    ///   exact slot position needs the metadata, but if keys are spread evenly, the slots of mini
    ///   `m` are near `m * slot count / 64`. The request does not wait for the metadata, so
    ///   lookups of absent keys do not slow down.
    ///
    /// Back and stash are seen only for some keys of groups whose front is full, so prefetch only
    /// for keys that `speculates` picks. Requesting the same cache line twice gives the same
    /// result and memory traffic, so duplicates are not filtered.
    pub fn prefetch(&self, key: u64) {
        if self.check_key(key).is_err() {
            return;
        }
        let (front, mini, _) = self.geom.split(key);
        self.prefetch_at(front, mini);
    }

    /// Used by `prefetch` and `get`. Requests by the `(front, mini)` of the split key.
    fn prefetch_at(&self, front: usize, mini: usize) {
        let predicted = (mini * self.geom.front_cap / MINI).min(self.geom.front_cap - 1);
        let meta = self.geom.meta_offset(Tier::Front, front);
        for offset in [
            meta,
            meta + 8 * (META_LOAD_BYTES - 1),
            self.geom.body_offset(Tier::Front, front) + predicted * self.geom.head_bits,
            self.geom.value_offset(Tier::Front, front, predicted),
        ] {
            self.prefetch_bit(offset);
        }
        self.prefetch_overflow(front, mini);
    }

    /// Prefetches the places a lookup reads when looking for overflowed entries (the headers of the
    /// two back buckets, the home block of the stash). Does nothing if `speculates` does not pick
    /// this mini.
    fn prefetch_overflow(&self, front: usize, mini: usize) {
        if !self.speculates(mini) {
            return;
        }
        for (bucket, _) in self.geom.back_targets(front) {
            // The first and last byte of the header. With no value and a narrow remainder, the back
            // header is shorter than 64 bytes.
            let meta = self.geom.meta_offset(Tier::Back, bucket);
            self.prefetch_bit(meta);
            self.prefetch_bit(meta + self.geom.back.header_bits - 8);
        }
        if let Some(stash) = &self.stash {
            let (q, _) = stash.key(front, mini, 0);
            stash.rsqf.prefetch(q);
        }
    }

    /// Whether a key of mini `mini` is likely to be found at an overflow position, so a lookup
    /// prefetches the two back buckets and the stash location before it reads the front header.
    ///
    /// Those positions depend on the key alone, so they can be requested together with the front
    /// header. A lookup of an overflowed key then finishes in one memory round trip instead of
    /// dependent misses (front -> back -> back -> stash). Each request costs cache lines, so only
    /// keys likely to have overflowed are picked: those whose mini is at least `T = 0.9 * MINI *
    /// front_cap / k`, where `k` is the average number of entries per front.
    ///
    /// A front holds `front_cap` entries starting from the smallest mini, so a front with `x`
    /// entries hands over entries whose mini is at least about `MINI * front_cap / x`. Multiplying
    /// by 0.9 also picks fronts with more entries than average. If `k <= front_cap`, `T` is close
    /// to `MINI` and almost no key is picked.
    fn speculates(&self, mini: usize) -> bool {
        // `10 * mini * entries >= 9 * MINI * front_cap * front_buckets`, which compares without
        // division. For both sides to saturate, the entry or slot count must exceed 2^50, which no
        // real map reaches.
        (10 * mini as u64).saturating_mul(self.entries as u64) >= self.geom.speculation_threshold
    }

    /// Replaces the stash with a new one that has twice the quotients per front, and returns the
    /// number of bytes added.
    ///
    /// This is the path that grows only the stash instead of the whole map when `Full` occurs
    /// because the stash is full. If keys cluster, growing the map leaves the fronts of those keys
    /// overflowing as before, so the stash must grow to insert them. The cost of reinserting
    /// entries into the new stash is proportional to the number of stash entries (the stash is
    /// at most a few percent of the BCMM slot count). If `allow(bytes to be added)` refuses, or the
    /// quotient is already as many as the minis per front, it changes nothing and returns `None`.
    /// Even if the quotient layout changes, the rule for stash entries (the front is full and the
    /// mini is at least the front's maximum) still holds, so lookups and promotion remain correct.
    pub fn grow_stash(&mut self, allow: impl FnOnce(usize) -> bool) -> Option<usize> {
        let old = self.stash.as_ref()?;
        if old.mini_bits >= MINI_FIELD_BITS as i32 {
            return None;
        }
        let cfg = StashConfig {
            mini_bits: old.mini_bits + 1,
            load_permille: old.load_permille,
        };
        let added = stash_sizing(&self.geom, cfg, self.geom.front_buckets)
            .ok()?
            .bytes
            .saturating_sub(old.rsqf.heap_bytes());
        if !allow(added) {
            return None;
        }
        let mut new = Stash::new(&self.geom, cfg, self.cpu).ok()?;
        for q in 0..old.rsqf.quotients() {
            if !old.rsqf.is_occupied(q) {
                continue;
            }
            for (r, value) in old.rsqf.run(q) {
                let f = old.front_of(q, r);
                let (nq, nr) = new.key(f, old.mini_of(q, r), old.rem_of(r));
                new.rsqf.insert(nq, nr, value).ok()?;
            }
        }
        // Growing the quotient also shortens the remainder by one bit, so if the block count is
        // unchanged the byte count can decrease.
        let added = new.rsqf.heap_bytes().saturating_sub(old.rsqf.heap_bytes());
        self.stash = Some(new);
        Some(added)
    }

    /// Prefetches the header and values of front bucket `f`. Used for the front that a rebuild will
    /// read and write in its next operation.
    pub fn prefetch_front(&self, f: usize) {
        if f >= self.geom.front_buckets {
            return;
        }
        let start = self.geom.meta_offset(Tier::Front, f);
        let end = self.geom.value_offset(Tier::Front, f, self.geom.front_cap);
        let mut offset = start;
        while offset < end {
            self.prefetch_bit(offset);
            offset += 8 * CACHE_LINE_BYTES;
        }
    }

    /// Prefetches the cache line that holds bit position `offset` of the buffer.
    fn prefetch_bit(&self, offset: usize) {
        debug_assert!(
            offset / 8 <= self.buf_len,
            "prefetch address {offset} is outside the map"
        );
        if let Some(bytes) = self.buf.get(self.base + offset / 8..) {
            prefetch_read(bytes.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{Scalar, Simd};
    use std::collections::BTreeMap;

    /// The map most tests use. Exercises this architecture's SIMD path.
    type TestMap = RawMap<Simd>;

    /// The test machine must support this architecture's SIMD path. That way the tests exercise
    /// that path.
    fn simd() -> Simd {
        Simd::detect().expect("tests need this architecture's SIMD path (AVX2 and BMI2 on x86-64)")
    }

    /// The multiplicative-inverse division matches hardware division at every boundary.
    #[test]
    fn divisor_matches_division() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let fixed = [
            1u64,
            2,
            3,
            7,
            8,
            9,
            10,
            13,
            37,
            100,
            641,
            1 << 20,
            (1 << 20) + 1,
            u64::MAX / 3,
            u64::MAX,
        ];
        let random: Vec<u64> = (0..200)
            .map(|_| {
                let (a, b) = (next(), next());
                (a >> (b % 63)).max(1)
            })
            .collect();
        for d in fixed.into_iter().chain(random) {
            let div = Divisor::new(d);
            let edges = [0, 1, d - 1, d, d.wrapping_add(1), u64::MAX - 1, u64::MAX];
            let samples: Vec<u64> = (0..200).map(|_| next()).collect();
            for n in edges.into_iter().chain(samples) {
                assert_eq!(div.div_ceil(n), n.div_ceil(d), "{n} / {d}");
            }
        }
    }

    fn new_map(config: Config) -> Result<TestMap, ConfigError> {
        RawMap::new(config, simd())
    }

    /// With no value and a remainder of 1 or 4 bits, the back header is shorter than 64 bytes.
    /// Prefetching overflow positions on a full map does not point outside the map (the
    /// `prefetch_bit` check in debug builds).
    #[test]
    fn short_back_headers_prefetch_inside_the_map() {
        for key_bits in [10u32, 13] {
            let mut map = new_map(cfg(3, key_bits, 0)).unwrap();
            for key in 0..1u64 << key_bits {
                let _ = map.insert(key, 0);
            }
            for key in 0..1u64 << key_bits {
                map.prefetch(key);
                let mut values = map.get(key).unwrap();
                while values.next().is_some() {}
            }
        }
    }

    /// Makes a key of key width 20 (front_bits = 6, remainder 8 bits). (front bucket, mini,
    /// remainder)
    fn key(front: u64, mini: u64, rem: u64) -> u64 {
        (front << 14) | (mini << 8) | rem
    }

    /// Test configuration.
    fn cfg(front_bits: u32, key_bits: u32, value_bits: u32) -> Config {
        Config {
            fronts: 1 << front_bits,
            key_bits,
            value_bits,
            stash: None,
        }
    }

    /// The configurations a test runs on.
    fn configs(front_bits: u32, key_bits: u32, value_bits: u32) -> impl Iterator<Item = Config> {
        let configs = [cfg(front_bits, key_bits, value_bits)];
        configs.into_iter()
    }

    /// The map most tests use. Key width 20, 16-bit values, no stash.
    fn map() -> TestMap {
        map_with(cfg(6, 20, 16), simd())
    }

    /// A map for `config` that uses the `cpu` path.
    fn map_with<C: Cpu>(config: Config, cpu: C) -> RawMap<C> {
        RawMap::new(config, cpu).unwrap()
    }

    /// Values read with the cursor of `get_mut`.
    fn values<C: Cpu>(map: &mut RawMap<C>, key: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut cursor = map.get_mut(key).unwrap();
        while let Some(entry) = cursor.next() {
            out.push(entry.get());
        }
        out.sort_unstable();
        out
    }

    /// Erases the next value of the cursor and returns it.
    fn take_next<C: Cpu>(cursor: &mut Cursor<'_, C>) -> Option<u64> {
        let value = cursor.next()?.get();
        assert!(cursor.remove_current());
        Some(value)
    }

    #[test]
    fn config_rejects_widths_that_cannot_be_exact() {
        // The key width must be at least 13 bits: front bucket 6 bits + mini 6 bits + minimum
        // remainder 1 bit. 12 holds front and mini but leaves a 0-bit remainder.
        for key_bits in [11u32, 12] {
            assert_eq!(
                new_map(cfg(6, key_bits, 16)).err(),
                Some(ConfigError::KeyTooNarrow {
                    key_bits,
                    min_bits: 13
                })
            );
        }
        assert_eq!(
            new_map(Config {
                fronts: 4,
                ..cfg(6, 20, 16)
            })
            .err(),
            Some(ConfigError::Fronts { fronts: 4 })
        );
        assert_eq!(
            new_map(Config {
                key_bits: 65,
                ..cfg(6, 20, 16)
            })
            .err(),
            Some(ConfigError::KeyTooWide { key_bits: 65 })
        );
        // The remainder bit count need not be a multiple of 8. 9 bits (21 - 6 - 6) split into an
        // 8-bit header and a 1-bit suffix.
        let m = new_map(cfg(6, 21, 16)).unwrap();
        assert_eq!((m.geom.head_bits, m.geom.suffix_bits), (8, 1));
    }

    #[test]
    fn remainder_bits_are_key_bits_minus_structure() {
        let m = map();
        assert_eq!(m.geom.rem_bits, 8);
        assert_eq!(m.geom.key_bits(), 20);
        assert_eq!(m.geom.value_bits, 16);
    }

    #[test]
    fn header_fits_one_cache_line() {
        // front_bits = 6, so the remainder is `key_bits - 12` bits. Check every width from 1 to 52.
        for key_bits in 13u32..=64 {
            let m = new_map(cfg(6, key_bits, 16)).unwrap();
            let geom = &m.geom;
            assert!(header_bytes(Tier::Front, geom.front_cap, geom.head_bits) <= HEADER_BYTES);
            assert!(header_bytes(Tier::Back, geom.back_cap, geom.head_bits) <= HEADER_BYTES);
            assert_eq!(geom.head_bits + geom.suffix_bits, geom.rem_bits);
        }
    }

    /// The narrower the header field, the more slots, but never above `MAX_SLOTS`, and from 8 bits
    /// up the slot count is the same regardless of the remainder width.
    #[test]
    fn slots_grow_as_the_remainder_narrows() {
        let caps: Vec<usize> = (1u32..=20)
            .map(|rem| new_map(cfg(6, 12 + rem, 16)).unwrap().geom.front_cap)
            .collect();
        assert_eq!(&caps[..8], [64, 64, 64, 64, 64, 64, 56, 49]);
        assert!(caps[7..].iter().all(|&c| c == 49), "{caps:?}");
    }

    #[test]
    fn map_data_starts_on_a_cache_line() {
        // Only the buffer start is aligned. Bucket headers are not, so a header can straddle two
        // cache lines.
        for front_bits in [3u32, 6, 10] {
            let m = new_map(cfg(front_bits, front_bits + 6 + 16, 13)).unwrap();
            assert_eq!((m.buf.as_ptr() as usize + m.base) % CACHE_LINE_BYTES, 0);
        }
    }

    #[test]
    fn tag_search_matches_scalar_search() {
        let mut state = 0x7a3c_9e11_d4f0_2b65u64;
        for trial in 0..2000usize {
            let mut bytes = [0u8; 18];
            for b in bytes.iter_mut() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (state >> 56) as u8;
            }
            let used = trial % 35;
            let tag = (trial % 16) as u32;
            let nibble = |i: usize| ((bytes[i / 2] >> (4 * (i % 2))) & 0xf) as u32;
            let expected = (0..used).find(|&i| nibble(i) == tag);
            assert_eq!(
                first_tag_match(&bytes, used, tag),
                expected,
                "trial {trial}"
            );
        }
    }

    #[test]
    fn values_wider_than_64_bits_are_rejected_before_allocating() {
        // A 65-bit value width exceeds the limit, so it must be rejected before creating the
        // buffer.
        assert!(matches!(
            new_map(cfg(6, 20, 65)),
            Err(ConfigError::ValueTooWide { value_bits: 65 })
        ));
    }

    #[test]
    fn entry_set_replaces_the_value_or_reports_a_range_error() {
        let mut m = new_map(cfg(6, 20, 12)).unwrap();
        m.insert(key(0, 0, 1), 0x201).unwrap();
        let mut cursor = m.get_mut(key(0, 0, 1)).unwrap();
        let mut entry = cursor.next().unwrap();
        assert_eq!(entry.set(0x1000), Err(ValueOutOfRange { value_bits: 12 }));
        assert_eq!(entry.get(), 0x201);
        assert_eq!(entry.set(0x234), Ok(()));
        assert_eq!(entry.get(), 0x234);
    }

    #[test]
    fn remove_current_without_a_yielded_value_is_false() {
        let mut m = map();
        m.insert(key(0, 0, 1), 9).unwrap();
        let mut cursor = m.get_mut(key(0, 0, 1)).unwrap();
        assert!(!cursor.remove_current());
    }

    #[test]
    fn get_reports_presence_and_rejects_wide_keys() {
        let mut m = map();
        assert!(m.get(key(1, 2, 3)).unwrap().next().is_none());
        m.insert(key(1, 2, 3), 1).unwrap();
        assert!(m.get(key(1, 2, 3)).unwrap().next().is_some());
        assert!(m.get(key(1, 2, 4)).unwrap().next().is_none());
        assert!(m.get(1u64 << 20).is_err());
    }

    #[test]
    fn errors_have_readable_messages() {
        let config = ConfigError::KeyTooNarrow {
            key_bits: 11,
            min_bits: 12,
        };
        assert!(config.to_string().contains("at least 12"));
        assert!(InsertError::Full.to_string().contains("full"));
        let value = InsertError::ValueOutOfRange(ValueOutOfRange { value_bits: 3 });
        assert!(value.to_string().contains("3 bits"));
    }

    #[test]
    fn prefetch_never_changes_results() {
        for config in configs(6, 20, 16) {
            let mut m = map_with(config, simd());
            m.insert(key(4, 2, 7), 5).unwrap();
            // Call it for every front bucket and mini, to also check that the predicted value
            // position does not point outside the buffer.
            for front in 0..64 {
                for mini in 0..64 {
                    m.prefetch(key(front, mini, 7));
                }
            }
            m.prefetch(1u64 << 20);
            assert_eq!(values(&mut m, key(4, 2, 7)), [5]);
        }
    }

    #[test]
    fn heap_bytes_is_the_buffer_and_debug_names_the_map() {
        let m = map();
        assert!(m.heap_bytes() >= m.geom.total_bits() / 8);
        let text = format!("{m:?}");
        assert!(text.contains("key_bits: 20"));
        assert!(text.contains("heap_bytes"));
    }

    #[test]
    fn select128_finds_the_kth_set_bit_across_words() {
        // Bits are set at bit positions 0, 3, 63, 64, 100, 127.
        let positions = [0usize, 3, 63, 64, 100, 127];
        let bits = positions.iter().fold(0u128, |acc, &p| acc | 1 << p);
        for (k, &pos) in positions.iter().enumerate() {
            assert_eq!(select128(Scalar, bits, k), pos, "k = {k}");
            assert_eq!(select128(simd(), bits, k), pos, "k = {k}");
        }
    }

    /// Builds the unary metadata from the per-mini slot counts `counts`. The reference for
    /// comparison.
    fn encode_meta(counts: &[usize; MINI]) -> u128 {
        let mut bits = 0u128;
        let mut at = 0;
        for &count in counts {
            at += count;
            bits |= 1 << at;
            at += 1;
        }
        bits
    }

    /// Compares every `Meta` operation with the value computed directly from the per-mini slot
    /// counts.
    fn check_meta_against_counts<C: Cpu>(cpu: C, cap: usize, counts: &[usize; MINI]) {
        let len = MINI + cap;
        let meta = Meta::new(encode_meta(counts), len);
        let used: usize = counts.iter().sum();
        assert_eq!(meta.used(), used, "{counts:?}");
        let mut start = 0;
        let mut minis = Vec::new();
        for (m, &count) in counts.iter().enumerate() {
            assert_eq!(meta.run(cpu, m), (start, start + count), "mini {m}");
            assert_eq!(meta.sep(cpu, m), start + count + m, "mini {m}");
            minis.extend(std::iter::repeat_n(m, count));
            start += count;
        }
        for (pos, &mini) in minis.iter().enumerate() {
            assert_eq!(meta.mini_of(cpu, pos), mini, "pos {pos}");
        }
        for m in 0..MINI {
            let expected = used == cap && m >= minis[cap - 1];
            assert_eq!(meta.backed_by_back(m), expected, "mini {m}, {counts:?}");

            let sep = meta.sep(cpu, m);
            if used < cap {
                let mut grown = *counts;
                grown[m] += 1;
                assert_eq!(meta.insert_zero(sep), Meta::new(encode_meta(&grown), len));
            }
            if counts[m] > 0 {
                let mut shrunk = *counts;
                shrunk[m] -= 1;
                assert_eq!(meta.remove_zero(sep), Meta::new(encode_meta(&shrunk), len));
            }
        }
    }

    #[test]
    fn meta_operations_match_direct_counts() {
        let mut state = 0x51ed_270b_9a3f_c4d1u64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % bound
        };
        // Front (49 slots) and back (34 slots) for an 8-bit remainder, and a small bucket.
        for cap in [49usize, 34, 9] {
            for trial in 0..300 {
                // Cover empty, full, and in-between buckets evenly. For the full bucket, also check
                // the back test and erasing.
                let used = match trial % 3 {
                    0 => cap,
                    1 => next(cap + 1),
                    _ => trial % (cap + 1),
                };
                let mut counts = [0usize; MINI];
                // Also build the case where slots are crowded into a few minis.
                let spread = 1 + next(MINI);
                for _ in 0..used {
                    counts[next(spread) * (MINI / spread)] += 1;
                }
                check_meta_against_counts(Scalar, cap, &counts);
                check_meta_against_counts(simd(), cap, &counts);
            }
        }
    }

    #[test]
    fn meta_ignores_bytes_after_the_metadata() {
        // In a header the plane bytes follow the metadata. If they are not dropped on read, the
        // slot count and back test come out wrong.
        let mut counts = [0usize; MINI];
        let len = MINI + 49;
        for used in [0usize, 1, 30, 49] {
            counts[MINI / 2] = used;
            let clean = Meta::new(encode_meta(&counts), len);
            let dirty = clean.stored() | (u128::MAX << len);
            assert_eq!(Meta::from_stored(dirty, len), clean);
            assert_eq!(Meta::from_stored(dirty, len).used(), used);
        }
    }

    /// A zero-allocated header reads as an empty bucket, and storing then reading gives the same
    /// result in every slot layout.
    #[test]
    fn zero_meta_reads_as_empty_and_stored_meta_round_trips() {
        let empty = Meta::new(encode_meta(&[0; MINI]), MINI + 49);
        assert_eq!(Meta::from_stored(0, MINI + 49), empty);
        assert_eq!(
            Meta::from_stored(u128::MAX << (MINI + 49), MINI + 49),
            empty
        );
        let mut state = 0x5eed_u64;
        for cap in [1usize, 7, 49, 64] {
            for _ in 0..500 {
                let mut counts = [0usize; MINI];
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let used = (state >> 33) as usize % (cap + 1);
                for _ in 0..used {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    counts[(state >> 40) as usize % MINI] += 1;
                }
                let meta = Meta::new(encode_meta(&counts), MINI + cap);
                assert_eq!(
                    meta.stored().checked_shr((MINI + cap) as u32).unwrap_or(0),
                    0,
                    "stored bits stay below len"
                );
                assert_eq!(Meta::from_stored(meta.stored(), MINI + cap), meta);
            }
        }
    }

    #[test]
    fn values_have_any_bit_width_and_are_opaque() {
        for value_bits in 0..=64u32 {
            for config in configs(6, 20, value_bits) {
                let mut m = new_map(config).unwrap();
                let payload = 0x9e37_79b9_7f4a_7c15u64.unbounded_shr(64 - value_bits);
                m.insert(key(3, 4, 5), payload).unwrap();
                assert_eq!(
                    values(&mut m, key(3, 4, 5)),
                    [payload],
                    "value_bits {value_bits}"
                );
            }
        }
    }

    #[test]
    fn value_must_fit_the_width() {
        // For a 12-bit value, reject if the 13th or a higher bit is set.
        let mut m = new_map(cfg(6, 20, 12)).unwrap();
        assert!(matches!(
            m.insert(key(0, 0, 0), 0x1000),
            Err(InsertError::ValueOutOfRange(ValueOutOfRange {
                value_bits: 12
            }))
        ));
        assert!(m.insert(key(0, 0, 0), 0xfff).is_ok());
    }

    #[test]
    fn keys_outside_the_width_are_rejected() {
        for config in configs(6, 20, 16) {
            let mut map = map_with(config, simd());
            let too_big = 1u64 << 20;
            assert!(matches!(
                map.insert(too_big, 1),
                Err(InsertError::KeyOutOfRange(KeyOutOfRange { key_bits: 20 }))
            ));
            assert!(matches!(
                map.get(too_big),
                Err(KeyOutOfRange { key_bits: 20 })
            ));
            assert!(values(&mut map, key(0, 0, 0)).is_empty());
        }
    }

    #[test]
    fn back_targets_invert_to_their_front_bucket() {
        for front_bits in [3u32, 6, 8, 10] {
            let geom = Geometry::new(1 << front_bits, front_bits + 6 + 8, 0).unwrap();
            for f in 0..geom.front_buckets {
                for (bucket, tag) in geom.back_targets(f) {
                    assert!(bucket < geom.back_buckets);
                    assert_eq!(geom.owner(bucket, tag), f, "front {f} at back {bucket}");
                }
            }
        }
    }

    #[test]
    fn both_back_choices_are_distinct_buckets_for_every_front() {
        for front_bits in [3u32, 6, 8, 10, 16] {
            let geom = Geometry::new(1 << front_bits, front_bits + 6 + 8, 0).unwrap();
            for f in 0..geom.front_buckets {
                let [(first, _), (second, _)] = geom.back_targets(f);
                // With front_bits = 3 the first-choice bucket is only one, but the second choice is
                // still different.
                assert_ne!(first, second, "front {f} with front_bits {front_bits}");
            }
        }
    }

    #[test]
    fn remove_current_after_end_returns_false_and_keeps_values() {
        let mut map = map();
        let k = key(2, 3, 4);
        map.insert(k, 7).unwrap();
        let mut cursor = map.get_mut(k).unwrap();
        assert!(cursor.next().is_some());
        assert!(cursor.next().is_none());
        assert!(!cursor.remove_current());
        assert_eq!(values(&mut map, k), [7]);
    }

    #[test]
    fn remove_current_erases_the_yielded_value() {
        let mut map = map();
        let k = key(2, 3, 4);
        map.insert(k, 7).unwrap();
        let mut cursor = map.get_mut(k).unwrap();
        assert_eq!(take_next(&mut cursor), Some(7));
        assert!(values(&mut map, k).is_empty());
    }

    #[test]
    fn same_key_values_come_back_as_a_set() {
        for config in configs(6, 20, 16) {
            let mut map = map_with(config, simd());
            let k = key(5, 3, 0x42);
            map.insert(k, 1).unwrap();
            map.insert(k, 2).unwrap();
            map.insert(key(5, 3, 0x43), 9).unwrap();
            map.insert(k, 3).unwrap();

            assert_eq!(values(&mut map, k), [1, 2, 3]);
            assert_eq!(values(&mut map, key(5, 3, 0x43)), [9]);
            assert!(values(&mut map, key(5, 3, 0x44)).is_empty());
        }
    }

    #[test]
    fn overflow_spills_to_backyard_and_promotion_keeps_every_value() {
        for config in configs(6, 20, 16) {
            let mut map = map_with(config, simd());
            // All go to front bucket 0, but they are distinguishable because the keys differ.
            let keys: Vec<u64> = (0..60u64).map(|i| key(0, i % 64, i)).collect();
            for (i, k) in keys.iter().enumerate() {
                map.insert(*k, i as u64).unwrap();
            }

            let mut live = vec![true; keys.len()];
            // Erasing a front slot lifts a back slot. Check every value after each erase.
            for i in (0..keys.len()).step_by(3) {
                let mut cursor = map.get_mut(keys[i]).unwrap();
                assert_eq!(take_next(&mut cursor), Some(i as u64));
                live[i] = false;
                for (j, k) in keys.iter().enumerate() {
                    let expected = if live[j] { vec![j as u64] } else { Vec::new() };
                    assert_eq!(values(&mut map, *k), expected, "key {j} after removing {i}");
                }
            }
        }
    }

    #[test]
    fn insert_fails_only_when_front_and_back_are_full() {
        for config in configs(6, 20, 16) {
            let mut map = map_with(config, simd());
            // Front bucket 0 has two different back choices, so both back buckets can be filled
            // completely.
            let capacity = map.geom.front_cap + 2 * map.geom.back_cap;
            let accepted = (0..200u64)
                .filter(|&i| map.insert(key(0, i % 64, i % 256), i).is_ok())
                .count();
            assert_eq!(accepted, capacity);
            assert!(map.insert(key(1, 0, 1), 0).is_ok());
        }
    }

    #[test]
    fn full_back_buckets_make_room_by_moving_another_fronts_entry() {
        for config in configs(6, 20, 16) {
            let mut m = map_with(config, simd());
            let (cap, back_cap) = (m.geom.front_cap, m.geom.back_cap);
            // List of values by (front, mini, remainder).
            let mut model: BTreeMap<(u64, u64, u64), Vec<u64>> = BTreeMap::new();
            let mut put = |m: &mut TestMap, f: u64, i: usize| {
                let (mini, rem) = ((i % 64) as u64, ((i / 64) % 256) as u64);
                let ok = m.insert(key(f, mini, rem), i as u64).is_ok();
                if ok {
                    model.entry((f, mini, rem)).or_default().push(i as u64);
                }
                ok
            };
            // The back candidates of front 1 are 0 and 2. Inserting 10 more than the slots splits
            // the overflowed entries across the two buckets.
            for i in 0..cap + 10 {
                assert!(put(&mut m, 1, i));
            }
            // The back candidates of front 0 are 0 and 1. It shares bucket 0 with front 1, but the
            // back move shifts front 1's entries to bucket 2, so front 0 can use both back buckets.
            let mut accepted = 0;
            while put(&mut m, 0, 1000 + accepted) {
                accepted += 1;
                assert!(
                    accepted <= cap + 2 * back_cap,
                    "{config:?}: front 0 got more than it owns"
                );
            }
            assert_eq!(accepted, cap + 2 * back_cap, "{config:?}");
            for (&(f, mini, rem), vals) in &model {
                let mut expected = vals.clone();
                expected.sort_unstable();
                assert_eq!(
                    values(&mut m, key(f, mini, rem)),
                    expected,
                    "{config:?} {f} {mini} {rem}"
                );
            }
        }
    }

    /// Compares the results of random inserts and erases with a model.
    fn check_random_workload<C: Cpu>(config: Config, cpu: C) {
        let mut map = map_with(config, cpu);
        // (bucket, mini, remainder) -> (representative key, value list). The key is exact, so the
        // value that identifies a slot is the key itself.
        let mut model: BTreeMap<(usize, usize, u64), (u64, Vec<u64>)> = BTreeMap::new();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for i in 0..400u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = state >> 33;
            // Narrow the front buckets to 4 to create many cases that overflow into back.
            let k = key(bits % 4, (bits >> 2) % 64, (bits >> 8) % 256);
            if map.insert(k, i).is_ok() {
                model
                    .entry(map.geom.split(k))
                    .or_insert_with(|| (k, Vec::new()))
                    .1
                    .push(i);
            }
        }
        for (rep, vals) in model.values() {
            assert_eq!(values(&mut map, *rep), *vals);
        }

        // Erase all values of some keys. Promotion happens when erasing, so also check the
        // remaining values.
        let fingerprints: Vec<_> = model.keys().copied().step_by(5).collect();
        for fp in fingerprints {
            let (rep, _) = model.remove(&fp).unwrap();
            let mut cursor = map.get_mut(rep).unwrap();
            while take_next(&mut cursor).is_some() {}
            assert!(values(&mut map, rep).is_empty());
            for (rep, vals) in model.values() {
                assert_eq!(values(&mut map, *rep), *vals);
            }
        }
    }

    #[test]
    fn random_workload_matches_model() {
        for config in configs(6, 20, 16) {
            check_random_workload(config, simd());
        }
    }

    #[test]
    fn random_workload_matches_model_on_scalar_path() {
        for config in configs(6, 20, 16) {
            check_random_workload(config, Scalar);
        }
    }

    /// The fastrange split is exact (`join` recovers the key), preserves key order, and when the
    /// front count is a power of two it is the same as the layout that uses the top key bits as the
    /// front and the next 6 bits as the mini.
    #[test]
    fn fastrange_split_is_exact_ordered_and_matches_power_of_two_layout() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        for fronts in [8usize, 9, 13, 63, 64, 65, 100, 1000, 1023, 1024, 1025, 4097] {
            let log = fronts.ilog2();
            for key_bits in [log + 7, log + 6 + 9, 40, 64] {
                let geom = Geometry::new(fronts, key_bits, 16).unwrap();
                let mask = u64::MAX >> (64 - key_bits);
                let mut keys: Vec<u64> = (0..2000).map(|_| next() & mask).collect();
                keys.extend([0, 1, mask - 1, mask]);
                keys.sort_unstable();
                let mut last_front = 0;
                for &key in &keys {
                    let (front, mini, rem) = geom.split(key);
                    assert!(front < fronts && mini < MINI && rem >> geom.rem_bits == 0);
                    assert_eq!(
                        geom.join(front, mini, rem),
                        key,
                        "{fronts} {key_bits} {key:#x}"
                    );
                    assert!(front >= last_front, "fronts must follow key order");
                    last_front = front;
                    if fronts.is_power_of_two() {
                        let rem_bits = geom.rem_bits as u32;
                        assert_eq!(front as u64, key >> (rem_bits + 6));
                        assert_eq!(mini as u64, (key >> rem_bits) & 63);
                    }
                }
            }
        }
    }

    /// On a map whose front count is not a power of two, compares the results of random inserts and
    /// erases with a model, and walks every front with `for_each_in_front` to check that every
    /// entry of the model appears exactly once. Narrow to a few fronts so that entries overflow
    /// into back and stash.
    #[test]
    fn non_power_of_two_fronts_match_model_and_enumerate() {
        for fronts in [9usize, 13, 37, 100] {
            for stash in [None, Some(StashConfig::DEFAULT)] {
                let key_bits = 30;
                let config = Config {
                    fronts,
                    key_bits,
                    value_bits: 13,
                    stash,
                };
                let what = format!("fronts {fronts} stash {stash:?}");
                let mut map = new_map(config).unwrap();
                let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
                let mut state = 0x0dd_ba11 ^ fronts as u64;
                let mut next = || {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    state >> 11
                };
                // Concentrate keys in a few of the first fronts so they use back and stash too.
                let span = (1u64 << key_bits) / fronts as u64 * 3;
                for i in 0..3000u64 {
                    let key = next() % span;
                    let value = i & 0x1fff;
                    if map.insert(key, value).is_ok() {
                        model.entry(key).or_default().push(value);
                    }
                    if i % 4 == 0 && !model.is_empty() {
                        let k = *model.keys().nth(next() as usize % model.len()).unwrap();
                        let mut cursor = map.get_mut(k).unwrap();
                        let taken = take_next(&mut cursor)
                            .unwrap_or_else(|| panic!("{what}: key {k:#x} lost"));
                        let vals = model.get_mut(&k).unwrap();
                        let at = vals.iter().position(|&x| x == taken).unwrap();
                        vals.swap_remove(at);
                        if vals.is_empty() {
                            model.remove(&k);
                        }
                    }
                }
                let mut enumerated: Vec<(u64, u64)> = Vec::new();
                for f in 0..fronts {
                    map.for_each_in_front(f, |key, value| {
                        assert_eq!(
                            map.front_of(key),
                            f,
                            "{what}: key {key:#x} listed under front {f}"
                        );
                        enumerated.push((key, value));
                    });
                }
                enumerated.sort_unstable();
                let mut expected: Vec<(u64, u64)> = model
                    .iter()
                    .flat_map(|(&k, vals)| vals.iter().map(move |&v| (k, v)))
                    .collect();
                expected.sort_unstable();
                assert_eq!(enumerated, expected, "{what}");
                if stash.is_some() {
                    assert!(
                        map.stash_len() > 0,
                        "{what}: the workload never reached the stash"
                    );
                }
            }
        }
    }

    /// `insert_front_batch` gives the same result as inserting one at a time, and on failure does
    /// not change the map. Insert batches of different sizes into an empty front, a partly full
    /// front, and a full front. A batch larger than the front overflows into back and stash.
    /// Cover a remainder under 8 bits (header only), 8 bits or more (suffix), and a record over 56
    /// bits (64-bit value).
    #[test]
    fn front_batches_match_one_by_one_and_fail_atomically() {
        let snapshot = |map: &TestMap| {
            let mut all = Vec::new();
            for f in 0..map.fronts() {
                map.for_each_in_front(f, |key, value| all.push((key, value)));
            }
            all.sort_unstable();
            all
        };
        for (key_bits, value_bits) in [(13u32, 13u32), (24, 13), (40, 64), (30, 0)] {
            for fronts in [9usize, 16] {
                for stash in [None, Some(StashConfig::DEFAULT)] {
                    let config = Config {
                        fronts,
                        key_bits,
                        value_bits,
                        stash,
                    };
                    let what = format!("K{key_bits} V{value_bits} fronts {fronts} stash {stash:?}");
                    let mut map = new_map(config).unwrap();
                    let value_mask = u64::MAX.unbounded_shr(64 - value_bits);
                    let mut state =
                        0x0ba7_c4e5_u64 ^ u64::from(key_bits * 131 + value_bits) ^ fronts as u64;
                    let mut next = || {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        state >> 11
                    };
                    let mut model: Vec<(u64, u64)> = Vec::new();
                    // Pre-fill the first two fronts, so one starts partly full and one starts full.
                    let key_in = |map: &TestMap, f: usize, r: u64| {
                        let lo = map.first_key_of(f) as u64;
                        let hi = map.first_key_of(f + 1) as u64;
                        lo + r % (hi - lo)
                    };
                    for (f, count) in [(0usize, 20usize), (1, 70)] {
                        for _ in 0..count {
                            let (key, value) = (key_in(&map, f, next()), next() & value_mask);
                            if map.insert(key, value).is_ok() {
                                model.push((key, value));
                            }
                        }
                    }
                    let mut failures = 0;
                    for round in 0..3 {
                        for f in 0..fronts {
                            let size = [0usize, 5, 30, 49, 64, 120, 400][(f + round) % 7];
                            let mut batch: Vec<(u64, u64)> = (0..size)
                                .map(|_| (key_in(&map, f, next()), next() & value_mask))
                                .collect();
                            let wanted = batch.clone();
                            let before = snapshot(&map);
                            match map.insert_front_batch(f, &mut batch) {
                                Ok(()) => model.extend_from_slice(&wanted),
                                Err(InsertError::Full) => {
                                    failures += 1;
                                    assert_eq!(
                                        snapshot(&map),
                                        before,
                                        "{what}: failed batch changed the map"
                                    );
                                }
                                Err(e) => panic!("{what}: {e}"),
                            }
                        }
                    }
                    model.sort_unstable();
                    assert_eq!(snapshot(&map), model, "{what}: enumeration");
                    assert_eq!(map.len(), model.len(), "{what}: len");
                    // The lookup path (`get`) also reads a front written all at once.
                    let mut i = 0;
                    while i < model.len() {
                        let key = model[i].0;
                        let mut expected = Vec::new();
                        while i < model.len() && model[i].0 == key {
                            expected.push(model[i].1);
                            i += 1;
                        }
                        assert_eq!(read_values(&map, key), expected, "{what}: get({key:#x})");
                    }
                    assert!(failures > 0, "{what}: no batch overflowed the map");
                }
            }
        }
    }

    /// With remainders that are not a multiple of 8 (1 to 7 bits that use only the header field, 9
    /// bits or more that use a suffix) and value widths that are not on byte boundaries,
    /// compares the results of random inserts and erases with a model. Narrow the low 2 bits of the
    /// remainder to 4 values, to create many keys with the same header field but different record
    /// suffix (9 bits or more) and many cases of the same field several times in one range (under 8
    /// bits).
    #[test]
    fn every_remainder_width_matches_model() {
        const VALUE_BITS: u32 = 13;
        for rem_bits in (1u32..=13).chain([16, 21, 24, 47]) {
            for config in configs(3, 3 + 6 + rem_bits, VALUE_BITS) {
                let what = format!("R{rem_bits} {config:?}");
                let mut map = new_map(config).unwrap();
                let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
                let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(rem_bits);
                let mut next = || {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    state >> 11
                };
                let rem_mask = (1u64 << rem_bits) - 1;
                for i in 0..1200u64 {
                    let bits = next();
                    // The low byte takes 4 values, and the upper remainder bits and the mini are
                    // random. The mini is narrowed to 8 values to make ranges long.
                    let rem = ((bits >> 9) & !0xff | (bits & 3)) & rem_mask;
                    let k =
                        ((bits >> 2) % 8) << (6 + rem_bits) | ((bits >> 5) % 8) << rem_bits | rem;
                    let val = i & 0x1fff;
                    if map.insert(k, val).is_ok() {
                        model.entry(k).or_default().push(val);
                    }
                    // Occasionally erase one value of a random key. Promotion happens when erasing.
                    if i % 3 == 0 && !model.is_empty() {
                        let pick = (next() as usize) % model.len();
                        let k = *model.keys().nth(pick).unwrap();
                        let mut cursor = map.get_mut(k).unwrap();
                        let taken = take_next(&mut cursor)
                            .unwrap_or_else(|| panic!("{what}: key {k:#x} lost"));
                        let vals = model.get_mut(&k).unwrap();
                        let at = vals
                            .iter()
                            .position(|&x| x == taken)
                            .unwrap_or_else(|| panic!("{what}: removed a value not in the model"));
                        vals.swap_remove(at);
                        if vals.is_empty() {
                            model.remove(&k);
                        }
                    }
                }
                assert!(model.len() > 60, "{what}: too few keys inserted");
                for (&k, vals) in &model {
                    let mut expected = vals.clone();
                    expected.sort_unstable();
                    assert_eq!(values(&mut map, k), expected, "{what}: key {k:#x}");
                    // A key that differs only in the highest remainder bit must be found
                    // separately. With 9 bits or more, that bit is in the suffix.
                    let other = k ^ (1u64 << (rem_bits - 1));
                    if !model.contains_key(&other) {
                        assert!(values(&mut map, other).is_empty(), "{what}: {other:#x}");
                    }
                }
            }
        }
    }

    /// `copy_bits` gives the same result as moving bits one at a time even on overlapping ranges
    /// (read everything first, then write). Often create ranges that reach the buffer end with
    /// short buffers, and mix widths near multiples of 64 bits and close overlaps in both
    /// directions.
    #[test]
    fn copy_bits_matches_bitwise_move() {
        let mut state = 0x5eed_c0de_1234_9876u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as usize
        };
        for trial in 0..20_000 {
            let bytes = if trial % 8 == 0 {
                1 + next() % 200
            } else {
                1 + next() % 40
            };
            let total = 8 * bytes;
            let mut data: Vec<u8> = (0..bytes).map(|_| next() as u8).collect();
            let width = match trial % 4 {
                0 => next() % 64,
                1 => (64 * (next() % 4) + next() % 7).saturating_sub(3),
                2 => next() % (total + 1),
                _ => total - next() % 9,
            }
            .min(total);
            let span = total - width + 1;
            let (mut from, mut to) = (next() % span, next() % span);
            match trial % 3 {
                // The destination is within 80 bits before or after the source.
                0 => to = (from + next() % 161).saturating_sub(80).min(span - 1),
                // The source or destination ends at the buffer end.
                1 if trial % 2 == 0 => from = span - 1,
                1 => to = span - 1,
                _ => {}
            }
            let bit = |d: &[u8], i: usize| (d[i / 8] >> (i % 8)) & 1;
            let src: Vec<u8> = (0..width).map(|i| bit(&data, from + i)).collect();
            let mut expected = data.clone();
            for (i, &b) in src.iter().enumerate() {
                let at = to + i;
                expected[at / 8] = (expected[at / 8] & !(1 << (at % 8))) | (b << (at % 8));
            }
            copy_bits(&mut data, from, to, width);
            assert!(
                data == expected,
                "trial {trial}: from {from} to {to} width {width}"
            );
        }
    }

    /// The SWAR field comparison matches comparing fields one at a time.
    #[test]
    fn equal_fields_matches_scalar() {
        let mut state = 0x0bad_5eed_1234_5678u64;
        for width in 1..8usize {
            let lows = field_lows(width);
            for _ in 0..3000 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let n = 1 + (state >> 58) as usize % (57 / width);
                // Narrow the values so the same field appears often.
                let word = state & state.rotate_left(17) & ((1u64 << (n * width)) - 1);
                let value = (state >> 7) & ((1 << width) - 1);
                let mut expected = 0u64;
                for i in 0..n {
                    if (word >> (i * width)) & ((1 << width) - 1) == value {
                        expected |= 1 << (i * width + width - 1);
                    }
                }
                assert_eq!(
                    equal_fields(word, value, width, n, lows),
                    expected,
                    "width {width} n {n} word {word:#x} value {value}"
                );
            }
        }
    }

    /// A wide value that is not on a byte boundary, like a 64-bit value after a suffix, is also
    /// read as is.
    #[test]
    fn unaligned_wide_values_round_trip() {
        for config in configs(3, 3 + 6 + 13, 64) {
            let mut map = new_map(config).unwrap();
            let value = |i: u64| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1 << 63;
            let keys: Vec<u64> = (0..300u64).map(|i| (i * 2654435761) % (1 << 22)).collect();
            for (i, &k) in keys.iter().enumerate() {
                map.insert(k, value(i as u64)).unwrap();
            }
            for (i, &k) in keys.iter().enumerate() {
                assert!(
                    values(&mut map, k).contains(&value(i as u64)),
                    "{config:?} key {k:#x}"
                );
            }
        }
    }

    /// A map with key width 20 (front 6 bits, remainder 8 bits), 16-bit values, and stash `stash`.
    fn stash_map<C: Cpu>(cpu: C, stash: StashConfig) -> RawMap<C> {
        let config = Config {
            stash: Some(stash),
            ..cfg(6, 20, 16)
        };
        RawMap::new(config, cpu).unwrap()
    }

    /// Values read with the read-only `get`. They must match `values`, which reads with the cursor.
    fn read_values<C: Cpu>(map: &RawMap<C>, key: u64) -> Vec<u64> {
        let mut out: Vec<u64> = map.get(key).unwrap().collect();
        out.sort_unstable();
        out
    }

    /// Configuration of one stash random job. Keys are concentrated in only 4 front buckets of
    /// `fronts`, so they overflow into the stash.
    #[derive(Clone, Copy)]
    struct StashCase {
        front_bits: u32,
        rem_bits: u32,
        value_bits: u32,
        fronts: [u64; 4],
        stash: StashConfig,
        seed: u64,
    }

    /// Compares a mix of inserts and cursor erases with a model.
    ///
    /// Erasing scans the key's values with a cursor and erases every other one. So the scan
    /// continues through erasing at any stage, front, back, or stash, and erasing in the front
    /// promotes from back or stash. In debug builds, the invariants including the stash are checked
    /// on every insert and erase. On `Full`, check that both the BCMM buffer and the RSQF contents
    /// are unchanged.
    fn check_stash_workload<C: Cpu>(cpu: C, case: StashCase) {
        let StashCase {
            front_bits,
            rem_bits,
            value_bits,
            fronts,
            stash,
            seed,
        } = case;
        let config = Config {
            fronts: 1 << front_bits,
            key_bits: front_bits + 6 + rem_bits,
            value_bits,
            stash: Some(stash),
        };
        let mut map = RawMap::new(config, cpu).unwrap();
        let value_mask = u64::MAX >> (64 - value_bits.max(1));
        let value_mask = if value_bits == 0 { 0 } else { value_mask };
        let rem_mask = u64::MAX >> (64 - rem_bits);
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut state = seed;
        let mut max_stash = 0;
        let mut fulls = 0;
        let check = |map: &mut RawMap<C>, model: &BTreeMap<u64, Vec<u64>>| {
            for (&k, vals) in model {
                let mut want = vals.clone();
                want.sort_unstable();
                assert_eq!(values(map, k), want, "cursor values of {k:#x}");
                assert_eq!(read_values(map, k), want, "read values of {k:#x}");
            }
        };
        for step in 0..4000u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = state >> 20;
            // Narrow the low remainder bits to 8 values so many values pile up under the same key,
            // and occasionally set the top bit too.
            let rem = (((bits >> 8) % 8) | (((bits >> 11) & 1) << (rem_bits - 1))) & rem_mask;
            let f = fronts[(bits % 4) as usize];
            let k = (f << (rem_bits + 6)) | ((bits >> 2) % 64) << rem_bits | rem;
            // The first half mostly inserts to fill up to the stash, and the second half mixes
            // inserts and erases.
            let insert_percent = if step < 2000 { 90 } else { 60 };
            if (bits >> 12) % 100 < insert_percent || model.is_empty() {
                let value = state.rotate_left(17) & value_mask;
                let snapshot =
                    |map: &RawMap<C>| (map.buf.clone(), map.stash.as_ref().map(|s| s.rsqf.state()));
                let before = snapshot(&map);
                match map.insert(k, value) {
                    Ok(()) => model.entry(k).or_default().push(value),
                    Err(InsertError::Full) => {
                        fulls += 1;
                        assert!(snapshot(&map) == before, "Full changed the map");
                    }
                    Err(e) => panic!("unexpected error {e}"),
                }
            } else {
                let at = (bits >> 14) as usize % model.len();
                let k = *model.keys().nth(at).unwrap();
                let mut cursor = map.get_mut(k).unwrap();
                let mut removed = Vec::new();
                while let Some(value) = take_next(&mut cursor) {
                    removed.push(value);
                    cursor.next();
                }
                let vals = model.get_mut(&k).unwrap();
                for r in removed {
                    let pos = vals
                        .iter()
                        .position(|&x| x == r)
                        .expect("removed value was stored");
                    vals.swap_remove(pos);
                }
                if vals.is_empty() {
                    model.remove(&k);
                }
            }
            max_stash = max_stash.max(map.stash_len());
            if step % 97 == 0 {
                check(&mut map, &model);
            }
        }
        check(&mut map, &model);
        assert!(max_stash > 0, "the workload never reached the stash");
        // About 2800 entries are inserted, so only a stash much smaller than that fills completely.
        let (shared_bits, quotient_mini_bits) = split_stash_bits(stash.mini_bits);
        let quotients = ((1usize << front_bits) >> shared_bits) << quotient_mini_bits;
        if quotients * (stash.load_permille as usize) / 1000 < 1000 {
            assert!(fulls > 0, "the workload never filled the stash");
        }
    }

    #[test]
    fn stash_workload_matches_model() {
        let base = StashCase {
            front_bits: 6,
            rem_bits: 8,
            value_bits: 16,
            fronts: [0, 1, 2, 3],
            stash: StashConfig::DEFAULT,
            seed: 1,
        };
        let stash = |mini_bits| StashConfig {
            mini_bits,
            load_permille: 900,
        };
        // High front indices use several RSQF blocks and the end-side spare slots.
        let spread = [0, 21, 42, 63];
        let cases = [
            base,
            StashCase {
                fronts: spread,
                seed: 3,
                ..base
            },
            StashCase {
                fronts: spread,
                stash: stash(0),
                seed: 4,
                ..base
            },
            StashCase {
                fronts: spread,
                stash: stash(3),
                seed: 5,
                ..base
            },
            StashCase {
                fronts: spread,
                stash: stash(6),
                seed: 6,
                ..base
            },
            // Neighboring fronts share a quotient. Entries of fronts 0 and 1, and 2 and 3, mix in
            // the same run.
            StashCase {
                stash: stash(-1),
                seed: 11,
                ..base
            },
            StashCase {
                stash: stash(-3),
                seed: 12,
                ..base
            },
            StashCase {
                fronts: spread,
                stash: stash(-2),
                seed: 13,
                ..base
            },
            // Narrow remainders (64 slots, SWAR fields) and 0-bit values.
            StashCase {
                rem_bits: 3,
                value_bits: 0,
                fronts: [5, 6, 7, 60],
                seed: 7,
                ..base
            },
            // A 1-bit remainder, 64-bit values, and the whole mini in the quotient.
            StashCase {
                rem_bits: 1,
                value_bits: 64,
                stash: stash(6),
                seed: 8,
                ..base
            },
            // 64-bit key: the remainder is 55 bits, so the RSQF remainder of a stash with 0 mini
            // bits is 61 bits.
            StashCase {
                front_bits: 3,
                rem_bits: 55,
                value_bits: 64,
                fronts: [0, 1, 6, 7],
                stash: StashConfig {
                    mini_bits: 0,
                    load_permille: 950,
                },
                seed: 9,
            },
        ];
        for case in cases {
            check_stash_workload(simd(), case);
        }
        check_stash_workload(Scalar, StashCase { seed: 10, ..base });
    }

    #[test]
    fn one_key_spans_front_back_and_stash() {
        let mut map = stash_map(simd(), StashConfig::DEFAULT);
        let k = key(5, 9, 0x42);
        for i in 0..150 {
            map.insert(k, i).unwrap();
        }
        assert!(map.stash_len() > 0);
        assert_eq!(values(&mut map, k), (0..150).collect::<Vec<_>>());
        // Change the value of every slot. Stash slots are changed by `Entry::set` too.
        let mut cursor = map.get_mut(k).unwrap();
        while let Some(mut entry) = cursor.next() {
            entry.set(entry.get() + 1000).unwrap();
        }
        assert_eq!(read_values(&map, k), (1000..1150).collect::<Vec<_>>());
        // Erasing everything empties the stash too, and other keys are unchanged.
        map.insert(key(6, 0, 1), 7).unwrap();
        let mut cursor = map.get_mut(k).unwrap();
        while take_next(&mut cursor).is_some() {}
        assert!(values(&mut map, k).is_empty());
        assert_eq!(map.stash_len(), 0);
        assert_eq!(values(&mut map, key(6, 0, 1)), [7]);
    }

    /// Every entry as sorted `(key, value)` pairs, to compare the map as a multiset.
    fn entries<C: Cpu>(map: &RawMap<C>) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        map.for_each(|key, value| out.push((key, value)));
        out.sort_unstable();
        out
    }

    /// Where a reservation went: the front, a back bucket, or the stash.
    fn tier_of(loc: Loc) -> &'static str {
        match loc {
            Loc::Bcmm(Tier::Front, ..) => "front",
            Loc::Bcmm(Tier::Back, ..) => "back",
            Loc::Stash(_) => "stash",
        }
    }

    /// Reserves a slot for `key` twice from the same state. The first reservation is dropped,
    /// which must restore the entries; the second is committed with `value`, which must add
    /// exactly `(key, value)`. Returns where both reservations went.
    fn reserve_drop_then_commit<C: Cpu>(map: &mut RawMap<C>, key: u64, value: u64) -> &'static str {
        let before = entries(map);
        let len = map.len();
        let dropped = tier_of(map.reserve(key).unwrap().loc);
        assert_eq!(
            entries(map),
            before,
            "a dropped reservation restores the entries"
        );
        assert_eq!(map.len(), len);

        let reserved = map.reserve(key).unwrap();
        let committed = tier_of(reserved.loc);
        reserved.commit(value).unwrap();
        let mut expected = before;
        expected.push((key, value));
        expected.sort_unstable();
        assert_eq!(entries(map), expected, "commit adds exactly the new entry");
        assert_eq!(map.len(), len + 1);
        assert_eq!(
            dropped, committed,
            "the same state reserves the same kind of slot"
        );
        committed
    }

    /// A reservation is written or rolled back correctly on every insert path: front, back,
    /// front with an eviction to back, stash, and front with an eviction to the stash.
    #[test]
    fn reservations_commit_and_roll_back_on_every_insert_path() {
        for config in configs(6, 20, 16) {
            let config = Config {
                stash: Some(StashConfig::DEFAULT),
                ..config
            };
            let mut map = map_with(config, simd());
            let f = 5;
            assert_eq!(
                reserve_drop_then_commit(&mut map, key(f, 10, 0), 1),
                "front"
            );
            // Fill the front with mini 10, so its largest mini is 10.
            for rem in 1..map.geom.front_cap as u64 {
                map.insert(key(f, 10, rem), 2).unwrap();
            }
            // A mini at least the front's largest goes to back; a smaller one evicts a mini-10
            // slot to back and takes its place.
            assert_eq!(reserve_drop_then_commit(&mut map, key(f, 20, 0), 3), "back");
            assert_eq!(reserve_drop_then_commit(&mut map, key(f, 3, 0), 4), "front");
            // Fill both back buckets; the insert that finds them full goes to the stash.
            let mut rem = 0;
            while map.stash_len() == 0 {
                map.insert(key(f, 40, rem), 5).unwrap();
                rem += 1;
            }
            assert_eq!(
                reserve_drop_then_commit(&mut map, key(f, 50, 0), 6),
                "stash"
            );
            assert_eq!(reserve_drop_then_commit(&mut map, key(f, 2, 0), 7), "front");
            assert_eq!(
                map.stash_len(),
                3,
                "{config:?}: the stash took one entry per stash case"
            );
        }
    }

    /// A reservation that a full map cannot take changes nothing; one committed with a value that
    /// is too wide is rolled back.
    #[test]
    fn reserve_fails_without_changes_and_a_bad_commit_rolls_back() {
        let mut map = map();
        let accepted = (0..200u64)
            .filter(|&i| map.insert(key(0, i % 64, i % 256), i).is_ok())
            .count();
        let before = (map.buf.clone(), map.len());
        assert!(matches!(
            map.reserve(key(0, 63, 255)),
            Err(InsertError::Full)
        ));
        assert_eq!((map.buf.clone(), map.len()), before, "Full changed the map");
        assert_eq!(map.len(), accepted);

        let k = key(1, 0, 1);
        let entries_before = entries(&map);
        let reserved = map.reserve(k).unwrap();
        assert_eq!(
            reserved.commit(1 << 16),
            Err(ValueOutOfRange { value_bits: 16 })
        );
        assert_eq!(entries(&map), entries_before);
        assert_eq!(map.len(), accepted);
    }

    /// Starting from a stash where neighboring fronts share a quotient and growing it all the way
    /// with `grow_stash`, every entry and lookup result stays the same at each step.
    #[test]
    fn grow_stash_from_shared_quotients_keeps_entries() {
        let mut map = new_map(Config {
            stash: Some(StashConfig {
                mini_bits: MIN_STASH_MINI_BITS,
                load_permille: 950,
            }),
            ..cfg(6, 20, 16)
        })
        .unwrap();
        // Insert concentrated in fronts 0 to 3 to fill back and stash.
        let mut state = 0x1234_5678_9abc_def0u64;
        for i in 0..2_000u64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let k = key((state >> 62) & 3, (state >> 50) & 63, (state >> 40) & 0xff);
            let _ = map.insert(k, i);
        }
        assert!(map.stash_len() > 0);
        let snapshot = |map: &TestMap| {
            let mut all = Vec::new();
            map.for_each(|k, v| all.push((k, v)));
            all.sort_unstable();
            all
        };
        let before = snapshot(&map);
        let mut steps = 0;
        while map.grow_stash(|_| true).is_some() {
            steps += 1;
            assert_eq!(snapshot(&map), before, "after {steps} stash growths");
            for &(k, _) in before.iter().step_by(37) {
                let want: Vec<u64> = before.iter().filter(|e| e.0 == k).map(|e| e.1).collect();
                assert_eq!(
                    read_values(&map, k),
                    want,
                    "get after {steps} stash growths"
                );
            }
        }
        assert_eq!(steps, (6 - MIN_STASH_MINI_BITS) as usize);
    }

    /// If the front count is not a multiple of the sharing unit, the last quotient is used by only
    /// some fronts. With 64-bit keys (RSQF remainder 64 bits) and 0-bit and 64-bit values,
    /// inserting and erasing keys concentrated in that quotient and growing the stash still matches
    /// the model.
    #[test]
    fn partly_shared_last_quotient_matches_model() {
        for (fronts, value_bits) in [(13usize, 64u32), (11, 0), (9, 64)] {
            let mut map = new_map(Config {
                fronts,
                key_bits: 64,
                value_bits,
                stash: Some(StashConfig {
                    mini_bits: MIN_STASH_MINI_BITS,
                    load_permille: 950,
                }),
            })
            .unwrap();
            let vmask = if value_bits == 0 { 0 } else { u64::MAX };
            let mut model: Vec<(u64, u64)> = Vec::new();
            let mut state = 0x0dd_ba11_cafe_f00du64 ^ fronts as u64;
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                state
            };
            for step in 0..6_000u64 {
                // Concentrate at the upper end of the key space (the last two or three fronts) and
                // often rewrite the same key.
                let key = u64::MAX - (next() >> 54);
                let value = next() & vmask;
                match map.insert(key, value) {
                    Ok(()) => model.push((key, value)),
                    Err(InsertError::Full) => {
                        map.grow_stash(|_| true);
                    }
                    Err(e) => panic!("{e}"),
                }
                if step % 3 == 2 && !model.is_empty() {
                    let at = (next() as usize) % model.len();
                    let (key, value) = model.swap_remove(at);
                    assert!(map.remove_value(key, value), "remove {key:#x}");
                }
            }
            assert!(map.stash_len() > 0, "{fronts} fronts never used the stash");
            let mut all = Vec::new();
            map.for_each(|k, v| all.push((k, v)));
            all.sort_unstable();
            model.sort_unstable();
            assert_eq!(all, model, "{fronts} fronts");
        }
    }

    #[test]
    fn stash_sizing_matches_the_allocation() {
        for mini_bits in MIN_STASH_MINI_BITS..=6 {
            for value_bits in [0, 13, 64] {
                let config = Config {
                    fronts: 1 << 7,
                    key_bits: 7 + 6 + 11,
                    value_bits,
                    stash: Some(StashConfig {
                        mini_bits,
                        load_permille: 950,
                    }),
                };
                let map = RawMap::new(config, Scalar).unwrap();
                let sizing = sizing_of(config).unwrap();
                assert_eq!(sizing.bytes, map.heap_bytes());
                let without = sizing_of(Config {
                    stash: None,
                    ..config
                })
                .unwrap();
                let quotients = if mini_bits < 0 {
                    128usize >> -mini_bits
                } else {
                    128usize << mini_bits
                };
                let stash_slots = (0.95 * quotients as f64) as usize;
                assert_eq!(sizing.slots, without.slots + stash_slots);
            }
        }
        let bad = |mini_bits, load_permille| Config {
            fronts: 1 << 6,
            key_bits: 20,
            value_bits: 16,
            stash: Some(StashConfig {
                mini_bits,
                load_permille,
            }),
        };
        for (mini_bits, load_permille) in
            [(7, 950), (MIN_STASH_MINI_BITS - 1, 950), (1, 0), (1, 1001)]
        {
            assert_eq!(
                RawMap::new(bad(mini_bits, load_permille), Scalar).err(),
                Some(ConfigError::Stash {
                    mini_bits,
                    load_permille
                })
            );
        }
    }
}
