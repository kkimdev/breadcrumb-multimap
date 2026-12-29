//! Public multimap API.
//!
//! Keys and values are user types whose bit representation is defined by `BitRepr`. The crate does
//! not implement `BitRepr` for any type, so how many bits a key or value occupies is always visible
//! in user code.
//!
//! Key and value widths are set at run time through `Config`. The map calls `to_bits` and
//! `from_bits` automatically in `insert`, `get_all`, `remove_one`, and `replace_one`, so callers
//! never handle bits directly.

use std::marker::PhantomData;

use crate::arch::{Cpu, Scalar, Simd};
use crate::full_risk::OverflowModel;
use crate::raw;
use crate::raw::{InsertError, RawMap, StashConfig};

/// Core for each CPU path, chosen once at map construction by detecting CPU features. (internal)
///
/// Each public operation branches once on entry; lookups and inserts inside it use code
/// monomorphized for the chosen path, so bit selection and byte search never re-check CPU features
/// per call.
enum Engine {
    Simd(RawMap<Simd>),
    Scalar(RawMap<Scalar>),
}

/// Value scan returned by `Engine`. Variants mirror `Engine`. (internal)
enum EngineValues<'a> {
    Simd(raw::Values<'a, Simd>),
    Scalar(raw::Values<'a, Scalar>),
}

/// Applies the same expression to both variants of `Engine` or `EngineValues`. The expression is
/// monomorphized per variant.
macro_rules! dispatch {
    ($kind:ident, $value:expr, $raw:ident => $body:expr) => {
        match $value {
            $kind::Simd($raw) => $body,
            $kind::Scalar($raw) => $body,
        }
    };
}

impl Engine {
    /// Builds the core from `config` on the fastest path this CPU supports.
    fn new(config: raw::Config) -> Self {
        Self::with_cpu(config, Simd::detect())
    }

    /// Builds the core from `config` on `cpu`, or the scalar path if `None`.
    fn with_cpu(config: raw::Config, cpu: Option<Simd>) -> Self {
        const VALID: &str = "resolve returns a valid configuration";
        match cpu {
            Some(cpu) => Engine::Simd(RawMap::new(config, cpu).expect(VALID)),
            None => Engine::Scalar(RawMap::new(config, Scalar).expect(VALID)),
        }
    }
}

/// Upper bound on key width and value width. Keys and values follow the same rule.
const MAX_BITS: u32 = 64;
/// Number of key bits taken by the mini-bucket index.
const MINI_BITS: u32 = 6;
/// Lower bound on the number of front bucket index bits. One back group needs 8 front buckets.
const MIN_FRONT_BITS: u32 = 3;
/// Lower bound on the key bits stored per slot (remainder). The remainder is chosen in 1-bit steps.
/// A bucket can receive `2^(6 + remainder)` distinct keys. The slot count grows as the remainder
/// narrows but never exceeds 64. Even with a 1-bit remainder there are 128 distinct keys against 64
/// slots, so a bucket can be filled even by data with one value per key. A remainder of 0 is
/// rejected because 64 keys would have to fill 64 slots.
const MIN_REMAINDER_BITS: u32 = 1;
/// Lower bound on key width: 3 front bits + 6 mini bits + 1 remainder bit.
const MIN_KEY_BITS: u32 = MIN_FRONT_BITS + MINI_BITS + MIN_REMAINDER_BITS;

/// Bit representation of a type used as a key or value. (public)
///
/// The map passes `Config::key_bits` as `num_bits` for keys and `Config::value_bits` for values.
/// The representation is a `u64`, and `num_bits` is at most 64. The `to_bits` result must fit in
/// `num_bits` bits. If it overflows, the map returns `Error::KeyTooWide` or `Error::ValueTooWide`;
/// it never truncates silently. `from_bits(x.to_bits(n), n)` must equal `x`. Debug builds check
/// this round trip on every value read.
///
/// Key bits must be spread evenly across all `num_bits` bits. The map selects the front bucket from
/// the **high** bits of the key. Passing an integer narrower than `num_bits` as-is leaves the high
/// bits always 0, so only some buckets are used and `Error::Full` occurs far below capacity. For a
/// fingerprint taken from a hash, use the high `num_bits` bits of a 64-bit hash.
///
/// ```
/// # use breadcrumb_multimap::BitRepr;
/// /// Uses the high `num_bits` bits of a 64-bit hash as the key.
/// struct Fingerprint(u64);
///
/// impl BitRepr for Fingerprint {
///     fn to_bits(&self, num_bits: u32) -> u64 {
///         self.0 >> (64 - num_bits)
///     }
///     fn from_bits(bits: u64, num_bits: u32) -> Self {
///         Fingerprint(bits << (64 - num_bits))
///     }
/// }
/// ```
pub trait BitRepr: Sized {
    /// Converts to an integer that fits in `num_bits` bits.
    fn to_bits(&self, num_bits: u32) -> u64;
    /// Inverse of `to_bits`. `bits` only holds values that fit in `num_bits` bits.
    fn from_bits(bits: u64, num_bits: u32) -> Self;
}

/// Map configuration. (public)
///
/// Construct it with `Config::new`, since fields may be added later.
///
/// A key is split as `[front bucket index][6 mini bits][remainder]`. The front bucket count (any
/// integer) and the remainder bit count are determined by key width and memory, and the remainder
/// is chosen in 1-bit steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    /// Key width in bits, from 10 to 64.
    pub key_bits: u32,
    /// Value width in bits, from 0 to 64. Values are stored with exactly this many bits, so no
    /// value wastes space.
    pub value_bits: u32,
    /// Memory the map may use, in bytes. The actual size is at most this value; check it with
    /// `Config::capacity`.
    pub memory_bytes: usize,
}

impl Config {
    /// Builds a configuration from key width, value width, and memory size.
    ///
    /// The map stores keys in exactly `key_bits` bits and fills `memory_bytes` completely at that
    /// key width. Filling completely means the map is at most `memory_bytes` and adding one more
    /// front bucket would exceed it. The front bucket count is any integer, so it uses at least 99%
    /// of the budget. If the key is too narrow to have enough front buckets to fill the memory,
    /// `BreadcrumbMultimap::new` returns `ConfigError::KeyBitsDoNotFit` carrying the nearest wider
    /// key width that fills the memory. This avoids silently building a map that leaves memory
    /// idle.
    pub fn new(key_bits: u32, value_bits: u32, memory_bytes: usize) -> Self {
        Config {
            key_bits,
            value_bits,
            memory_bytes,
        }
    }

    /// Computes the capacity of a map built from this configuration without allocating.
    /// Errors match `BreadcrumbMultimap::new`, and the result equals `capacity` of the built map.
    pub fn capacity(&self) -> Result<Capacity, ConfigError> {
        resolve(*self).map(capacity_of)
    }
}

/// Configuration error when building a map. (public)
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// Key width is not in 10..=64.
    #[error("key_bits {key_bits} must be between {min} and {max}", min = MIN_KEY_BITS, max = MAX_BITS)]
    KeyBits {
        /// The rejected key width.
        key_bits: u32,
    },
    /// No map fills `memory_bytes` at this key width: the key is too narrow to have enough front
    /// buckets. `wider` is the nearest wider key width that fills the same memory. Since the front
    /// bucket count is any integer, no narrower key width ever fills the memory, so `narrower` is
    /// always `None` (kept for compatibility).
    #[error("key_bits {key_bits} does not fill memory_bytes; {}", nearest_widths(*narrower, *wider))]
    KeyBitsDoNotFit {
        /// The rejected key width.
        key_bits: u32,
        /// Always `None`: no narrower key width fills the memory. Kept for compatibility.
        narrower: Option<u32>,
        /// The nearest wider key width that fills the memory, if one exists.
        wider: Option<u32>,
    },
    /// Value width exceeds 64.
    #[error("value_bits {value_bits} exceeds {max}", max = MAX_BITS)]
    ValueBits {
        /// The rejected value width.
        value_bits: u32,
    },
    /// Even the smallest map at this key width is larger than `memory_bytes`. That size is
    /// `min_bytes`.
    #[error("memory_bytes {memory_bytes} is below the smallest map size {min_bytes}")]
    MemoryTooSmall {
        /// The rejected memory budget, in bytes.
        memory_bytes: usize,
        /// Size in bytes of the smallest map at this key width.
        min_bytes: usize,
    },
    /// The segment bit count of `ResizableConfig` is too large. The key width within a segment
    /// (`key_bits - segment_bits`) must be at least 10 bits, and the segment count
    /// (`2^segment_bits`) must be at most `2^20`.
    #[error("segment_bits {segment_bits} is too large for key_bits {key_bits}")]
    SegmentBits {
        /// The rejected segment bit count.
        segment_bits: u32,
        /// The configured key width in bits.
        key_bits: u32,
    },
    /// `ResizableConfig::growth_step` is not in 1..=64.
    #[error("growth_step {growth_step} must be between 1 and 64")]
    GrowthStep {
        /// The rejected growth step.
        growth_step: u32,
    },
}

/// Part of the `ConfigError::KeyBitsDoNotFit` message that reports the nearest key width that fills
/// the memory.
fn nearest_widths(narrower: Option<u32>, wider: Option<u32>) -> String {
    match (narrower, wider) {
        (Some(n), Some(w)) => format!("the nearest key_bits that do are {n} and {w}"),
        (Some(k), None) | (None, Some(k)) => format!("the nearest key_bits that does is {k}"),
        (None, None) => "no key_bits does".to_string(),
    }
}

/// Error of a map operation. (public)
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The key's front bucket and both back buckets are full, and the stash that receives
    /// overflowed entries is full too. The map is unchanged.
    #[error("the map is full")]
    Full,
    /// The `to_bits` result of the key exceeds `key_bits` bits.
    #[error("key does not fit in {key_bits} bits")]
    KeyTooWide {
        /// The configured key width in bits.
        key_bits: u32,
    },
    /// The `to_bits` result of the value exceeds `value_bits` bits.
    #[error("value does not fit in {value_bits} bits")]
    ValueTooWide {
        /// The configured value width in bits.
        value_bits: u32,
    },
    /// `keys[index]` of `get_many` exceeds `key_bits` bits. Values of all earlier keys were already
    /// delivered.
    #[error("key at index {index} does not fit in {key_bits} bits")]
    BatchKeyTooWide {
        /// Position of the offending key in the `keys` slice.
        index: usize,
        /// The configured key width in bits.
        key_bits: u32,
    },
    /// A key already has `max` values (`ResizableMultimap` only). The map is unchanged. See
    /// `crate::MAX_VALUES_PER_KEY`.
    #[error("the key already has {max} values")]
    TooManyValues {
        /// The per-key value limit, `crate::MAX_VALUES_PER_KEY`.
        max: usize,
    },
}

/// Error of `BreadcrumbMultimap::insert_with`. (public)
///
/// `E` is the error the `write` callback returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum InsertWithError<E> {
    /// No slot was free for the key, as in `Error::Full`. `write` was not called and the map is
    /// unchanged.
    #[error("the map is full")]
    Full,
    /// The `to_bits` result of the key exceeds `key_bits` bits. `write` was not called.
    #[error("key does not fit in {key_bits} bits")]
    KeyTooWide {
        /// The configured key width in bits.
        key_bits: u32,
    },
    /// The `to_bits` result of the value that `write` returned exceeds `value_bits` bits. The
    /// reserved slot was removed.
    #[error("value does not fit in {value_bits} bits")]
    ValueTooWide {
        /// The configured value width in bits.
        value_bits: u32,
    },
    /// `write` returned this error. The reserved slot was removed.
    #[error("the write failed")]
    Write(#[source] E),
}

/// Capacity of a map. (public)
///
/// Computed from the configuration alone, so `Config::capacity` reports it before allocation, and
/// it equals `capacity` of the built map. It does not change after the map is built. The current
/// entry count is available from `BreadcrumbMultimap::len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Capacity {
    /// Upper bound on the number of entries that fit: the sum of the bucket slot count and the
    /// number of entries the stash can hold. `Error::Full` occurs only when the stash is full, so
    /// it depends on the total entry count; random keys typically fit up to 98-99%.
    /// If keys concentrate in some buckets, the stash fills first and `Error::Full` occurs
    /// earlier.
    pub entries: usize,
    /// How many of `entries` the stash can hold. Once `BreadcrumbMultimap::stash_len` reaches this
    /// value, every insert that needs the stash returns `Error::Full`. In a large map, tens of
    /// thousands of entries that crowd the same few buckets can cause it earlier.
    pub stash_entries: usize,
    /// Memory actually allocated, in bytes. At most `Config::memory_bytes`.
    pub memory_bytes: usize,
    // Structure used to compute the entry count at the first `Full`. Determined by the
    // configuration.
    model: OverflowModel,
}

impl Capacity {
    /// Keeping the entry count at or below this value keeps the probability of `Error::Full` at
    /// that moment at or below `p`. `p` is between 0 and 1.
    ///
    /// Assumes keys hash uniformly and that empty back slots are not stranded (entries overflow to
    /// the stash only after all back slots are used). The probability is a Chernoff bound, so it is
    /// larger than the true probability and the result is conservative. In measurements, the
    /// mean computed under this assumption matched the real one within 0.02 percentage points. For
    /// larger maps the result converges to a fixed fraction of `entries` (usually in the 98%
    /// range), and for multi-GB maps it barely decreases even for a tiny `p`. The computation takes
    /// 10-20 ms, so compute it once and reuse it. Other RSQF failures (exhausted tail spare slots,
    /// block offset limit) and non-uniform keys are not included.
    pub fn entries_within(&self, p: f64) -> usize {
        self.model.entries_within(p) as usize
    }
}

/// Exact multimap with a BCF (breadcrumb filter) structure. (public)
///
/// A key can hold multiple values, and inserting the same value several times stores it that many
/// times. The key is stored in all `key_bits` bits, so distinct keys never merge.
pub struct BreadcrumbMultimap<K, V> {
    raw: Engine,
    key_bits: u32,
    value_bits: u32,
    capacity: Capacity,
    // Remembers only the types, not keys or values. Because it is `fn() -> _`, it is `Send` and
    // `Sync` regardless of `K` and `V`.
    _types: PhantomData<fn() -> (K, V)>,
}

impl<K: BitRepr, V: BitRepr> BreadcrumbMultimap<K, V> {
    /// Builds an empty map for `config`. Memory is allocated once, here.
    pub fn new(config: Config) -> Result<Self, ConfigError> {
        Self::build(config)
    }

    fn build(config: Config) -> Result<Self, ConfigError> {
        Ok(Self::build_raw(resolve(config)?))
    }

    /// Builds a map from a validated core configuration. Memory is allocated once, here.
    fn build_raw(raw_config: raw::Config) -> Self {
        Self::wrap(Engine::new(raw_config), raw_config)
    }

    /// Wraps the core built from `raw_config` and checks its size against the computed capacity.
    fn wrap(raw: Engine, raw_config: raw::Config) -> Self {
        let capacity = capacity_of(raw_config);
        debug_assert_eq!(
            capacity.memory_bytes,
            dispatch!(Engine, &raw, raw => raw.heap_bytes())
        );
        BreadcrumbMultimap {
            raw,
            key_bits: raw_config.key_bits,
            value_bits: raw_config.value_bits,
            capacity,
            _types: PhantomData,
        }
    }

    /// Adds one more `value` to `key`. Stores another copy even if the same value is already
    /// present.
    pub fn insert(&mut self, key: &K, value: &V) -> Result<(), Error> {
        let key = self.key_to_bits(key)?;
        let value = self.value_to_bits(value)?;
        match dispatch!(Engine, &mut self.raw, raw => raw.insert(key, value)) {
            Ok(()) => Ok(()),
            Err(InsertError::Full) => Err(Error::Full),
            // The key and value widths were checked above, so no other error can occur.
            Err(e) => unreachable!("checked key and value were rejected: {e}"),
        }
    }

    /// Takes a slot for `key`, then calls `write` and stores the value it returns in that slot.
    /// Use it when producing the value has a side effect that must not happen if the map is full,
    /// such as writing the record the value points to.
    ///
    /// The slot is taken before `write` runs, so on `InsertWithError::Full` `write` is never
    /// called and the map is unchanged. When `write` returns `Ok((value, t))`, the value goes
    /// straight into the reserved slot without a second lookup, and `insert_with` returns `t`.
    /// When `write` returns an error or panics, or its value is too wide, the slot is removed and
    /// the map holds the same entries as before. `write` cannot reach the map, which stays
    /// borrowed until the slot is filled or removed.
    pub fn insert_with<T, E>(
        &mut self,
        key: &K,
        write: impl FnOnce() -> Result<(V, T), E>,
    ) -> Result<T, InsertWithError<E>> {
        let key = self
            .key_to_bits(key)
            .map_err(|_| InsertWithError::KeyTooWide {
                key_bits: self.key_bits,
            })?;
        let value_bits = self.value_bits;
        dispatch!(Engine, &mut self.raw, raw => insert_with_in(raw, key, value_bits, write))
    }

    /// Returns all values of `key`, in unspecified order. If the key is absent, the iterator is
    /// empty.
    pub fn get_all(&self, key: &K) -> Result<Values<'_, V>, Error> {
        let key = self.key_to_bits(key)?;
        Ok(self.values_of_bits(key))
    }

    /// Removes one value equal to `value` from `key`. Returns `true` if removed, `false` if absent.
    /// If several equal values exist, only one is removed.
    pub fn remove_one(&mut self, key: &K, value: &V) -> Result<bool, Error> {
        let key = self.key_to_bits(key)?;
        let target = self.value_to_bits(value)?;
        Ok(dispatch!(Engine, &mut self.raw, raw => raw.remove_value(key, target)))
    }

    /// Replaces one value equal to `old` under `key` with `new`. Returns `true` if replaced,
    /// `false` if `old` is absent. Overwrites only the value bits without moving slots.
    pub fn replace_one(&mut self, key: &K, old: &V, new: &V) -> Result<bool, Error> {
        let key = self.key_to_bits(key)?;
        let old = self.value_to_bits(old)?;
        let new = self.value_to_bits(new)?;
        Ok(dispatch!(Engine, &mut self.raw, raw => replace_one_in(raw, key, old, new)))
    }

    /// Passes all values of `keys`, in key order, to `f(key position, value)`. The value order
    /// within one key is unspecified.
    ///
    /// Prefetches the key `PREFETCH_DISTANCE` ahead (`prefetch`) to overlap memory latency with
    /// lookups. Converting a key to bits happens once per key. If a key is too wide, returns
    /// `Error::BatchKeyTooWide` after delivering all values of the earlier keys.
    pub fn get_many(&self, keys: &[K], mut f: impl FnMut(usize, V)) -> Result<(), Error> {
        pipelined(
            keys,
            self.key_bits,
            |bits| dispatch!(Engine, &self.raw, raw => raw.prefetch(bits)),
            |i, bits| {
                for value in self.values_of_bits(bits) {
                    f(i, value);
                }
            },
        )
    }

    /// Values of the range-checked key bits.
    fn values_of_bits(&self, key: u64) -> Values<'_, V> {
        const IN_RANGE: &str = "checked key is in range";
        let raw = match &self.raw {
            Engine::Simd(raw) => EngineValues::Simd(raw.get(key).expect(IN_RANGE)),
            Engine::Scalar(raw) => EngineValues::Scalar(raw.get(key).expect(IN_RANGE)),
        };
        Values {
            raw,
            value_bits: self.value_bits,
            _value: PhantomData,
        }
    }

    /// Returns `true` if `key` has at least one value.
    pub fn contains_key(&self, key: &K) -> Result<bool, Error> {
        Ok(self.get_all(key)?.next().is_some())
    }

    /// Number of values of `key`.
    pub fn count(&self, key: &K) -> Result<usize, Error> {
        Ok(self.get_all(key)?.count())
    }

    /// Removes all values of `key` and returns the number removed.
    pub fn remove_all(&mut self, key: &K) -> Result<usize, Error> {
        let key = self.key_to_bits(key)?;
        Ok(dispatch!(Engine, &mut self.raw, raw => raw.remove_all(key)))
    }

    /// Passes every `(key, value)` to `f`. Order is unspecified.
    pub fn for_each(&self, mut f: impl FnMut(K, V)) {
        let (key_bits, value_bits) = (self.key_bits, self.value_bits);
        dispatch!(Engine, &self.raw, raw => raw.for_each(|key, value| {
            f(from_bits(key, key_bits), from_bits(value, value_bits));
        }));
    }

    /// Removes every entry for which `keep(&key, &value)` is false and returns the number removed.
    /// Use it for bulk conditional removal such as cache eviction.
    pub fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) -> usize {
        let (key_bits, value_bits) = (self.key_bits, self.value_bits);
        dispatch!(Engine, &mut self.raw, raw => raw.retain(|key, value| {
            keep(&from_bits(key, key_bits), &from_bits(value, value_bits))
        }))
    }

    /// Removes all entries. Capacity and memory size are unchanged, and used pages are returned to
    /// the operating system.
    pub fn clear(&mut self) {
        dispatch!(Engine, &mut self.raw, raw => raw.clear());
    }

    /// Requests a cache prefetch of the memory a lookup of `key` will read (the bucket header and
    /// the predicted value location). For a key likely to have overflowed, it also requests the
    /// back bucket headers and the stash location. It does not affect results.
    ///
    /// When looking up many keys, calling it a few keys ahead overlaps memory latency with
    /// lookups. It computes addresses from the key bits alone without reading memory, so the call
    /// never waits. It does nothing if the key is too wide.
    pub fn prefetch(&self, key: &K) {
        if let Ok(key) = self.key_to_bits(key) {
            dispatch!(Engine, &self.raw, raw => raw.prefetch(key));
        }
    }

    fn key_to_bits(&self, key: &K) -> Result<u64, Error> {
        let bits = key.to_bits(self.key_bits);
        if fits(bits, self.key_bits) {
            Ok(bits)
        } else {
            Err(Error::KeyTooWide {
                key_bits: self.key_bits,
            })
        }
    }

    fn value_to_bits(&self, value: &V) -> Result<u64, Error> {
        let bits = value.to_bits(self.value_bits);
        if fits(bits, self.value_bits) {
            Ok(bits)
        } else {
            Err(Error::ValueTooWide {
                value_bits: self.value_bits,
            })
        }
    }
}

// Lookups that need no key or value bit representation can be used without the `BitRepr` bound.
impl<K, V> BreadcrumbMultimap<K, V> {
    /// Capacity of the map. Equals `Config::capacity` of the same configuration.
    pub fn capacity(&self) -> Capacity {
        self.capacity
    }

    /// Number of entries currently stored. Inserting the same key and value several times counts
    /// each insertion.
    pub fn len(&self) -> usize {
        dispatch!(Engine, &self.raw, raw => raw.len())
    }

    /// Number of stored entries that are in the stash, at most `Capacity::stash_entries`. Keys that
    /// crowd a few buckets fill the stash while `len` is still far below
    /// `Capacity::entries_within`, so a cache that stores several values per key can start evicting
    /// on this count too. Removing an entry frees stash room only if its buckets have overflowed.
    pub fn stash_len(&self) -> usize {
        dispatch!(Engine, &self.raw, raw => raw.stash_len())
    }

    /// Returns `true` if no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<K, V> std::fmt::Debug for BreadcrumbMultimap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BreadcrumbMultimap")
            .field("key_bits", &self.key_bits)
            .field("value_bits", &self.value_bits)
            .field("capacity", &self.capacity)
            .field("len", &self.len())
            .finish()
    }
}

/// Iterator over the values of one key. Created by `BreadcrumbMultimap::get_all`. (public)
pub struct Values<'a, V> {
    raw: EngineValues<'a>,
    value_bits: u32,
    _value: PhantomData<fn() -> V>,
}

impl<V: BitRepr> Iterator for Values<'_, V> {
    type Item = V;

    fn next(&mut self) -> Option<V> {
        let bits = dispatch!(EngineValues, &mut self.raw, raw => raw.next())?;
        Some(from_bits(bits, self.value_bits))
    }
}

// After it ends, the core scan keeps returning `None`, so it is fused.
impl<V: BitRepr> std::iter::FusedIterator for Values<'_, V> {}

impl<V> std::fmt::Debug for Values<'_, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Values").finish_non_exhaustive()
    }
}

/// Overwrites the value of one slot under `key` whose value is `old` with `new`. Returns `true` if
/// replaced. `len` is the value byte count.
pub(crate) fn replace_one_in<C: Cpu>(raw: &mut RawMap<C>, key: u64, old: u64, new: u64) -> bool {
    let mut cursor = raw.get_mut(key).expect("checked key is in range");
    while let Some(mut entry) = cursor.next() {
        if entry.get() == old {
            entry.set(new).expect("checked value is in range");
            return true;
        }
    }
    false
}

/// Body of `BreadcrumbMultimap::insert_with` for one CPU path. `key` is checked, and `len` is the
/// value byte count.
fn insert_with_in<C: Cpu, V: BitRepr, T, E>(
    raw: &mut RawMap<C>,
    key: u64,
    value_bits: u32,
    write: impl FnOnce() -> Result<(V, T), E>,
) -> Result<T, InsertWithError<E>> {
    let reserved = raw.reserve(key).map_err(|error| match error {
        InsertError::Full => InsertWithError::Full,
        // The key was checked, and the zero placeholder fits every width.
        error => unreachable!("checked key was rejected: {error}"),
    })?;
    // From here on, every early return drops `reserved`, which removes the slot. So does a panic
    // in `write`.
    let (value, t) = write().map_err(InsertWithError::Write)?;
    let bits = value.to_bits(value_bits);
    if !fits(bits, value_bits) {
        return Err(InsertWithError::ValueTooWide { value_bits });
    }
    reserved.commit(bits).expect("checked value is in range");
    Ok(t)
}

/// How many keys ahead `get_many` prefetches, chosen by measurement on maps much larger than the
/// last-level cache.
pub(crate) const PREFETCH_DISTANCE: usize = 8;

/// Common order of `get_many`. Converts keys to bits one at a time, calls `prefetch`
/// `PREFETCH_DISTANCE` keys ahead, and when its turn comes calls `get(key position, key bits)`.
/// Converted bits are kept in a small ring buffer so each key is converted only once.
pub(crate) fn pipelined<K: BitRepr>(
    keys: &[K],
    key_bits: u32,
    mut prefetch: impl FnMut(u64),
    mut get: impl FnMut(usize, u64),
) -> Result<(), Error> {
    // On meeting a first key that is too wide, shrinks `end` to that position. Earlier keys are
    // already in the ring buffer, so they are looked up to the end.
    let mut end = keys.len();
    let mut ring = [0u64; PREFETCH_DISTANCE];
    let mut load = |i: usize, ring: &mut [u64; PREFETCH_DISTANCE], end: &mut usize| {
        if i >= *end {
            return;
        }
        let bits = keys[i].to_bits(key_bits);
        if fits(bits, key_bits) {
            prefetch(bits);
            ring[i % PREFETCH_DISTANCE] = bits;
        } else {
            *end = i;
        }
    };
    for i in 0..PREFETCH_DISTANCE {
        load(i, &mut ring, &mut end);
    }
    let mut i = 0;
    while i < end {
        let bits = ring[i % PREFETCH_DISTANCE];
        load(i + PREFETCH_DISTANCE, &mut ring, &mut end);
        get(i, bits);
        i += 1;
    }
    if end < keys.len() {
        return Err(Error::BatchKeyTooWide {
            index: end,
            key_bits,
        });
    }
    Ok(())
}

/// Converts stored bits to the key or value type. Debug builds check that `from_bits` inverts
/// `to_bits`.
pub(crate) fn from_bits<T: BitRepr>(bits: u64, num_bits: u32) -> T {
    let value = T::from_bits(bits, num_bits);
    debug_assert_eq!(
        value.to_bits(num_bits),
        bits,
        "BitRepr::from_bits must invert to_bits"
    );
    value
}

/// Checks that `bits` fits in the low `num_bits` bits. Always true when `num_bits` is 64.
pub(crate) fn fits(bits: u64, num_bits: u32) -> bool {
    bits.checked_shr(num_bits).unwrap_or(0) == 0
}

/// Core configuration with `fronts` front buckets and key width `key_bits`.
fn raw_config(fronts: usize, key_bits: u32, value_bits: u32) -> raw::Config {
    raw::Config {
        fronts,
        key_bits,
        value_bits,
        stash: Some(StashConfig::DEFAULT),
    }
}

/// Validates a public configuration and converts it to a core configuration. Shared by
/// `BreadcrumbMultimap::new` and `Config::capacity`.
///
/// The front bucket count need not be a power of two (fastrange partitioning), so if the key width
/// allows it, `memory_bytes` is filled to the granularity of one front bucket (`best_fit`). If even
/// the smallest map (8 fronts) exceeds the memory, returns `MemoryTooSmall`. If the key is narrow,
/// the front count reaches its cap (1 remainder bit) and memory is still left over, it does not
/// silently build a map that leaves memory idle; it returns `KeyBitsDoNotFit` carrying the
/// narrowest key width that fills the memory.
fn resolve(config: Config) -> Result<raw::Config, ConfigError> {
    let Config {
        key_bits,
        value_bits,
        memory_bytes,
    } = config;
    if !(MIN_KEY_BITS..=MAX_BITS).contains(&key_bits) {
        return Err(ConfigError::KeyBits { key_bits });
    }
    if value_bits > MAX_BITS {
        return Err(ConfigError::ValueBits { value_bits });
    }
    let smallest = raw_config(1 << MIN_FRONT_BITS, key_bits, value_bits);
    if let Ok(sizing) = raw::sizing_of(smallest)
        && sizing.bytes > memory_bytes
    {
        return Err(ConfigError::MemoryTooSmall {
            memory_bytes,
            min_bytes: sizing.bytes,
        });
    }
    match best_fit(key_bits, value_bits, memory_bytes) {
        Some((config, true)) => Ok(config),
        _ => Err(ConfigError::KeyBitsDoNotFit {
            key_bits,
            narrower: None,
            wider: (key_bits + 1..=MAX_BITS)
                .find(|&k| best_fit(k, value_bits, memory_bytes).is_some_and(|(_, fills)| fills)),
        }),
    }
}

/// Capacity of a validated core configuration.
fn capacity_of(config: raw::Config) -> Capacity {
    let raw = raw::sizing_of(config).expect("resolve returns a valid configuration");
    Capacity {
        entries: raw.slots,
        stash_entries: raw.model.stash_slots as usize,
        memory_bytes: raw.bytes,
        model: raw.model,
    }
}

/// The largest map with a front count in `[2^front_log, 2^(front_log+1))` that is at most
/// `memory_bytes`, and whether that map fills the memory completely (adding one front would exceed
/// it). In this range the remainder bit count is constant, so the size grows with the front count
/// and is found by binary search. Returns `None` if even the smallest map in the range overflows or
/// the key width does not allow this range.
fn largest_in_level(
    front_log: u32,
    key_bits: u32,
    value_bits: u32,
    memory_bytes: usize,
) -> Option<(raw::Config, bool)> {
    let fits = |fronts: usize| {
        let config = raw_config(fronts, key_bits, value_bits);
        raw::sizing_of(config)
            .is_ok_and(|sizing| sizing.bytes <= memory_bytes)
            .then_some(config)
    };
    let lo = 1usize.checked_shl(front_log)?;
    let mut best = fits(lo)?;
    let top = lo.checked_mul(2).map_or(usize::MAX, |next| next - 1);
    let (mut good, mut bad) = (lo, top.checked_add(1));
    if let Some(config) = fits(top) {
        return Some((config, false));
    }
    // `good` fits and `bad` overflows.
    while let Some(b) = bad
        && b - good > 1
    {
        let mid = good + (b - good) / 2;
        match fits(mid) {
            Some(config) => {
                good = mid;
                best = config;
            }
            None => bad = Some(mid),
        }
    }
    Some((best, true))
}

/// The core configuration that holds the most entries within `memory_bytes` at key width
/// `key_bits`, and whether that map fills the memory completely.
///
/// Each time the front count passes a power of two, the remainder shrinks by 1 bit and one front
/// gets slightly smaller. So it finds the largest map per power-of-two range (`largest_in_level`)
/// and picks the one with the most entries. The remainder must be at least 1 bit.
fn best_fit(key_bits: u32, value_bits: u32, memory_bytes: usize) -> Option<(raw::Config, bool)> {
    let highest = key_bits.checked_sub(MINI_BITS + MIN_REMAINDER_BITS)?;
    let mut best: Option<(raw::Config, bool, usize)> = None;
    for front_log in MIN_FRONT_BITS..=highest {
        let Some((config, fills)) = largest_in_level(front_log, key_bits, value_bits, memory_bytes)
        else {
            break;
        };
        // In the last range, where the key width does not allow the next range, fitting to the end
        // of the range means it stopped because of the key width.
        let fills = fills || front_log < highest;
        let slots = raw::sizing_of(config).map_or(0, |sizing| sizing.slots);
        if best.is_none_or(|(_, _, best_slots)| slots > best_slots) {
            best = Some((config, fills, slots));
        }
    }
    best.map(|(config, fills, _)| (config, fills))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Key type. Also checks that the `num_bits` the map passes is the configured key width.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Fingerprint(u64);

    impl BitRepr for Fingerprint {
        fn to_bits(&self, num_bits: u32) -> u64 {
            assert_eq!(num_bits, KEY_BITS, "keys get key_bits");
            self.0
        }
        fn from_bits(bits: u64, _num_bits: u32) -> Self {
            Fingerprint(bits)
        }
    }

    /// Key type for `keys_wider_than_32_bits_work`. Unlike `Fingerprint`, it does not check the
    /// width.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Wide(u64);

    impl BitRepr for Wide {
        fn to_bits(&self, _num_bits: u32) -> u64 {
            self.0
        }
        fn from_bits(bits: u64, _num_bits: u32) -> Self {
            Wide(bits)
        }
    }

    /// Value type with several fields. 10 + 6 = 16 bits.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct Loc {
        segment: u16,
        slot: u8,
    }

    impl BitRepr for Loc {
        fn to_bits(&self, num_bits: u32) -> u64 {
            assert_eq!(num_bits, VALUE_BITS, "values get value_bits");
            self.segment as u64 | (self.slot as u64) << 10
        }
        fn from_bits(bits: u64, _num_bits: u32) -> Self {
            Loc {
                segment: (bits & 0x3ff) as u16,
                slot: (bits >> 10) as u8,
            }
        }
    }

    const KEY_BITS: u32 = 20;
    const VALUE_BITS: u32 = 16;
    /// Memory that exactly fits a 20-bit key and 16-bit value. A 20-bit key splits into 5 front
    /// bits and a 9-bit remainder; raising the front bits to 6 would overflow.
    const MEMORY_BYTES: usize = 12_000;

    fn loc(segment: u16, slot: u8) -> Loc {
        Loc { segment, slot }
    }

    fn map() -> BreadcrumbMultimap<Fingerprint, Loc> {
        BreadcrumbMultimap::new(Config::new(KEY_BITS, VALUE_BITS, MEMORY_BYTES)).unwrap()
    }

    fn sorted(map: &BreadcrumbMultimap<Fingerprint, Loc>, key: u64) -> Vec<Loc> {
        let mut out: Vec<Loc> = map.get_all(&Fingerprint(key)).unwrap().collect();
        out.sort();
        out
    }

    #[test]
    fn values_of_a_key_come_back_as_a_multiset() {
        let mut m = map();
        m.insert(&Fingerprint(7), &loc(700, 45)).unwrap();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(8), &loc(1, 1)).unwrap();
        assert_eq!(sorted(&m, 7), [loc(3, 9), loc(3, 9), loc(700, 45)]);
        assert_eq!(sorted(&m, 8), [loc(1, 1)]);
        assert!(sorted(&m, 9).is_empty());
    }

    #[test]
    fn remove_one_removes_a_single_copy() {
        let mut m = map();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(7), &loc(5, 1)).unwrap();
        assert_eq!(m.remove_one(&Fingerprint(7), &loc(3, 9)), Ok(true));
        assert_eq!(sorted(&m, 7), [loc(3, 9), loc(5, 1)]);
        assert_eq!(m.remove_one(&Fingerprint(7), &loc(6, 6)), Ok(false));
        assert_eq!(m.remove_one(&Fingerprint(9), &loc(3, 9)), Ok(false));
    }

    #[test]
    fn replace_one_changes_a_single_copy() {
        let mut m = map();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        assert_eq!(
            m.replace_one(&Fingerprint(7), &loc(3, 9), &loc(4, 2)),
            Ok(true)
        );
        assert_eq!(sorted(&m, 7), [loc(3, 9), loc(4, 2)]);
        assert_eq!(
            m.replace_one(&Fingerprint(7), &loc(8, 8), &loc(4, 2)),
            Ok(false)
        );
    }

    #[test]
    fn wide_keys_and_values_are_rejected_not_truncated() {
        let mut m = map();
        let wide_key = Fingerprint(1 << KEY_BITS);
        assert_eq!(
            m.insert(&wide_key, &loc(1, 1)),
            Err(Error::KeyTooWide { key_bits: KEY_BITS })
        );
        assert_eq!(
            m.get_all(&wide_key).err(),
            Some(Error::KeyTooWide { key_bits: KEY_BITS })
        );
        // slot 64 does not fit in 6 bits, so it exceeds 16 bits.
        assert_eq!(
            m.insert(&Fingerprint(1), &loc(1, 64)),
            Err(Error::ValueTooWide {
                value_bits: VALUE_BITS
            })
        );
        assert!(sorted(&m, 1).is_empty());
    }

    #[test]
    fn keys_wider_than_32_bits_work() {
        // Requests a 33-bit key. Two keys that differ only in the upper bits must not merge.
        let config = Config::new(33, VALUE_BITS, 1 << 20);
        let mut m = BreadcrumbMultimap::<Wide, Loc>::new(config).unwrap();
        let high = Wide((1 << (config.key_bits - 1)) | 5);
        let low = Wide(5);
        m.insert(&high, &loc(1, 1)).unwrap();
        m.insert(&low, &loc(2, 2)).unwrap();
        assert_eq!(m.get_all(&high).unwrap().collect::<Vec<_>>(), [loc(1, 1)]);
        assert_eq!(m.get_all(&low).unwrap().collect::<Vec<_>>(), [loc(2, 2)]);
    }

    #[test]
    fn config_rejects_unsupported_widths() {
        let new = |k, v, mem| BreadcrumbMultimap::<Wide, Loc>::new(Config::new(k, v, mem)).err();
        assert_eq!(
            new(9, 16, MEMORY_BYTES),
            Some(ConfigError::KeyBits { key_bits: 9 })
        );
        assert_eq!(
            new(65, 16, MEMORY_BYTES),
            Some(ConfigError::KeyBits { key_bits: 65 })
        );
        assert_eq!(
            new(20, 65, MEMORY_BYTES),
            Some(ConfigError::ValueBits { value_bits: 65 })
        );
        assert_eq!(
            new(20, 16, 100),
            // Sizes of the smallest map (8 front buckets) and its stash RSQF.
            Some(ConfigError::MemoryTooSmall {
                memory_bytes: 100,
                min_bytes: 2_954
            })
        );
    }

    #[test]
    fn key_bits_that_waste_memory_are_rejected() {
        // A 13-bit key, even with the narrowest 1-bit remainder, has 6 front bits and would leave
        // most of 1 MiB idle. The nearest key width that fills the memory exists only on the wider
        // side.
        let Some(ConfigError::KeyBitsDoNotFit {
            key_bits: 13,
            narrower: None,
            wider: Some(wider),
        }) = BreadcrumbMultimap::<Wide, Loc>::new(Config::new(13, 16, 1 << 20)).err()
        else {
            panic!("13-bit keys cannot fill 1 MiB");
        };
        assert!(Config::new(wider, 16, 1 << 20).capacity().is_ok());
    }

    #[test]
    fn key_widths_fit_from_the_narrowest_to_64() {
        // The front count is any integer, so every key width from the narrowest one that fits the
        // memory up to 64 bits fills the memory.
        for value_bits in [0u32, 16, 32] {
            for memory_bytes in [MEMORY_BYTES, 1 << 20, 3 << 20] {
                let fits = |k| Config::new(k, value_bits, memory_bytes).capacity().is_ok();
                let narrowest = (MIN_KEY_BITS..=64).find(|&k| fits(k)).unwrap();
                for k in narrowest..=64 {
                    assert!(fits(k), "{k} {value_bits} {memory_bytes}");
                }
            }
        }
    }

    /// Fills memory in units of one front. A slightly larger budget yields a correspondingly larger
    /// map, without jumping in 2x steps.
    #[test]
    fn maps_fill_memory_to_within_one_front_bucket() {
        let mut memory_bytes = 1usize << 20;
        let mut last_entries = 0;
        while memory_bytes < 64 << 20 {
            for value_bits in [16u32, 32] {
                let config = Config::new(40, value_bits, memory_bytes);
                let raw = resolve(config).unwrap();
                let bytes = raw::sizing_of(raw).unwrap().bytes;
                let one_more = raw::Config {
                    fronts: raw.fronts + 1,
                    ..raw
                };
                assert!(bytes <= memory_bytes, "{config:?}");
                assert!(
                    raw::sizing_of(one_more).unwrap().bytes > memory_bytes,
                    "{config:?}"
                );
                assert!(
                    bytes as f64 >= 0.99 * memory_bytes as f64,
                    "{config:?}: {bytes}"
                );
            }
            let entries = Config::new(40, 32, memory_bytes)
                .capacity()
                .unwrap()
                .entries;
            assert!(entries > last_entries, "{memory_bytes}");
            last_entries = entries;
            memory_bytes = memory_bytes * 11 / 10;
        }
    }

    #[test]
    fn accepted_key_widths_fill_memory_and_rejected_ones_name_their_neighbors() {
        for value_bits in [0u32, 13, 16, 64] {
            for memory_bytes in [1usize << 20, 3 << 20, 40 << 20] {
                for key_bits in MIN_KEY_BITS..=64 {
                    let config = Config::new(key_bits, value_bits, memory_bytes);
                    match BreadcrumbMultimap::<Wide, Loc>::new(config) {
                        // Fits within the memory, and adding one front bucket would exceed it.
                        Ok(m) => {
                            let bytes = m.capacity().memory_bytes;
                            assert!(bytes <= memory_bytes, "{config:?}");
                            let raw = resolve(config).unwrap();
                            let one_more = raw::Config {
                                fronts: raw.fronts + 1,
                                ..raw
                            };
                            let next = raw::sizing_of(one_more).map_or(usize::MAX, |s| s.bytes);
                            assert!(next > memory_bytes, "{config:?}");
                        }
                        // The reported neighbor key width fills the memory completely, and key
                        // widths between them do not.
                        Err(ConfigError::KeyBitsDoNotFit {
                            narrower, wider, ..
                        }) => {
                            let fits =
                                |k| Config::new(k, value_bits, memory_bytes).capacity().is_ok();
                            for k in narrower.into_iter().chain(wider) {
                                assert!(fits(k), "{config:?}: neighbor {k}");
                            }
                            let low = narrower.map_or(MIN_KEY_BITS, |n| n + 1);
                            let high = wider.unwrap_or(64);
                            assert!((low..key_bits).chain(key_bits + 1..high).all(|k| !fits(k)));
                        }
                        Err(ConfigError::MemoryTooSmall { .. }) => {}
                        Err(e) => panic!("{config:?}: {e}"),
                    }
                }
            }
        }
    }

    #[test]
    fn memory_too_small_reports_the_smallest_map_for_the_key_width() {
        // MemoryTooSmall reports the size of the smallest map buildable with a 64-bit key, and a
        // map is built at exactly that size.
        let Err(ConfigError::MemoryTooSmall { min_bytes, .. }) = Config::new(64, 16, 1).capacity()
        else {
            panic!("1 byte cannot hold any map");
        };
        assert!(Config::new(64, 16, min_bytes).capacity().is_ok());
        assert!(matches!(
            Config::new(64, 16, min_bytes - 1).capacity(),
            Err(ConfigError::MemoryTooSmall { .. })
        ));
    }

    #[test]
    fn public_errors_have_readable_messages() {
        let message = |e: &dyn std::error::Error| e.to_string();
        assert_eq!(
            message(&ConfigError::KeyBits { key_bits: 8 }),
            "key_bits 8 must be between 10 and 64"
        );
        assert_eq!(
            message(&ConfigError::KeyBitsDoNotFit {
                key_bits: 20,
                narrower: Some(19),
                wider: Some(22)
            }),
            "key_bits 20 does not fill memory_bytes; the nearest key_bits that do are 19 and 22"
        );
        assert_eq!(
            message(&ConfigError::KeyBitsDoNotFit {
                key_bits: 12,
                narrower: None,
                wider: Some(14)
            }),
            "key_bits 12 does not fill memory_bytes; the nearest key_bits that does is 14"
        );
        assert_eq!(
            message(&ConfigError::ValueBits { value_bits: 65 }),
            "value_bits 65 exceeds 64"
        );
        assert_eq!(
            message(&ConfigError::MemoryTooSmall {
                memory_bytes: 100,
                min_bytes: 11_488
            }),
            "memory_bytes 100 is below the smallest map size 11488"
        );
        assert_eq!(message(&Error::Full), "the map is full");
        assert_eq!(
            message(&Error::KeyTooWide { key_bits: 20 }),
            "key does not fit in 20 bits"
        );
        assert_eq!(
            message(&Error::ValueTooWide { value_bits: 16 }),
            "value does not fit in 16 bits"
        );
    }

    #[test]
    fn the_64_bit_key_fills_large_memory() {
        // A 64-bit key also fills 1 GiB completely.
        let capacity = Config::new(64, 16, 1 << 30).capacity().unwrap();
        assert!(capacity.memory_bytes <= 1 << 30);
        assert!(capacity.memory_bytes as f64 >= 0.99 * (1u64 << 30) as f64);
    }

    #[test]
    fn config_capacity_matches_the_map_without_allocating() {
        let config = Config::new(32, VALUE_BITS, 1 << 20);
        let planned = config.capacity().unwrap();
        let m = BreadcrumbMultimap::<Wide, Loc>::new(config).unwrap();
        assert_eq!(m.capacity(), planned);
        assert!(planned.memory_bytes <= 1 << 20);
        assert!(planned.entries > 0);
        // Configuration errors are the same as in new.
        assert_eq!(
            Config::new(13, 16, 1 << 20).capacity(),
            BreadcrumbMultimap::<Wide, Loc>::new(Config::new(13, 16, 1 << 20))
                .map(|m| m.capacity())
        );
    }

    #[test]
    fn len_counts_inserts_and_removals() {
        let mut m = map();
        assert!(m.is_empty());
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(7), &loc(3, 9)).unwrap();
        m.insert(&Fingerprint(8), &loc(1, 1)).unwrap();
        assert_eq!(m.len(), 3);
        // Replacing does not change the entry count, and neither does removing an absent value.
        m.replace_one(&Fingerprint(7), &loc(3, 9), &loc(4, 4))
            .unwrap();
        assert_eq!(m.remove_one(&Fingerprint(9), &loc(1, 1)), Ok(false));
        assert_eq!(m.len(), 3);
        assert_eq!(m.remove_one(&Fingerprint(7), &loc(3, 9)), Ok(true));
        assert_eq!(m.len(), 2);
        // Failed inserts are not counted.
        assert!(m.insert(&Fingerprint(1 << KEY_BITS), &loc(1, 1)).is_err());
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn full_insert_is_not_counted_and_entries_bound_holds() {
        let mut m = map();
        let mut inserted = 0;
        while m.insert(&Fingerprint(0), &loc(1, 1)) != Err(Error::Full) {
            inserted += 1;
        }
        assert_eq!(m.len(), inserted);
        assert!(m.len() <= m.capacity().entries);
    }

    #[test]
    fn full_comes_when_the_stash_holds_stash_entries() {
        let mut m = map();
        let stash_entries = m.capacity().stash_entries;
        assert!(stash_entries > 0);
        // Repeating one key fills its buckets first, and only then the stash.
        while m.insert(&Fingerprint(0), &loc(1, 1)).is_ok() {
            assert!(m.stash_len() <= stash_entries);
            assert!(m.stash_len() < m.len());
        }
        assert_eq!(m.stash_len(), stash_entries);
        assert_eq!(m.insert(&Fingerprint(0), &loc(1, 1)), Err(Error::Full));
        m.clear();
        assert_eq!(m.stash_len(), 0);
    }

    #[test]
    fn a_map_without_a_stash_reports_an_empty_one() {
        let with_stash = resolve(Config::new(KEY_BITS, VALUE_BITS, MEMORY_BYTES)).unwrap();
        let mut m = BreadcrumbMultimap::<Fingerprint, Loc>::build_raw(raw::Config {
            stash: None,
            ..with_stash
        });
        let default = map().capacity();
        assert_eq!(m.capacity().stash_entries, 0);
        assert_eq!(
            m.capacity().entries,
            default.entries - default.stash_entries
        );
        while m.insert(&Fingerprint(0), &loc(1, 1)).is_ok() {
            assert!(m.len() <= m.capacity().entries);
        }
        assert!(!m.is_empty());
        assert_eq!(m.stash_len(), 0);
    }

    #[test]
    fn more_memory_gives_a_bigger_map() {
        let small = map();
        // At 16 MiB a 20-bit key is too narrow to fill the memory completely, so a 32-bit key is
        // used.
        let config = Config::new(32, VALUE_BITS, 1 << 24);
        let large = BreadcrumbMultimap::<Wide, Loc>::new(config).unwrap();
        assert!(large.capacity().memory_bytes <= 1 << 24);
        assert!(large.capacity().entries > small.capacity().entries);
    }

    #[test]
    fn full_reports_error_and_other_buckets_still_accept() {
        let mut m = map();
        // Inserting the same key repeatedly fills that key's front bucket and both back buckets,
        // and then the stash too.
        let mut accepted = 0;
        while m.insert(&Fingerprint(0), &loc(1, 1)) != Err(Error::Full) {
            accepted += 1;
            assert!(accepted < 100_000, "the stash never filled");
        }
        assert!(accepted > 0);
        // A key with a different front bucket index has room in its front bucket, so it is inserted
        // as is.
        m.insert(&Fingerprint(1 << (KEY_BITS - 1)), &loc(2, 2))
            .unwrap();
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "BitRepr::from_bits must invert to_bits")]
    fn a_broken_from_bits_is_caught_in_debug_builds() {
        #[derive(Debug)]
        struct Broken(u64);
        impl BitRepr for Broken {
            fn to_bits(&self, _num_bits: u32) -> u64 {
                self.0
            }
            fn from_bits(bits: u64, _num_bits: u32) -> Self {
                Broken(bits + 1)
            }
        }
        let mut m =
            BreadcrumbMultimap::<Fingerprint, Broken>::new(Config::new(KEY_BITS, 8, MEMORY_BYTES))
                .unwrap();
        m.insert(&Fingerprint(1), &Broken(5)).unwrap();
        let _ = m.get_all(&Fingerprint(1)).unwrap().next();
    }

    /// Checks that the count at the first `Full` with random keys honors the `entries_within`
    /// promise. Fills a small map (64 KiB) with 100 seeds. The bound is conservative, so almost no
    /// seed should break the promise.
    #[test]
    fn first_full_respects_the_capacity_bound() {
        struct Key(u64);
        impl BitRepr for Key {
            fn to_bits(&self, num_bits: u32) -> u64 {
                self.0 >> (64 - num_bits)
            }
            fn from_bits(bits: u64, num_bits: u32) -> Self {
                Key(bits << (64 - num_bits))
            }
        }
        struct Val(u64);
        impl BitRepr for Val {
            fn to_bits(&self, num_bits: u32) -> u64 {
                self.0 & ((1 << num_bits) - 1)
            }
            fn from_bits(bits: u64, _num_bits: u32) -> Self {
                Val(bits)
            }
        }
        fn hash(mut x: u64) -> u64 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        let config = Config::new(40, 32, 64 << 10);
        let capacity = config.capacity().unwrap();
        let assumed = capacity.entries_within(0.05);
        assert!(assumed < capacity.entries);
        let seeds = 100;
        let mut below_assumed = 0;
        for seed in 0..seeds {
            let mut map = BreadcrumbMultimap::<Key, Val>::new(config).unwrap();
            let mut i = 0u64;
            while map.insert(&Key(hash(i ^ (seed << 40))), &Val(i)).is_ok() {
                i += 1;
            }
            below_assumed += usize::from(map.len() < assumed);
        }
        assert!(
            below_assumed <= seeds as usize / 20,
            "{below_assumed} of {seeds} came before entries_within(0.05)"
        );
    }
}
