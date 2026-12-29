//! Regression tests for the public API. They use only the public API and compare random operations
//! against a `BTreeMap` reference model after every operation. Random numbers come from splitmix64,
//! so every run produces the same operation sequence.

use std::collections::BTreeMap;
use std::iter::FusedIterator;
use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};
use std::sync::Once;

use breadcrumb_multimap::{
    BitRepr, BreadcrumbMultimap, Capacity, Config, ConfigError, Error, InsertWithError,
    ResizableConfig, ResizableMultimap,
};

/// The mini-bucket bit count of a key. A key is split as `[front][mini 6 bits][remainder]`.
const MINI_BITS: u32 = 6;
const VALUE_BITS: [u32; 11] = [0, 1, 7, 8, 13, 16, 31, 32, 33, 63, 64];
/// The key width passed to `Config::new`. The larger it is, the wider the internal remainder.
const KEY_BITS: [u32; 4] = [20, 28, 36, 56];
const MEMORY_BYTES: [usize; 4] = [4 << 10, 16 << 10, 64 << 10, 256 << 10];
/// The number of operations in one run.
const OPS: usize = 3_000;
/// The number of candidate keys an operation chooses from. Few candidates make the same key come up
/// often.
const POOL_KEYS: usize = 48;
/// The number of candidate values an operation chooses from. Few candidates make the same value
/// come up often.
const POOL_VALUES: usize = 8;
/// The number of removed pairs remembered for operations that reinsert them.
const REMOVED_CAP: usize = 64;
/// The constant that separates the prefetch random numbers from the operation random numbers.
const PREFETCH_SALT: u64 = 0x9F3A_77C1_2B5D_E801;

/// The key type. It uses the bits as they are. The map treats all `key_bits` bits as the key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key(u64);

impl BitRepr for Key {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        Key(bits)
    }
}

/// The value type. It uses the bits as they are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Val(u64);

impl BitRepr for Val {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        Val(bits)
    }
}

/// A splitmix64 random number generator that needs no external crate.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Picks one from `0..n`. `n` must be greater than 0.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Shuffles with Fisher-Yates.
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

/// A mask of the low `width` bits. If `width` is 64, it covers all bits.
fn mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// The upper bound on the front bucket index bit count for a map with key width `key_bits`.
///
/// A key is `[front][mini 6 bits][remainder]` and the remainder is at least 1 bit. So the front
/// bits are at most this value, and keys whose top this-many bits are equal always land in the same
/// front bucket. The public API does not report the actual front bit count, so tests that pile keys
/// into a few buckets use this bound.
fn front_bits_bound(key_bits: u32) -> u32 {
    key_bits - MINI_BITS - 1
}

/// A configuration `Config::new` accepted.
#[derive(Clone, Copy, Debug)]
struct Fitted {
    config: Config,
}

/// Collects only the combinations `Config::new` accepts. Combinations rejected because the memory
/// is too small or because that key width cannot fill the memory are skipped. It also checks that
/// most combinations actually ran.
fn fitted_configs() -> Vec<Fitted> {
    let mut out = Vec::new();
    let mut total = 0;
    for &value_bits in &VALUE_BITS {
        for &key_bits in &KEY_BITS {
            for &memory_bytes in &MEMORY_BYTES {
                total += 1;
                let config = Config::new(key_bits, value_bits, memory_bytes);
                match config.capacity() {
                    Ok(_) => out.push(Fitted { config }),
                    Err(
                        ConfigError::MemoryTooSmall { .. } | ConfigError::KeyBitsDoNotFit { .. },
                    ) => {}
                    Err(e) => panic!("{config:?}: {e}"),
                }
            }
        }
    }
    assert!(
        out.len() * 2 >= total,
        "only {} of {total} configs fit",
        out.len()
    );
    out
}

/// How to choose keys.
#[derive(Clone, Copy, Debug)]
enum Spread {
    /// Spread evenly over the whole key width.
    Uniform,
    /// Pile into only the two upper front buckets and vary only the lower bits. This exercises the
    /// back buckets and promotion often.
    FewFronts { front_bits: u32 },
}

fn key_pool(rng: &mut SplitMix64, key_bits: u32, spread: Spread) -> Vec<u64> {
    (0..POOL_KEYS)
        .map(|_| match spread {
            Spread::Uniform => rng.next_u64() & mask(key_bits),
            Spread::FewFronts { front_bits } => {
                let low_bits = key_bits - front_bits;
                let front = rng.below(2) as u64;
                (front << low_bits) | (rng.next_u64() & mask(low_bits))
            }
        })
        .collect()
}

/// Collects the values of the map's `key` in sorted order. Order can differ between maps, so
/// compare as a multiset.
fn sorted_values(map: &BreadcrumbMultimap<Key, Val>, key: u64) -> Vec<u64> {
    let mut got: Vec<u64> = map.get_all(&Key(key)).unwrap().map(|v| v.0).collect();
    got.sort_unstable();
    got
}

/// Returns the reference model's values for `key` in sorted order.
fn sorted_model(model: &BTreeMap<u64, Vec<u64>>, key: u64) -> Vec<u64> {
    let mut want = model.get(&key).cloned().unwrap_or_default();
    want.sort_unstable();
    want
}

/// Converts a list of (key, value) pairs into a reference model.
fn group(pairs: &[(u64, u64)]) -> BTreeMap<u64, Vec<u64>> {
    let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(key, value) in pairs {
        model.entry(key).or_default().push(value);
    }
    model
}

/// Removes one `value` of `key` from the model. Returns `true` if it was present.
fn take_one(model: &mut BTreeMap<u64, Vec<u64>>, key: u64, value: u64) -> bool {
    let Some(values) = model.get_mut(&key) else {
        return false;
    };
    let Some(i) = values.iter().position(|&v| v == value) else {
        return false;
    };
    values.swap_remove(i);
    if values.is_empty() {
        model.remove(&key);
    }
    true
}

/// The panic payload of an `insert_with` callback that tests make panic on purpose.
struct WritePanic;

/// Keeps the panics with a `WritePanic` payload out of the test output. Other panics still reach
/// the previous hook, so tests running in parallel report their failures as before.
fn quiet_write_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !info.payload().is::<WritePanic>() {
                previous(info);
            }
        }));
    });
}

/// What the `write` callback of `insert_with` does.
#[derive(Clone, Copy, Debug)]
enum Write {
    /// Returns the value.
    Commit,
    /// Returns an error.
    Fail,
    /// Panics.
    Panic,
}

/// A record of operation results. Used to compare a run with prefetch on against a run with it off.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Inserted,
    Full,
    /// `insert_with` removed its reserved slot after `write` failed or panicked.
    RolledBack,
    Values(Vec<u64>),
    Removed(bool),
    Replaced(bool),
    Rejected(Error),
}

/// The state of a random run that moves the map and the reference model together.
struct Run {
    label: String,
    map: BreadcrumbMultimap<Key, Val>,
    key_bits: u32,
    value_bits: u32,
    model: BTreeMap<u64, Vec<u64>>,
    keys: Vec<u64>,
    values: Vec<u64>,
    /// The removed (key, value) pairs. Used by the reinsert operation.
    removed: Vec<(u64, u64)>,
    rng: SplitMix64,
    /// A prefetch-only random number generator. It is separate from the operation generator, so the
    /// operation order is the same whether or not prefetch is used.
    prefetch_rng: SplitMix64,
    prefetch: bool,
    trace: Vec<Outcome>,
}

impl Run {
    fn new(fitted: Fitted, spread: Spread, seed: u64, prefetch: bool) -> Self {
        let config = fitted.config;
        let mut rng = SplitMix64::new(seed);
        let keys = key_pool(&mut rng, config.key_bits, spread);
        let values: Vec<u64> = (0..POOL_VALUES)
            .map(|_| rng.next_u64() & mask(config.value_bits))
            .collect();
        Run {
            label: format!("{config:?} {spread:?} seed {seed:#x}"),
            map: BreadcrumbMultimap::new(config).unwrap(),
            key_bits: config.key_bits,
            value_bits: config.value_bits,
            model: BTreeMap::new(),
            keys,
            values,
            removed: Vec::new(),
            rng,
            prefetch_rng: SplitMix64::new(seed ^ PREFETCH_SALT),
            prefetch,
            trace: Vec::new(),
        }
    }

    fn pick_key(&mut self) -> u64 {
        let i = self.rng.below(self.keys.len());
        self.keys[i]
    }

    fn pick_value(&mut self) -> u64 {
        let i = self.rng.below(self.values.len());
        self.values[i]
    }

    /// Picks one value of `key` from the model if it has any, otherwise picks a candidate value.
    fn existing_or_pool(&mut self, key: u64) -> u64 {
        match self.model.get(&key).cloned() {
            Some(vs) => vs[self.rng.below(vs.len())],
            None => self.pick_value(),
        }
    }

    /// Compares the map's total entry count and capacity limit with the model.
    fn check_counts(&self) {
        let total: usize = self.model.values().map(Vec::len).sum();
        assert_eq!(self.map.len(), total, "{}: len", self.label);
        assert_eq!(self.map.is_empty(), total == 0, "{}: is_empty", self.label);
        assert!(
            self.map.len() <= self.map.capacity().entries,
            "{}: len is above capacity",
            self.label
        );
        assert!(
            self.map.stash_len() <= self.map.capacity().stash_entries,
            "{}: stash_len is above stash_entries",
            self.label
        );
    }

    fn check_key(&self, key: u64) {
        assert_eq!(
            sorted_values(&self.map, key),
            sorted_model(&self.model, key),
            "{}: key {key:#x}",
            self.label
        );
    }

    fn check_all(&self) {
        for &key in &self.keys {
            self.check_key(key);
        }
        self.check_counts();
    }

    /// Inserts `value` under `key`. If the result is `Full`, the model is unchanged.
    fn insert(&mut self, key: u64, value: u64) -> Result<(), Error> {
        let result = self.map.insert(&Key(key), &Val(value));
        match result {
            Ok(()) => {
                self.model.entry(key).or_default().push(value);
                self.trace.push(Outcome::Inserted);
            }
            Err(Error::Full) => self.trace.push(Outcome::Full),
            Err(e) => panic!("{}: insert {key:#x}/{value:#x}: {e:?}", self.label),
        }
        self.check_key(key);
        self.check_counts();
        result
    }

    /// Inserts `value` under `key` through `insert_with`, whose callback does what `write` says.
    /// Only a committed value changes the map. On `Full` the callback must not have run.
    fn insert_with(&mut self, key: u64, value: u64, write: Write) {
        quiet_write_panics();
        let mut called = false;
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.map.insert_with(&Key(key), || {
                called = true;
                match write {
                    Write::Commit => Ok((Val(value), value)),
                    Write::Fail => Err("write failed"),
                    Write::Panic => panic_any(WritePanic),
                }
            })
        }));
        let label = &self.label;
        match (write, result) {
            (_, Ok(Err(InsertWithError::Full))) => {
                assert!(!called, "{label}: insert_with called write on Full");
                self.trace.push(Outcome::Full);
            }
            (Write::Commit, Ok(Ok(returned))) => {
                assert_eq!(
                    returned, value,
                    "{label}: insert_with returns write's result"
                );
                self.model.entry(key).or_default().push(value);
                self.trace.push(Outcome::Inserted);
            }
            (Write::Fail, Ok(Err(InsertWithError::Write("write failed")))) => {
                self.trace.push(Outcome::RolledBack);
            }
            (Write::Panic, Err(payload)) if payload.is::<WritePanic>() => {
                self.trace.push(Outcome::RolledBack);
            }
            (write, result) => panic!(
                "{label}: insert_with {key:#x}/{value:#x} {write:?}: {:?}",
                result.map_err(|_| "another panic")
            ),
        }
        self.check_key(key);
        self.check_counts();
    }

    fn get(&mut self, key: u64) {
        let got = sorted_values(&self.map, key);
        assert_eq!(
            got,
            sorted_model(&self.model, key),
            "{}: get_all {key:#x}",
            self.label
        );
        self.trace.push(Outcome::Values(got));
    }

    fn remove(&mut self, key: u64, value: u64) {
        let found = self.model.get(&key).is_some_and(|vs| vs.contains(&value));
        let result = self.map.remove_one(&Key(key), &Val(value)).unwrap();
        assert_eq!(
            result, found,
            "{}: remove_one {key:#x}/{value:#x}",
            self.label
        );
        if found {
            take_one(&mut self.model, key, value);
            if self.removed.len() == REMOVED_CAP {
                self.removed.swap_remove(0);
            }
            self.removed.push((key, value));
        }
        self.trace.push(Outcome::Removed(result));
        self.check_key(key);
        self.check_counts();
    }

    fn replace(&mut self, key: u64, old: u64, new: u64) {
        let found = self.model.get(&key).is_some_and(|vs| vs.contains(&old));
        let result = self
            .map
            .replace_one(&Key(key), &Val(old), &Val(new))
            .unwrap();
        assert_eq!(
            result, found,
            "{}: replace_one {key:#x}/{old:#x}",
            self.label
        );
        if found {
            take_one(&mut self.model, key, old);
            self.model.entry(key).or_default().push(new);
        }
        self.trace.push(Outcome::Replaced(result));
        self.check_key(key);
        self.check_counts();
    }

    /// A key or value that exceeds the width produces only an error and leaves the map unchanged.
    fn reject_wide(&mut self) {
        let key_wide = self.key_bits < 64;
        let value_wide = self.value_bits < 64;
        if !key_wide && !value_wide {
            return;
        }
        let wide_key = key_wide && (!value_wide || self.rng.below(2) == 0);
        let (key, value, expected) = if wide_key {
            (
                1u64 << self.key_bits,
                self.pick_value(),
                Error::KeyTooWide {
                    key_bits: self.key_bits,
                },
            )
        } else {
            (
                self.pick_key(),
                1u64 << self.value_bits,
                Error::ValueTooWide {
                    value_bits: self.value_bits,
                },
            )
        };
        let fresh = self.pick_value();
        let result = match self.rng.below(3) {
            0 => self.map.insert(&Key(key), &Val(value)).map(|_| ()),
            1 => self.map.remove_one(&Key(key), &Val(value)).map(|_| ()),
            _ => self
                .map
                .replace_one(&Key(key), &Val(value), &Val(fresh))
                .map(|_| ()),
        };
        assert_eq!(result, Err(expected), "{}: wide input", self.label);
        self.trace.push(Outcome::Rejected(expected));
        self.check_counts();
        if !wide_key {
            self.check_key(key);
        }
    }

    /// Prefetches present keys, absent keys, and keys wider than the width. The result must be
    /// unaffected.
    fn prefetch_some(&mut self) {
        for _ in 0..3 {
            let key = match self.prefetch_rng.below(3) {
                0 => {
                    let i = self.prefetch_rng.below(self.keys.len());
                    self.keys[i]
                }
                1 => self.prefetch_rng.next_u64() & mask(self.key_bits),
                _ if self.key_bits < 64 => 1u64 << self.key_bits,
                _ => u64::MAX,
            };
            self.map.prefetch(&Key(key));
        }
    }

    fn step(&mut self) {
        if self.prefetch {
            self.prefetch_some();
        }
        match self.rng.below(100) {
            0..=34 => {
                // Sometimes a removed pair is reinserted. If the insert succeeds, remove it from
                // the list.
                if !self.removed.is_empty() && self.rng.below(4) == 0 {
                    let i = self.rng.below(self.removed.len());
                    let (key, value) = self.removed[i];
                    if self.insert(key, value).is_ok() {
                        self.removed.swap_remove(i);
                    }
                } else {
                    let key = self.pick_key();
                    let value = self.pick_value();
                    match self.rng.below(8) {
                        0..=3 => {
                            let _ = self.insert(key, value);
                        }
                        4 | 5 => self.insert_with(key, value, Write::Commit),
                        6 => self.insert_with(key, value, Write::Fail),
                        _ => self.insert_with(key, value, Write::Panic),
                    }
                }
            }
            35..=49 => {
                let key = self.pick_key();
                self.get(key);
            }
            50..=69 => {
                let key = self.pick_key();
                // Mix values that are in the model with values that may not be.
                let value = if self.rng.below(2) == 0 {
                    self.existing_or_pool(key)
                } else {
                    self.pick_value()
                };
                self.remove(key, value);
            }
            70..=84 => {
                let key = self.pick_key();
                let old = if self.rng.below(2) == 0 {
                    self.existing_or_pool(key)
                } else {
                    self.pick_value()
                };
                let new = self.pick_value();
                self.replace(key, old, new);
            }
            85..=92 => self.reject_wide(),
            _ => {
                let key = self.pick_key();
                self.get(key);
            }
        }
    }
}

/// Runs `OPS` operations while matching the reference model, and returns the record of operation
/// results.
fn run_model(fitted: Fitted, spread: Spread, seed: u64, prefetch: bool) -> Vec<Outcome> {
    let mut run = Run::new(fitted, spread, seed, prefetch);
    for i in 0..OPS {
        run.step();
        // A full comparison is expensive, so do it only once every 256 operations.
        if i % 256 == 255 {
            run.check_all();
        }
    }
    run.check_all();
    run.trace
}

#[test]
fn model_random_ops() {
    for (i, fitted) in fitted_configs().into_iter().enumerate() {
        let front_bits = front_bits_bound(fitted.config.key_bits);
        assert!(front_bits >= 3, "{fitted:?}");
        // Run twice: uniform keys, and keys piled into a few front buckets.
        let spreads = [Spread::Uniform, Spread::FewFronts { front_bits }];
        for (j, spread) in spreads.into_iter().enumerate() {
            let seed = 0x5EED ^ ((i as u64) << 8) ^ j as u64;
            run_model(fitted, spread, seed, false);
        }
    }
}

/// Fills the same front bucket group until `Full`, then removes everything in random order. After
/// every removal it compares all remaining keys with the model, so it also checks values promoted
/// from the back buckets.
fn full_then_drain_one(config: Config, seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let front_bits = front_bits_bound(config.key_bits);
    let low_bits = config.key_bits - front_bits;
    let front = rng.next_u64() & mask(front_bits);
    // Candidate keys that differ only in the low bits within the same front bucket, and candidate
    // values.
    let lows: Vec<u64> = (0..24).map(|_| rng.next_u64() & mask(low_bits)).collect();
    let values: Vec<u64> = (0..4)
        .map(|_| rng.next_u64() & mask(config.value_bits))
        .collect();
    let mut map: BreadcrumbMultimap<Key, Val> = BreadcrumbMultimap::new(config).unwrap();

    // Insert until the group is full.
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    let mut full_key = None;
    for _ in 0..map.capacity().entries * 4 + 64 {
        let key = (front << low_bits) | lows[rng.below(lows.len())];
        let value = values[rng.below(values.len())];
        match map.insert(&Key(key), &Val(value)) {
            Ok(()) => pairs.push((key, value)),
            Err(Error::Full) => {
                full_key = Some(key);
                break;
            }
            Err(e) => panic!("{config:?}: unexpected {e:?}"),
        }
    }
    let full_key = full_key.unwrap_or_else(|| panic!("{config:?}: the front group never filled"));
    assert_eq!(map.len(), pairs.len(), "{config:?}: len after fill");

    let mut model = group(&pairs);
    let mut keys: Vec<u64> = pairs.iter().map(|p| p.0).collect();
    keys.sort_unstable();
    keys.dedup();

    // `insert_with` finds no slot either, and does not call `write`.
    let result = map.insert_with(&Key(full_key), || -> Result<(Val, ()), ()> {
        panic!("{config:?}: insert_with called write on a full map")
    });
    assert_eq!(result, Err(InsertWithError::Full), "{config:?}");
    assert_eq!(map.len(), pairs.len(), "{config:?}: len after Full");
    for &k in &keys {
        assert_eq!(
            sorted_values(&map, k),
            sorted_model(&model, k),
            "{config:?}"
        );
    }

    rng.shuffle(&mut pairs);
    for (step, &(key, value)) in pairs.iter().enumerate() {
        assert_eq!(
            map.remove_one(&Key(key), &Val(value)),
            Ok(true),
            "{config:?}: remove step {step}"
        );
        assert!(take_one(&mut model, key, value));
        for &k in &keys {
            assert_eq!(
                sorted_values(&map, k),
                sorted_model(&model, k),
                "{config:?}: key {k:#x} after remove step {step}"
            );
        }
        assert_eq!(map.len(), pairs.len() - step - 1, "{config:?}: len");
    }
    assert!(map.is_empty());

    // After removing everything, the same group can be filled again.
    map.insert(&Key(keys[0]), &Val(values[0])).unwrap();
    assert_eq!(sorted_values(&map, keys[0]), vec![values[0]]);
}

#[test]
fn full_then_drain() {
    let cases: [(u32, usize, u32); 3] = [(8, 8 << 10, 20), (64, 16 << 10, 28), (0, 16 << 10, 36)];
    for (i, (value_bits, memory_bytes, key_bits)) in cases.into_iter().enumerate() {
        let config = Config::new(key_bits, value_bits, memory_bytes);
        full_then_drain_one(config, 0xD2A1 + i as u64);
    }
}

/// `insert_with` stores duplicate values like `insert`. A key too wide is rejected before `write`
/// runs, and a value too wide is rejected after it, with the reserved slot removed.
#[test]
fn insert_with_duplicates_and_width_errors() {
    let config = Config::new(28, 13, 16 << 10);
    let mut map: BreadcrumbMultimap<Key, Val> = BreadcrumbMultimap::new(config).unwrap();
    let key = 0x0ab_cdef;
    for _ in 0..3 {
        assert_eq!(
            map.insert_with(&Key(key), || Ok::<_, ()>((Val(9), ()))),
            Ok(())
        );
    }
    map.insert(&Key(key), &Val(9)).unwrap();
    assert_eq!(sorted_values(&map, key), [9; 4]);
    assert_eq!(map.remove_one(&Key(key), &Val(9)), Ok(true));
    assert_eq!(sorted_values(&map, key), [9; 3]);

    let wide = map.insert_with(&Key(1 << 28), || -> Result<(Val, ()), ()> {
        panic!("write called for a key too wide")
    });
    assert_eq!(wide, Err(InsertWithError::KeyTooWide { key_bits: 28 }));
    let mut called = false;
    let wide = map.insert_with(&Key(key), || {
        called = true;
        Ok::<_, ()>((Val(1 << 13), ()))
    });
    assert!(called);
    assert_eq!(wide, Err(InsertWithError::ValueTooWide { value_bits: 13 }));
    assert_eq!(sorted_values(&map, key), [9; 3]);
    assert_eq!(map.len(), 3);
}

/// Inserts and reads the maximum key and value. A key or value one bit wider must produce an error
/// and leave the map unchanged.
fn check_edges(config: Config) {
    let max_key = mask(config.key_bits);
    let max_value = mask(config.value_bits);
    let mut map: BreadcrumbMultimap<Key, Val> = BreadcrumbMultimap::new(config).unwrap();

    map.insert(&Key(max_key), &Val(max_value)).unwrap();
    assert_eq!(sorted_values(&map, max_key), vec![max_value], "{config:?}");
    assert_eq!(map.len(), 1);

    if config.key_bits < 64 {
        let wide = 1u64 << config.key_bits;
        let expected = Error::KeyTooWide {
            key_bits: config.key_bits,
        };
        assert_eq!(map.insert(&Key(wide), &Val(0)), Err(expected), "{config:?}");
        assert_eq!(map.get_all(&Key(wide)).err(), Some(expected), "{config:?}");
    }
    if config.value_bits < 64 {
        let wide = 1u64 << config.value_bits;
        let expected = Error::ValueTooWide {
            value_bits: config.value_bits,
        };
        assert_eq!(
            map.insert(&Key(max_key), &Val(wide)),
            Err(expected),
            "{config:?}"
        );
        assert_eq!(
            map.remove_one(&Key(max_key), &Val(wide)),
            Err(expected),
            "{config:?}"
        );
    }
    // A rejected operation changes nothing.
    assert_eq!(map.len(), 1, "{config:?}");
    assert_eq!(sorted_values(&map, max_key), vec![max_value], "{config:?}");
}

#[test]
fn width_boundaries() {
    // 10-bit keys: given the smallest memory, this fits 3 front bits and 1 remainder bit.
    let min_bytes = match Config::new(10, 16, 1).capacity() {
        Err(ConfigError::MemoryTooSmall { min_bytes, .. }) => min_bytes,
        other => panic!("expected MemoryTooSmall: {other:?}"),
    };
    check_edges(Config::new(10, 16, min_bytes));

    // 0-bit values: the only value is 0.
    check_edges(Config::new(24, 0, 64 << 10));

    // 64-bit values: u64::MAX is stored as is.
    check_edges(Config::new(24, 64, 64 << 10));

    // 64-bit keys: the remainder is chosen in 1-bit steps, so even 1 GiB is completely filled with
    // 64-bit keys.
    check_edges(Config::new(64, 8, 1 << 30));
}

/// Checks that a configuration is rejected. These are the errors raised when the key width does not
/// fit the memory.
fn assert_rejected(config: Config) {
    let result = BreadcrumbMultimap::<Key, Val>::new(config);
    assert!(
        matches!(
            &result,
            Err(ConfigError::KeyBits { .. }
                | ConfigError::KeyBitsDoNotFit { .. }
                | ConfigError::MemoryTooSmall { .. })
        ),
        "{config:?} was not rejected: {result:?}"
    );
    assert!(config.capacity().is_err(), "{config:?}");
}

#[test]
fn config_contract() {
    for fitted in fitted_configs() {
        let config = fitted.config;
        let map: BreadcrumbMultimap<Key, Val> = BreadcrumbMultimap::new(config).unwrap();
        // The capacity computed from the configuration equals the capacity of the built map.
        assert_eq!(config.capacity().unwrap(), map.capacity(), "{config:?}");
        assert!(
            map.capacity().memory_bytes <= config.memory_bytes,
            "{config:?}"
        );
        assert!(map.capacity().stash_entries > 0, "{config:?}");
        assert!(
            map.capacity().entries > map.capacity().stash_entries,
            "{config:?}"
        );
        assert_eq!(map.len(), 0);
        assert!(map.is_empty());

        // A key width one bit wider or narrower either fills the memory completely or is rejected
        // when the map is built.
        for key_bits in [config.key_bits - 1, config.key_bits + 1] {
            let other = Config::new(key_bits, config.value_bits, config.memory_bytes);
            match other.capacity() {
                Ok(capacity) => assert!(capacity.memory_bytes <= config.memory_bytes),
                Err(_) => assert_rejected(other),
            }
        }
    }
}

/// Checks that errors have a `Display` message and implement `std::error::Error`.
fn assert_error<E: std::error::Error>(e: &E) {
    assert!(!e.to_string().is_empty(), "empty message for {e:?}");
}

#[test]
fn errors_have_messages_and_real_errors_match() {
    let config_errors = [
        ConfigError::KeyBits { key_bits: 9 },
        ConfigError::KeyBitsDoNotFit {
            key_bits: 20,
            narrower: Some(19),
            wider: None,
        },
        ConfigError::ValueBits { value_bits: 65 },
        ConfigError::MemoryTooSmall {
            memory_bytes: 1,
            min_bytes: 4096,
        },
    ];
    for e in &config_errors {
        assert_error(e);
    }
    let errors = [
        Error::Full,
        Error::KeyTooWide { key_bits: 17 },
        Error::ValueTooWide { value_bits: 8 },
    ];
    for e in &errors {
        assert_error(e);
    }
    let write_failed = InsertWithError::Write(ConfigError::ValueBits { value_bits: 65 });
    for e in [
        InsertWithError::Full,
        InsertWithError::KeyTooWide { key_bits: 17 },
        InsertWithError::ValueTooWide { value_bits: 8 },
        write_failed,
    ] {
        assert_error(&e);
    }
    // The callback's error is the source, not part of the message.
    let source = std::error::Error::source(&write_failed).expect("the callback error");
    assert_eq!(source.to_string(), "value_bits 65 exceeds 64");

    // Also check the errors that the real API produces.
    assert!(matches!(
        Config::new(24, 8, 1).capacity(),
        Err(ConfigError::MemoryTooSmall { .. })
    ));
    assert!(matches!(
        Config::new(24, 65, 64 << 10).capacity(),
        Err(ConfigError::ValueBits { value_bits: 65 })
    ));
    assert!(matches!(
        Config::new(65, 8, 64 << 10).capacity(),
        Err(ConfigError::KeyBits { key_bits: 65 })
    ));
    assert!(matches!(
        Config::new(9, 8, 64 << 10).capacity(),
        Err(ConfigError::KeyBits { key_bits: 9 })
    ));
    let map_err = BreadcrumbMultimap::<Key, Val>::new(Config::new(9, 8, 64 << 10))
        .err()
        .unwrap();
    assert_error(&map_err);

    let config = Config::new(24, 8, 64 << 10);
    let mut map: BreadcrumbMultimap<Key, Val> = BreadcrumbMultimap::new(config).unwrap();
    let key_bits = config.key_bits;
    let key_err = map.insert(&Key(1u64 << key_bits), &Val(0)).unwrap_err();
    assert_eq!(key_err, Error::KeyTooWide { key_bits });
    assert_error(&key_err);
    let value_err = map.insert(&Key(0), &Val(1u64 << 8)).unwrap_err();
    assert_eq!(value_err, Error::ValueTooWide { value_bits: 8 });
    assert_error(&value_err);
}

#[test]
fn prefetch_is_pure() {
    let fitted = fitted_configs()
        .into_iter()
        .find(|f| {
            f.config.value_bits == 16
                && f.config.key_bits == 28
                && f.config.memory_bytes == 64 << 10
        })
        .expect("16-bit values, 28-bit keys, 64 KiB fit");
    let front_bits = front_bits_bound(fitted.config.key_bits);
    let seed = 0x0BAD_5EED;
    for spread in [Spread::Uniform, Spread::FewFronts { front_bits }] {
        // Run the same operation sequence once without prefetch and once with prefetch mixed in.
        let plain = run_model(fitted, spread, seed, false);
        let hinted = run_model(fitted, spread, seed, true);
        assert_eq!(
            plain, hinted,
            "{fitted:?} {spread:?}: prefetch changed results"
        );
    }
}

fn assert_fused<I: FusedIterator>(_: &I) {}

#[test]
fn iterator_contract() {
    let config = Config::new(24, 16, 64 << 10);
    let mut map: BreadcrumbMultimap<Key, Val> = BreadcrumbMultimap::new(config).unwrap();
    for v in [5u64, 1, 9, 5] {
        map.insert(&Key(42), &Val(v)).unwrap();
    }

    // After it ends, it keeps returning only `None`.
    let mut values = map.get_all(&Key(42)).unwrap();
    assert_fused(&values);
    let mut first: Vec<u64> = values.by_ref().map(|v| v.0).collect();
    for _ in 0..3 {
        assert!(values.next().is_none());
    }
    first.sort_unstable();
    assert_eq!(first, vec![1, 5, 5, 9]);

    // Collecting twice gives the same multiset.
    assert_eq!(sorted_values(&map, 42), first);

    // The iterator of a key with no values is also empty and fused.
    let mut none = map.get_all(&Key(7)).unwrap();
    assert_fused(&none);
    for _ in 0..3 {
        assert!(none.next().is_none());
    }

    // Reading only part and dropping the iterator leaves the map unchanged.
    {
        let mut partial = map.get_all(&Key(42)).unwrap();
        let _ = partial.next();
    }
    assert_eq!(sorted_values(&map, 42), first);
    assert_eq!(map.len(), 4);
}

#[test]
fn map_and_config_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<BreadcrumbMultimap<Key, Val>>();
    assert_send_sync::<Config>();
    assert_send_sync::<Capacity>();
    assert_send_sync::<Error>();
    assert_send_sync::<ConfigError>();
}

/// The key distribution of a growable map.
#[derive(Clone, Copy, Debug)]
enum GrowKeys {
    /// Spread evenly over the whole key space.
    Uniform,
    /// Piled into a narrow range with equal high bits (one segment, and the first few fronts within
    /// it).
    Crowded,
    /// A few keys have very many values.
    Hot,
}

fn grow_key(rng: &mut SplitMix64, key_bits: u32, keys: GrowKeys) -> u64 {
    match keys {
        GrowKeys::Uniform => rng.next_u64() & mask(key_bits),
        GrowKeys::Crowded => rng.next_u64() & mask(key_bits.saturating_sub(10).max(10)),
        GrowKeys::Hot => (rng.below(6) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) & mask(key_bits),
    }
}

/// Runs random operations on a growable map and compares with the reference model every time. Mixes
/// insert, remove, value update, per-key remove, lookup, batch lookup, conditional removal, and
/// full iteration. `Full` is allowed only when there is a memory cap or when keys are piled up.
fn grow_model_run(config: ResizableConfig, keys: GrowKeys, seed: u64, ops: usize) {
    let what = format!("{config:?} {keys:?} seed {seed}");
    let mut map: ResizableMultimap<Key, Val> = ResizableMultimap::new(config).unwrap();
    let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    let mut rng = SplitMix64::new(seed);
    let vmask = mask(config.value_bits);
    let mut live: Vec<(u64, u64)> = Vec::new();
    let full_allowed = config.max_memory_bytes.is_some() || !matches!(keys, GrowKeys::Uniform);
    let empty_bytes = map.memory_bytes();
    let mut peak_bytes = empty_bytes;
    for op in 0..ops {
        let roll = rng.below(1000);
        if roll < 600 || live.is_empty() {
            let key = grow_key(&mut rng, config.key_bits, keys);
            let value = rng.next_u64() & vmask;
            match map.insert(&Key(key), &Val(value)) {
                Ok(()) => {
                    model.entry(key).or_default().push(value);
                    live.push((key, value));
                }
                Err(Error::Full) => assert!(full_allowed, "{what}: Full at op {op}"),
                Err(Error::TooManyValues { max }) => assert_eq!(
                    model.get(&key).map_or(0, Vec::len),
                    max,
                    "{what}: TooManyValues at op {op}"
                ),
                Err(e) => panic!("{what}: {e}"),
            }
        } else if roll < 800 {
            let i = rng.below(live.len());
            let (key, value) = live.swap_remove(i);
            assert_eq!(map.remove_one(&Key(key), &Val(value)), Ok(true), "{what}");
            assert!(take_one(&mut model, key, value));
        } else if roll < 850 {
            let i = rng.below(live.len());
            let (key, old) = live[i];
            let new = rng.next_u64() & vmask;
            assert_eq!(
                map.replace_one(&Key(key), &Val(old), &Val(new)),
                Ok(true),
                "{what}"
            );
            let vals = model.get_mut(&key).unwrap();
            let at = vals.iter().position(|&v| v == old).unwrap();
            vals[at] = new;
            live[i].1 = new;
        } else if roll < 860 {
            let key = live[rng.below(live.len())].0;
            let expected = model.remove(&key).map_or(0, |v| v.len());
            assert_eq!(map.remove_all(&Key(key)), Ok(expected), "{what}");
            live.retain(|&(k, _)| k != key);
        } else if roll < 960 {
            let key = if rng.below(2) == 0 {
                live[rng.below(live.len())].0
            } else {
                grow_key(&mut rng, config.key_bits, keys)
            };
            let mut got: Vec<u64> = map.get_all(&Key(key)).unwrap().map(|v| v.0).collect();
            got.sort_unstable();
            assert_eq!(got, sorted_model(&model, key), "{what}: get_all at op {op}");
            assert_eq!(map.count(&Key(key)), Ok(got.len()));
        } else if roll < 990 {
            let batch: Vec<Key> = (0..17)
                .map(|_| Key(live[rng.below(live.len())].0))
                .collect();
            let mut got: Vec<Vec<u64>> = vec![Vec::new(); batch.len()];
            map.get_many(&batch, |i, v| got[i].push(v.0)).unwrap();
            for (i, k) in batch.iter().enumerate() {
                got[i].sort_unstable();
                assert_eq!(got[i], sorted_model(&model, k.0), "{what}: get_many");
            }
        }
        // Conditional removal and full iteration are heavy, so do them only at fixed intervals.
        if op % 5_000 == 4_999 {
            // Remove about 1/16 using the low 4 bits of the value, so the map keeps growing.
            let doomed = rng.below(16) as u64;
            let removed = map.retain(|_, v| v.0 % 16 != doomed);
            let before = live.len();
            live.retain(|&(_, v)| v % 16 != doomed);
            assert_eq!(removed, before - live.len(), "{what}: retain");
            model = group(&live);
        }
        if op % 1_500 == 1_499 {
            let mut all = Vec::new();
            map.for_each(|k, v| all.push((k.0, v.0)));
            all.sort_unstable();
            let mut want = live.clone();
            want.sort_unstable();
            assert_eq!(all, want, "{what}: for_each at op {op}");
        }
        assert_eq!(map.len(), live.len(), "{what}: len at op {op}");
        peak_bytes = peak_bytes.max(map.memory_bytes());
    }
    // With uncapped uniform inserts, segments are rebuilt and memory grows, so this test sees
    // operations during a rebuild.
    if config.max_memory_bytes.is_none() && matches!(keys, GrowKeys::Uniform) {
        assert!(
            peak_bytes > empty_bytes,
            "{what}: the map never grew (empty {empty_bytes}, peak {peak_bytes}, live {})",
            live.len()
        );
    }
    let mut all = Vec::new();
    map.for_each(|k, v| all.push((k.0, v.0)));
    all.sort_unstable();
    live.sort_unstable();
    assert_eq!(all, live, "{what}: final");
}

#[test]
fn growable_model_random_ops() {
    let mut seed = 0x6A09_E667_F3BC_C909u64;
    for (key_bits, value_bits, segment_bits, growth_step) in [
        (20u32, 13u32, 2u32, 8u32),
        (20, 0, 0, 1),
        (36, 32, 4, 8),
        (36, 64, 3, 64),
        (56, 7, 2, 16),
        (64, 32, 4, 4),
    ] {
        for limited in [false, true] {
            for keys in [GrowKeys::Uniform, GrowKeys::Crowded, GrowKeys::Hot] {
                if limited && !matches!(keys, GrowKeys::Uniform) {
                    continue;
                }
                let mut config = ResizableConfig::new(key_bits, value_bits);
                config.segment_bits = segment_bits;
                config.growth_step = growth_step;
                // The cap is three times the empty map size, so operations reach it.
                if limited {
                    let empty = ResizableMultimap::<Key, Val>::new(config)
                        .unwrap()
                        .memory_bytes();
                    config.max_memory_bytes = Some(3 * empty);
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                // Piled keys have many values per key and make each operation expensive, so run
                // fewer. Uniform keys insert enough, even in the widest configuration (16
                // segments), to grow past the initial size.
                let ops = if matches!(keys, GrowKeys::Uniform) {
                    40_000
                } else {
                    4_000
                };
                grow_model_run(config, keys, seed, ops);
            }
        }
    }
}
