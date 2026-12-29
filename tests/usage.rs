//! Usage scenarios that use only the public API. They drive the map the same way an external crate
//! would. Each scenario runs separately, and the map is allocated only once, in `new()`.

use bilge::prelude::*;
use breadcrumb_multimap::{
    BitRepr, BreadcrumbMultimap, Config, Error, ResizableConfig, ResizableMultimap,
};

/// The value width is 14 bits. It must equal the bit count of `Location`.
const VALUE_BITS: u32 = 14;
/// The memory given to the map. The map is built so that it does not exceed this size.
const MEMORY_BYTES: usize = 1 << 20;

/// The key: a fingerprint taken from the hash of a cache key. The key width is chosen by
/// `fit_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fingerprint(u64);

impl BitRepr for Fingerprint {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0
    }

    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        Fingerprint(bits)
    }
}

/// The value: a segment number (11 bits) and a bucket number (3 bits) packed into 14 bits.
/// Fields are laid out from the low bits in declaration order, so `segment_id` is the low 11 bits
/// and `bucket_number` is the high 3 bits.
#[bitsize(14)]
#[derive(FromBits, DebugBits, Clone, Copy, PartialEq, Eq)]
struct Location {
    segment_id: u11,
    bucket_number: u3,
}

impl BitRepr for Location {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        u14::from(*self).value() as u64
    }

    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        Location::from(u14::new(bits as u16))
    }
}

fn location(segment_id: u16, bucket_number: u8) -> Location {
    Location::new(u11::new(segment_id), u3::new(bucket_number))
}

/// A configuration with a 32-bit key width, a 14-bit value width, and 1 MiB of memory.
fn fit_config() -> Config {
    Config::new(32, VALUE_BITS, MEMORY_BYTES)
}

fn new_map() -> BreadcrumbMultimap<Fingerprint, Location> {
    BreadcrumbMultimap::new(fit_config()).unwrap()
}

/// Checks that the values of `key` form the same multiset as `expected`. Order is ignored.
fn assert_values(map: &BreadcrumbMultimap<Fingerprint, Location>, key: u64, expected: &[Location]) {
    let mut actual: Vec<u16> = map
        .get_all(&Fingerprint(key))
        .unwrap()
        .map(|v| u14::from(v).value())
        .collect();
    let mut expected: Vec<u16> = expected.iter().map(|v| u14::from(*v).value()).collect();
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected, "values of key {key:#05x}");
}

#[test]
fn insert_and_read_all_values_of_a_key() {
    let mut map = new_map();
    map.insert(&Fingerprint(0x010), &location(1, 0)).unwrap();
    map.insert(&Fingerprint(0x010), &location(2, 3)).unwrap();
    map.insert(&Fingerprint(0x010), &location(3, 7)).unwrap();
    map.insert(&Fingerprint(0x800), &location(9, 1)).unwrap();

    assert_values(
        &map,
        0x010,
        &[location(1, 0), location(2, 3), location(3, 7)],
    );
    assert_values(&map, 0x800, &[location(9, 1)]);
    assert_values(&map, 0x011, &[]);
}

#[test]
fn replace_one_moves_a_location() {
    let mut map = new_map();
    map.insert(&Fingerprint(0x010), &location(1, 0)).unwrap();
    map.insert(&Fingerprint(0x010), &location(2, 3)).unwrap();

    // A segment was moved by compaction. Keep the slot and change only the value.
    assert_eq!(
        map.replace_one(&Fingerprint(0x010), &location(2, 3), &location(2, 5)),
        Ok(true)
    );
    assert_values(&map, 0x010, &[location(1, 0), location(2, 5)]);
}

#[test]
fn remove_one_evicts_a_location() {
    let mut map = new_map();
    map.insert(&Fingerprint(0x010), &location(1, 0)).unwrap();
    map.insert(&Fingerprint(0x010), &location(2, 3)).unwrap();
    map.insert(&Fingerprint(0x010), &location(3, 7)).unwrap();

    assert_eq!(
        map.remove_one(&Fingerprint(0x010), &location(1, 0)),
        Ok(true)
    );
    assert_eq!(
        map.remove_one(&Fingerprint(0x010), &location(1, 0)),
        Ok(false)
    );
    assert_values(&map, 0x010, &[location(2, 3), location(3, 7)]);
}

#[test]
fn a_full_bucket_group_spills_into_the_stash() {
    let config = fit_config();
    let mut map = new_map();
    // Inserting the same fingerprint repeatedly fills that key's front bucket and its two back
    // buckets (about 100 slots together), and the stash receives the rest.
    let values: Vec<Location> = (0..600).map(|i| location(i, 0)).collect();
    for value in &values {
        map.insert(&Fingerprint(0x000), value).unwrap();
    }
    assert_values(&map, 0x000, &values);

    // A fingerprint with a different front bucket is unaffected. The top bit is the front index, so
    // set only that bit.
    let other = 1u64 << (config.key_bits - 1);
    map.insert(&Fingerprint(other), &location(1, 1)).unwrap();
    assert_values(&map, other, &[location(1, 1)]);

    // `Full` happens only when the stash is also full. A failed insert changes nothing.
    let mut inserted = map.len();
    while map.insert(&Fingerprint(0x000), &location(1, 2)) != Err(Error::Full) {
        inserted += 1;
        assert!(inserted < 1_000_000, "the stash never filled");
    }
    assert!(inserted > 1000, "Full came after only {inserted} entries");
    assert_eq!(map.len(), inserted);
    assert_values(&map, other, &[location(1, 1)]);
}

#[test]
fn keys_wider_than_key_bits_are_rejected() {
    let config = fit_config();
    let mut map = new_map();
    assert_eq!(
        map.insert(&Fingerprint(1u64 << config.key_bits), &location(1, 0)),
        Err(Error::KeyTooWide {
            key_bits: config.key_bits
        })
    );
}

/// A map whose size is not fixed in advance. It starts small and empty, grows by itself as entries
/// are added, and shrinks again when they are removed. The default 256 segments make even an empty
/// map about 1 MB, so this small example reduces the segments to 16.
#[test]
fn a_growable_map_grows_and_shrinks_with_its_entries() {
    let mut config = ResizableConfig::new(36, VALUE_BITS);
    config.segment_bits = 4;
    let mut map: ResizableMultimap<Fingerprint, Location> = ResizableMultimap::new(config).unwrap();
    let empty = map.memory_bytes();
    let key = |i: u64| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 28;
    for i in 0..100_000u64 {
        map.insert(
            &Fingerprint(key(i)),
            &location((i % 2048) as u16, (i % 8) as u8),
        )
        .unwrap();
    }
    assert_eq!(map.len(), 100_000);
    let full = map.memory_bytes();
    assert!(full > 4 * empty);
    let values: Vec<Location> = map.get_all(&Fingerprint(key(77))).unwrap().collect();
    assert_eq!(values, [location(77, 77 % 8)]);
    for i in 0..95_000u64 {
        let removed = map.remove_one(
            &Fingerprint(key(i)),
            &location((i % 2048) as u16, (i % 8) as u8),
        );
        assert_eq!(removed, Ok(true));
    }
    assert_eq!(map.len(), 5_000);
    assert!(map.memory_bytes() * 3 < full);
}

/// Checks with `for_each` that the model and the map hold the same `(key, value)` pairs.
fn sorted_entries(entries: &mut Vec<(u64, u16)>) -> Vec<(u64, u16)> {
    entries.sort_unstable();
    std::mem::take(entries)
}

fn model_entries(model: &std::collections::BTreeMap<u64, Vec<u16>>) -> Vec<(u64, u16)> {
    let mut all: Vec<(u64, u16)> = model
        .iter()
        .flat_map(|(&k, vals)| vals.iter().map(move |&v| (k, v)))
        .collect();
    all.sort_unstable();
    all
}

fn loc_bits(l: Location) -> u16 {
    u14::from(l).value()
}

/// Compares full iteration, per-key operations, conditional removal, and clearing against the model
/// on a fixed map.
#[test]
fn fixed_map_iterates_counts_retains_and_clears() {
    let mut map = new_map();
    let mut model: std::collections::BTreeMap<u64, Vec<u16>> = Default::default();
    let mut x = 7u64;
    for i in 0..20_000u64 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Spread 3,000 keys evenly over the 32-bit key space. Each key has several values.
        let key = ((x >> 40) % 3_000).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        let value = location((i % 2048) as u16, (i % 8) as u8);
        map.insert(&Fingerprint(key), &value).unwrap();
        model.entry(key).or_default().push(loc_bits(value));
    }
    let mut seen = Vec::new();
    map.for_each(|k, v| seen.push((k.0, loc_bits(v))));
    assert_eq!(sorted_entries(&mut seen), model_entries(&model));

    let key = *model.keys().next().unwrap();
    assert_eq!(map.count(&Fingerprint(key)), Ok(model[&key].len()));
    assert_eq!(map.contains_key(&Fingerprint(key)), Ok(true));
    let absent = (0..)
        .map(|k: u64| k << 20)
        .find(|k| !model.contains_key(k))
        .unwrap();
    assert_eq!(map.contains_key(&Fingerprint(absent)), Ok(false));
    assert_eq!(
        map.remove_all(&Fingerprint(key)),
        Ok(model.remove(&key).unwrap().len())
    );
    assert_eq!(map.count(&Fingerprint(key)), Ok(0));

    // Keep only the positions whose segment number (low 11 bits) is even.
    let removed = map.retain(|_, v| v.segment_id().value() % 2 == 0);
    let before: usize = model.values().map(Vec::len).sum();
    for vals in model.values_mut() {
        vals.retain(|&b| (b & 0x7ff) % 2 == 0);
    }
    model.retain(|_, vals| !vals.is_empty());
    let after: usize = model.values().map(Vec::len).sum();
    assert_eq!(removed, before - after);
    assert_eq!(map.len(), after);
    map.for_each(|k, v| seen.push((k.0, loc_bits(v))));
    assert_eq!(sorted_entries(&mut seen), model_entries(&model));

    let capacity = map.capacity();
    map.clear();
    assert!(map.is_empty());
    assert_eq!(map.capacity(), capacity);
    map.for_each(|_, _| panic!("a cleared map has no entries"));
    map.insert(&Fingerprint(1), &location(1, 1)).unwrap();
    assert_eq!(map.count(&Fingerprint(1)), Ok(1));
}

/// Checks the same operations on a growable map, including while a rebuild is in progress.
/// Iteration visits each entry exactly once.
#[test]
fn growable_map_iterates_counts_retains_and_clears_during_rebuilds() {
    let mut config = ResizableConfig::new(36, VALUE_BITS);
    config.segment_bits = 4;
    let mut map: ResizableMultimap<Fingerprint, Location> = ResizableMultimap::new(config).unwrap();
    let empty = map.memory_bytes();
    let mut model: std::collections::BTreeMap<u64, Vec<u16>> = Default::default();
    let mut x = 9u64;
    let mut seen = Vec::new();
    for i in 0..60_000u64 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let key = x >> 28;
        let value = location((i % 2048) as u16, (i % 8) as u8);
        map.insert(&Fingerprint(key), &value).unwrap();
        model.entry(key).or_default().push(loc_bits(value));
        if i % 7_919 == 0 {
            map.for_each(|k, v| seen.push((k.0, loc_bits(v))));
            assert_eq!(
                sorted_entries(&mut seen),
                model_entries(&model),
                "after {i}"
            );
        }
    }
    let key = *model.keys().nth(17).unwrap();
    assert_eq!(map.count(&Fingerprint(key)), Ok(model[&key].len()));
    assert_eq!(
        map.remove_all(&Fingerprint(key)),
        Ok(model.remove(&key).unwrap().len())
    );
    assert_eq!(map.contains_key(&Fingerprint(key)), Ok(false));

    let removed = map.retain(|_, v| v.bucket_number().value() == 0);
    let before: usize = model.values().map(Vec::len).sum();
    for vals in model.values_mut() {
        vals.retain(|&b| b >> 11 == 0);
    }
    model.retain(|_, vals| !vals.is_empty());
    let after: usize = model.values().map(Vec::len).sum();
    assert_eq!(removed, before - after);
    assert_eq!(map.len(), after);
    map.for_each(|k, v| seen.push((k.0, loc_bits(v))));
    assert_eq!(sorted_entries(&mut seen), model_entries(&model));

    map.clear();
    assert!(map.is_empty());
    assert_eq!(map.memory_bytes(), empty);
    map.insert(&Fingerprint(3), &location(3, 3)).unwrap();
    assert_eq!(map.count(&Fingerprint(3)), Ok(1));
}

/// `get_many` passes each key's values, equal to `get_all`, in key order. If a key is too wide, it
/// passes all values of the preceding keys and then returns an error carrying that position.
#[test]
fn get_many_matches_get_all_in_key_order() {
    let mut map = new_map();
    let mut config = ResizableConfig::new(32, VALUE_BITS);
    config.segment_bits = 4;
    let mut grow: ResizableMultimap<Fingerprint, Location> =
        ResizableMultimap::new(config).unwrap();
    let key = |i: u64| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
    for i in 0..5_000u64 {
        let value = location((i % 2048) as u16, (i % 8) as u8);
        map.insert(&Fingerprint(key(i % 1_500)), &value).unwrap();
        grow.insert(&Fingerprint(key(i % 1_500)), &value).unwrap();
    }
    // Mix present keys and absent keys (1,500 and above).
    let keys: Vec<Fingerprint> = (0..2_000u64)
        .map(|i| Fingerprint(key(i * 7 % 2_000)))
        .collect();
    let expected: Vec<(usize, u16)> = keys
        .iter()
        .enumerate()
        .flat_map(|(i, k)| {
            let mut vals: Vec<u16> = map.get_all(k).unwrap().map(loc_bits).collect();
            vals.sort_unstable();
            vals.into_iter().map(move |v| (i, v))
        })
        .collect();
    for which in 0..2 {
        let mut got = Vec::new();
        if which == 0 {
            map.get_many(&keys, |i, v| got.push((i, loc_bits(v))))
                .unwrap();
        } else {
            grow.get_many(&keys, |i, v| got.push((i, loc_bits(v))))
                .unwrap();
        }
        assert!(got.windows(2).all(|w| w[0].0 <= w[1].0), "key order");
        got.sort_unstable();
        assert_eq!(got, expected);
    }
    let mut bad = keys[..20].to_vec();
    bad[10] = Fingerprint(1 << 40);
    let before: Vec<(usize, u16)> = expected.iter().copied().filter(|&(i, _)| i < 10).collect();
    assert!(!before.is_empty());
    for which in 0..2 {
        let mut got = Vec::new();
        let result = if which == 0 {
            map.get_many(&bad, |i, v| got.push((i, loc_bits(v))))
        } else {
            grow.get_many(&bad, |i, v| got.push((i, loc_bits(v))))
        };
        assert_eq!(
            result,
            Err(Error::BatchKeyTooWide {
                index: 10,
                key_bits: 32
            })
        );
        got.sort_unstable();
        assert_eq!(got, before, "every key before the bad one");
    }
}
