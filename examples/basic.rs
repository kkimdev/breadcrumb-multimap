//! The simplest usage. Inserts and reads back a cache key's hash as the key and a disk location as
//! the value.

use std::hash::{DefaultHasher, Hash, Hasher};

use breadcrumb_multimap::{BitRepr, BreadcrumbMultimap, Config};

/// Key: the 64-bit hash of a cache key. The map stores the top `num_bits` bits of the hash.
///
/// The map picks a bucket from the top bits of the key, so storing only the low bits of the hash
/// would use only some of the buckets.
#[derive(Debug)]
struct Fingerprint(u64);

impl Fingerprint {
    fn of(cache_key: &str) -> Self {
        let mut hasher = DefaultHasher::new();
        cache_key.hash(&mut hasher);
        Fingerprint(hasher.finish())
    }
}

impl BitRepr for Fingerprint {
    fn to_bits(&self, num_bits: u32) -> u64 {
        self.0 >> (64 - num_bits)
    }
    fn from_bits(bits: u64, num_bits: u32) -> Self {
        Fingerprint(bits << (64 - num_bits))
    }
}

/// Value: a disk location.
#[derive(Debug)]
struct DiskOffset(u32);

impl BitRepr for DiskOffset {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0 as u64
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        DiskOffset(bits as u32)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A 32-bit key width is a common width for a cache key fingerprint. 16-bit values, 1 MiB of
    // memory.
    let config = Config::new(32, 16, 1 << 20);
    let capacity = config.capacity()?;
    println!("key width: {} bits", config.key_bits);
    println!(
        "max entries: {}, memory: {} bytes",
        capacity.entries, capacity.memory_bytes
    );
    let mut map: BreadcrumbMultimap<Fingerprint, DiskOffset> = BreadcrumbMultimap::new(config)?;

    // The same key can hold multiple values.
    let key = Fingerprint::of("user:42");
    map.insert(&key, &DiskOffset(100))?;
    map.insert(&key, &DiskOffset(200))?;
    println!("stored entries: {}", map.len());

    // Values come out regardless of insertion order.
    for offset in map.get_all(&key)? {
        println!("value: {}", offset.0);
    }

    // A key that is absent yields no values.
    let missing = Fingerprint::of("user:7");
    println!(
        "number of values for user:7: {}",
        map.get_all(&missing)?.count()
    );
    Ok(())
}
