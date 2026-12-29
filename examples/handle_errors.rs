//! How to handle each kind of error.

use breadcrumb_multimap::{BitRepr, BreadcrumbMultimap, Config, ConfigError, Error};

#[derive(Debug)]
struct Fingerprint(u64);

impl BitRepr for Fingerprint {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        Fingerprint(bits)
    }
}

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

type Map = BreadcrumbMultimap<Fingerprint, DiskOffset>;

fn main() {
    // 1. Configuration error: the key width must be between 10 and 64.
    if let Err(ConfigError::KeyBits { key_bits }) = Map::new(Config::new(70, 16, 1 << 20)) {
        println!("key width {key_bits} bits is not supported.");
    }

    // 2. Configuration error: a 16-bit key cannot fill 1 MiB. narrower and wider are the closest
    //    key widths that fill it.
    if let Err(ConfigError::KeyBitsDoNotFit {
        key_bits,
        narrower,
        wider,
    }) = Map::new(Config::new(16, 16, 1 << 20))
    {
        println!(
            "key width {key_bits} bits does not fit the memory. Closest key widths: narrower {narrower:?}, wider {wider:?}"
        );
    }

    // 3. Configuration error: the memory is smaller than the smallest map.
    if let Err(ConfigError::MemoryTooSmall { min_bytes, .. }) = Map::new(Config::new(20, 16, 100)) {
        println!("not enough memory. At least {min_bytes} bytes are required.");
    }

    // A 32-bit key width is enough to show the key range of Fingerprint (u64). 16-bit values, 1 MiB
    // of memory.
    let config = Config::new(32, 16, 1 << 20);
    let mut map = Map::new(config).expect("valid configuration");

    // 4. Key error: a key wider than the key width is rejected instead of being silently truncated.
    match map.insert(&Fingerprint(1u64 << config.key_bits), &DiskOffset(0)) {
        Err(Error::KeyTooWide { key_bits }) => println!("key exceeds {key_bits} bits."),
        other => println!("unexpected result: {other:?}"),
    }

    // 5. Value error: a value wider than 16 bits is also rejected.
    match map.insert(&Fingerprint(1), &DiskOffset(1 << 16)) {
        Err(Error::ValueTooWide { value_bits }) => println!("value exceeds {value_bits} bits."),
        other => println!("unexpected result: {other:?}"),
    }

    // 6. Valid input is stored as is.
    map.insert(&Fingerprint(1), &DiskOffset(1))
        .expect("valid input");
    println!("valid input stored");
}
