//! How to change and remove values in a cache. Use `replace_one` when a location moves and
//! `remove_one` when an entry is evicted.

use breadcrumb_multimap::{BitRepr, BreadcrumbMultimap, Config};

#[derive(Debug)]
struct Fingerprint(u32);

impl BitRepr for Fingerprint {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0 as u64
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        Fingerprint(bits as u32)
    }
}

#[derive(Debug, PartialEq)]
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
    let mut map: BreadcrumbMultimap<Fingerprint, DiskOffset> =
        BreadcrumbMultimap::new(Config::new(32, 16, 1 << 20))?;
    let key = Fingerprint(1);
    for offset in [5, 50, 12] {
        map.insert(&key, &DiskOffset(offset))?;
    }

    // Compaction moved the data at location 50 to 60.
    let moved = map.replace_one(&key, &DiskOffset(50), &DiskOffset(60))?;
    println!("50 -> 60 moved: {moved}");

    // The data at location 5 was evicted.
    let removed = map.remove_one(&key, &DiskOffset(5))?;
    println!("5 evicted: {removed}");

    // Removing a value that is absent returns false.
    println!("99 evicted: {}", map.remove_one(&key, &DiskOffset(99))?);

    let mut left: Vec<u32> = map.get_all(&key)?.map(|v| v.0).collect();
    left.sort_unstable();
    println!("remaining values: {left:?}");
    Ok(())
}
