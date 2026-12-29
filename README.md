# breadcrumb-multimap

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024_edition-dea584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)

A compact, exact multimap from fixed-width keys to fixed-width values, built
for a cache index: the key is a fingerprint of the cache key, and the value is
a small disk location.

It uses the **breadcrumb filter (BCF)** bucket layout — front and back buckets
with promotion on delete, an overflow stash, and SIMD lookups. Keys are stored
exactly, so two stored keys never collide; a full map reports `Error::Full`
instead of silently dropping or corrupting an entry.

The crate builds its own memory once, in one allocation, and never grows the
fixed-size map. Creating it writes no memory: an all-zero bucket header reads
as empty, so the operating system commits pages as entries arrive.

## Why

A cache server needs an index that answers "where is this key's record?" from
RAM alone, for billions of keys, without keeping the keys themselves. This
crate is that index: a fingerprint-to-location multimap that fits a whole
cache's worth of entries in a fixed RAM budget, with exact keys, batched
prefetching lookups, and no allocation after construction.

## Install

The crate is not published to crates.io. Depend on it by path or git:

```toml
[dependencies]
breadcrumb-multimap = { git = "https://github.com/kkimdev/breadcrumb-multimap" }
```

It builds on stable Rust (edition 2024).

## Quick start

The map stores your own key and value types through `BitRepr`. The crate
implements `BitRepr` for no type, so the bit layout is always written in your
code.

```rust
use breadcrumb_multimap::{BitRepr, BreadcrumbMultimap, Config};

/// A 64-bit hash of the cache key. The map uses its top `num_bits` bits.
struct Fingerprint(u64);

impl BitRepr for Fingerprint {
    fn to_bits(&self, num_bits: u32) -> u64 {
        self.0 >> (64 - num_bits)
    }
    fn from_bits(bits: u64, num_bits: u32) -> Self {
        Fingerprint(bits << (64 - num_bits))
    }
}

/// A disk location.
struct DiskOffset(u32);

impl BitRepr for DiskOffset {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        u64::from(self.0)
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        DiskOffset(bits as u32)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 40-bit keys, 16-bit values, up to 1 GiB of memory.
    let config = Config::new(40, 16, 1 << 30);
    let mut map: BreadcrumbMultimap<Fingerprint, DiskOffset> =
        BreadcrumbMultimap::new(config)?;

    let fp = Fingerprint(0xdead_beef_cafe_0000);
    map.insert(&fp, &DiskOffset(100))?;
    for offset in map.get_all(&fp)? {
        // Check the disk record at `offset.0`.
        let _ = offset;
    }
    map.replace_one(&fp, &DiskOffset(100), &DiskOffset(160))?; // data moved
    map.remove_one(&fp, &DiskOffset(160))?; // data evicted
    Ok(())
}
```

Runnable versions are in `examples/`: `basic`, `custom_struct`,
`update_values`, and `handle_errors`. Run one with:

```sh
cargo run --example basic
```

## API

- `BreadcrumbMultimap`, `Config`, `Capacity`, `ConfigError`, `Error`, `Values`,
  and `BitRepr` make up the fixed-size map.
- `ResizableMultimap`, `ResizableConfig`, and `ResizableValues` make up a map
  that sizes itself (see [Growing map](#growing-map)).
- Per key: `insert`, `insert_with`, `get_all`, `remove_one`, `replace_one`,
  `contains_key`, `count`, and `remove_all`.
- Reserve, then write: `insert_with(&key, write)` takes a slot for the key
  first, then calls `write`, which returns the value and a result to pass
  through. The value goes straight into the reserved slot. On `Full`, `write`
  never runs; if `write` returns an error or panics, the slot is removed and
  the map is as before. Use it when producing the value has a side effect,
  such as writing the record the value points to, that must not happen when
  the map is full.
- Whole map: `for_each`, `retain`, `clear`, `len`, `is_empty`, `stash_len`,
  and `capacity`.
- Batched lookups: `get_many(&keys, f)` calls `f(index, value)` for every
  value of every key, in key order, and prefetches ahead. `prefetch(&key)`
  asks the CPU to load the key's cache lines without reading the map; call it
  a few keys ahead in a loop over known keys. It never changes results.

Behavior to rely on:

- **Values are a multiset.** A key keeps every value inserted for it,
  duplicates included, in no particular order. `remove_one` and `replace_one`
  act on one matching copy and return whether they found one.
- **Widths and memory are chosen at run time.** `Config::new(key_bits,
  value_bits, memory_bytes)` takes keys of 10 to 64 bits and values of 0 to 64
  bits. The map is the largest one that fits in `memory_bytes` and uses at
  least 99 percent of it. `Config::capacity()` reports
  `Capacity { entries, stash_entries, memory_bytes }` before anything is
  allocated, and `capacity()` reports the same for a built map.
- **The map allocates once in `new` and never grows.** Creating it writes no
  memory: an all-zero bucket header reads as empty, so the operating system
  commits pages as entries arrive.
- **Key width is checked.** A width too narrow for the memory makes `new`
  return `ConfigError::KeyBitsDoNotFit` with the nearest wider width. A budget
  smaller than the smallest map returns `ConfigError::MemoryTooSmall`.
- **No silent truncation.** A key or value wider than its width returns
  `Error::KeyTooWide` or `Error::ValueTooWide`; `get_many` returns
  `Error::BatchKeyTooWide` after delivering the values of earlier keys. A full
  map returns `Error::Full` and is left unchanged.
- **Round trips are checked.** In debug builds, every value read is converted
  back with `to_bits` and compared, so a `from_bits` that does not invert
  `to_bits` panics.
- **Spread key bits over all `key_bits` bits.** The map picks the front bucket
  from the key's top bits. A key type that fills only the low bits uses a small
  part of the buckets and returns `Error::Full` long before
  `capacity().entries`. For a hash, take its top `num_bits` bits, as above.

When you store fingerprints of longer keys, an absent key can match a stored
fingerprint with probability about `len() / 2^key_bits`. Verify the full key on
disk before using a returned value.

## Capacity bounds

A key whose front bucket and two back buckets are full goes to a stash shared
by the whole map, and `insert` returns `Error::Full` only once the stash is
full. With uniformly random keys that happens at about 98 to 99 percent of
`capacity().entries`. There is no guaranteed level below which `Error::Full`
never occurs.

For uniformly hashed keys, `capacity().entries_within(p)` is the largest entry
count at which `Error::Full` has probability at most `p`. A cache that keeps
`len()` at or below it, with removals that do not depend on the key hash (FIFO
or LRU eviction), rarely sees `Error::Full`. The bound is computed from the
configuration alone, without building a map. It does not cover keys that
crowd a few buckets, or one key with hundreds of values: all bucket groups
share the stash, so these fill it much earlier. If that can happen, also watch
`stash_len()`: once it reaches `capacity().stash_entries`, every insert that
needs the stash returns `Error::Full`. Start evicting before that, and still
handle `Error::Full`: in a large map, tens of thousands of entries that crowd
the same few buckets can cause it earlier.

## Growing map

`ResizableMultimap` has the same keys, values, and errors, but no fixed memory
budget. It starts small, grows as entries are inserted, and shrinks as they
are removed. Resizing is incremental: each insert, `remove_one`, or
`replace_one` does a bounded share of it, and no operation copies the whole
map.

```rust
use breadcrumb_multimap::{ResizableConfig, ResizableMultimap};

// 40-bit keys, 32-bit values, default segments and growth step.
let mut map: ResizableMultimap<Fingerprint, DiskOffset> =
    ResizableMultimap::new(ResizableConfig::new(40, 32))?;
map.insert(&fp, &DiskOffset(100))?;
println!("{} entries in {} bytes", map.len(), map.memory_bytes());
```

Change only the `ResizableConfig` fields you need:

| Field | Default | Meaning |
|---|---|---|
| `segment_bits` | 8, at most `key_bits - 10` | The map has `2^segment_bits` segments, each resized on its own |
| `growth_step` | 8 | A segment grows or shrinks by `1 + 1/growth_step` at a time, 1 to 64 |
| `initial_entries` | 0 | Presize for this many entries; segments never shrink below it |
| `max_memory_bytes` | none | Segments do not grow past this total; a full segment returns `Error::Full` |

Guidance:

- **Presize when the peak size is known.** Most of the cost of a growable map
  comes from growing from empty. Presizing with `initial_entries` removes it,
  at the price of never shrinking below that size. When the entry count is
  known, a fixed `BreadcrumbMultimap` is the smallest and fastest choice.
- **Idle rebuilds.** A map that is mostly read can keep a rebuilding segment's
  old map for a long time. `rebuild_step(max_fronts)` moves up to `max_fronts`
  front buckets and returns the number of segments still rebuilding; call it
  when idle until it returns 0. `rebuilding_segments()` reports the same count.
- **Spreading scans.** To scan a large map over time, call
  `for_each_in_segment(i, f)` or `retain_in_segment(i, keep)` for each `i` in
  `0..segments()`.
- **Values per key.** A key holds at most `MAX_VALUES_PER_KEY` (128) values;
  one more returns `Error::TooManyValues` and leaves the map unchanged.
- **Memory limit.** `ResizableMultimap::new` returns
  `ConfigError::MemoryTooSmall` if the initial segments would exceed
  `max_memory_bytes`. A shrink allocates its smaller map before freeing the
  old one, so it can exceed the limit by one segment until the old map is
  freed.
- **Empty footprint.** Each segment starts with its own buckets and stash, so
  an empty map with 256 segments uses about 1.7 MB with 40-bit keys and
  32-bit values. Use fewer segments for small maps, at the cost of larger
  single rebuilds.
- **Fixed key width.** `key_bits` does not change as the map grows, so the
  false positive rate for fingerprint keys rises with the entry count.

## Hardware

CPU-specific code is selected once, when the map is created, so lookups and
inserts never check CPU features again. Each fast path has a scalar path that
gives the same results.

| Operation | x86-64 | arm64 | Other |
|---|---|---|---|
| Plane compare | AVX2, runtime detection | NEON | scalar |
| Field compare | SWAR | SWAR | SWAR |
| Separator select | BMI2 `pdep`, runtime detection | scalar | scalar |
| Prefetch | `prefetcht0` | `prfm pldl1keep` | none |

The layout assumes 64-byte cache lines. On CPUs with 128-byte lines, two
headers share one line; results are unchanged. On AMD Zen 1 and Zen 2, `pdep`
is microcoded and slow; the map does not detect this.

## Known limits

- Lookups in maps much larger than the CPU cache are limited by memory
  latency. Use `prefetch` or `get_many` in batched lookups.
- Inserts are slower when an entry's record (the remainder bits beyond the
  first 8, plus the value) is not a whole number of bytes.
- The stash is shared by every bucket group. One hot key or crowded bucket
  can use all or much of it, after which other overflowing groups get
  `Error::Full`. `stash_len()` shows how much is in use.
- A bucket holds at most 64 entries.

## Tests

```sh
cargo test
```

Run `cargo doc --open` for the full API documentation.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

<!-- Built and tested with stable Rust. Extracted as a standalone crate from
     the OpenKache server's record-location index, where it maps a key
     fingerprint to candidate on-disk locations. -->
