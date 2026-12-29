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

## Paper

This crate implements, as an exact multimap, the layout of the breadcrumb
filter (BCF):

> Andrew Krapivin, Aaditya Rangarajan, Alex Conway, Martín Farach-Colton,
> Rob Johnson, Prashant Pandey. [<img src="assets/pdf.svg" width="14" height="14" alt=""> **Breadcrumb Filters: Fast Fully Featured
> Filters.**](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf))
> *Proceedings of the ACM on Management of Data* (SIGMOD) 4(1),
> Article 15, 2026. <https://doi.org/10.1145/3786629>

The paper's BCF is an *enumerable filter*: it stores fingerprints, so a query
can have false positives. This crate keeps the same bucket layout but stores
every key bit exactly, which removes false positives entirely — what a filter
would call a fingerprint is here the low remainder bits of a key that is
stored in full, and the value beside it is stored with it.

### Techniques borrowed, and where they stop

| Technique | Paper / source | In this crate |
|---|---|---|
| Front-yard / backyard hash table | [<img src="assets/pdf.svg" width="14" height="14" alt=""> Iceberg hashing](https://doi.org/10.1145/3625817) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://arxiv.org/pdf/2109.04548))<br>[<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF](https://doi.org/10.1145/3786629) §3.1 ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf)) | Yes — single-choice front buckets, a much smaller backyard |
| Prefix invariant (keep the smallest fingerprints in front) | [<img src="assets/pdf.svg" width="14" height="14" alt=""> Prefix filter](https://doi.org/10.14778/3523210.3523211) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://www.vldb.org/pvldb/vol15/p1311-even.pdf))<br>[<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF §3.1](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf)) | Yes, on the 6-bit mini field: a front bucket keeps the smallest minis, overflow has `mini ≥ front max` |
| CRUMB hashing (uniform back-pointer via `log C` crumb bits + 1 choice bit) | [<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF §3.2](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf)) | Yes — `C = 8` fronts per back group, tag = `crumb << 1 \| choice` (4 bits) in back slots |
| Total-collision / front-yard collision property | [<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF §3.2](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf)) (generalizes the cuckoo filter’s XOR trick) | Yes — all items of one front share the same two back buckets |
| Mini-filter buckets (mini-bucket index + remainder, unary metadata) | [<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF §3.4](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf))<br>[<img src="assets/pdf.svg" width="14" height="14" alt=""> VQF](https://doi.org/10.1145/3448016.3452841) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://par.nsf.gov/servlets/purl/10504742)) lineage | Yes — 64 mini-buckets per bucket, unary `0…01` separator metadata in one `u128` |
| Minimum-of-two-choice backyard placement | [<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF §3.1](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf)) | Yes — emptier of the two back buckets wins |
| Quotient filter run layout (occupied / runend / offset bitmaps, rank–select) | [<img src="assets/pdf.svg" width="14" height="14" alt=""> Quotient filter](https://doi.org/10.14778/2350229.2350275) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](http://www.vldb.org/pvldb/vol5/p1627_michaelabender_vldb2012.pdf)) / RSQF | The overflow **stash** is an exact RSQF ([`src/rsqf.rs`](src/rsqf.rs)) |
| Promotion on delete (back/stash → front) | [<img src="assets/pdf.svg" width="14" height="14" alt=""> BCF §3.2](https://doi.org/10.1145/3786629) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://prashantpandey.github.io/assets/pdf/uploads/sigmod26_bread.pdf)) (the part the prefix filter lacks) | Yes — smallest-mini overflow entry lifts into a freed front slot |
| Cuckoo displacement on overflow | [<img src="assets/pdf.svg" width="14" height="14" alt=""> Cuckoo filter](https://doi.org/10.1145/2674005.2674994) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://conferences.sigcomm.org/co-next/2014/CoNEXT_papers/p75.pdf)) | Only inside the backyard: `make_back_room` moves one entry to its other back candidate when both choices are full |
| Waterfall addressing / incremental per-segment resize | [<img src="assets/pdf.svg" width="14" height="14" alt=""> Iceberg hashing](https://doi.org/10.1145/3625817) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://arxiv.org/pdf/2109.04548)) | `ResizableMultimap` resizes per segment, one front per mutating operation, old+new maps coexist |
| Fastrange partitioning (non-power-of-two front count) | [<img src="assets/pdf.svg" width="14" height="14" alt=""> Lemire, Fast Random Integer Generation in an Interval](https://doi.org/10.1145/3230636) ([<img src="assets/pdf.svg" width="14" height="14" alt=""> PDF](https://arxiv.org/pdf/1805.10941)) | `Geometry::split` — the front count is any integer, so `memory_bytes` is filled to within one front bucket (≥ 99%) |
| Chernoff / large-deviation bound for `Full` | — (own analysis, [`src/full_risk.rs`](src/full_risk.rs)) | `Capacity::entries_within(p)` |

Not implemented, deliberately: filter merging, counting filters, and the
paper's AVX-512 mini-filter encoding. Buckets here fit in one 64-byte cache
line by construction (metadata + remainder head), searched with AVX2/NEON
byte planes or SWAR words, with a scalar path giving identical results.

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

## How it works

### Overview

A key of `key_bits` bits is split (by fastrange partitioning, so the front
count need not be a power of two) into three fields, all of which are stored:

```
key ──► [ front bucket index | 6-bit mini field | remainder ]
```

- **Front bucket** — single-choice hashing. Almost every operation touches
  only this one bucket, which fits in a single 64-byte cache line.
- **Mini field (6 bits, 64 mini-buckets)** — slots inside a bucket are grouped
  by mini value. The group's *prefix invariant* is on this field: a front
  bucket always holds the entries with the smallest minis that hash to it.
- **Remainder** — the remaining key bits. Only the low `min(R, 8)` bits sit in
  the bucket header (the "byte plane" SIMD compares); any suffix bits go in
  front of the value in the slot record and are checked only for candidates.

When a front bucket is full, its lowest-priority entry (largest mini) spills
to the **backyard**: one of two back buckets chosen by minimum-of-two-choice
hashing. All entries of one front bucket share the same two back buckets
(front-yard collision property), and each back slot carries a 4-bit tag —
1 choice bit + a 3-bit *crumb* (`front mod 8`) — from which the owning front
bucket is recoverable. Back buckets are shared by groups of `C = 8` fronts.

If both back buckets are full, the entry goes to a shared overflow **stash**:
an exact RSQF (rank-select quotient filter) keyed by `(quotient, remainder)`,
where the quotient is derived from the front bucket and the high mini bits.
Only when the stash is full too does `insert` return `Error::Full` — with
uniform keys that is at about 98–99% of `capacity().entries`. The map is
unchanged on failure: room is checked before anything moves.

On delete, the prefix invariant is restored by **promotion**: the overflowed
entry with the smallest mini (back or stash) lifts into the freed front slot.
Because overflow entries are findable (same two back buckets; stash quotients
in mini order), promotion searches at most those locations, never the whole
map.

### Bucket layout

Each bucket is a mini-filter of at most 64 slots:

- **Metadata** — unary over the 64 minis: one `0` per slot, each mini's run
  ending in a `1` separator. Separator *m* sits at `(slots in minis ≤ m) + m`,
  so insert/remove is one bit shift in a register, no unpacking. Metadata is
  `64 + slot count` bits and fits one `u128` (hence the 64-slot cap).
- **Head plane** — concatenated low remainder bits (`head_bits = min(R, 8)`
  per slot). At 8 bits this is a byte array that AVX2 (32 B) or NEON (16 B)
  compares in one instruction; narrower heads are compared several fields at
  a time with SWAR. A lookup compares heads first, then the suffix and tag
  only for matching candidates.
- **Value area** — per slot, `[suffix | value]` packed at `record_bits`
  stride, immediately after the header inside the same bucket block.

Slot count is whatever fits the 64-byte header: 49 when the head is 8 bits,
up to 64 when the remainder is narrower. A bucket therefore costs exactly one
cache line to probe.

### Insert, step by step

1. Split the key into `(front f, mini m, remainder r)`, check widths.
2. If front `f` has a free slot, insert there (grouped by mini).
3. Else pick the emptier of `f`'s two back buckets (`back_room`). If both are
   full, try `make_back_room`: move one entry occupying them to *its* other
   back candidate (cuckoo-style displacement, bounded to that entry's two
   candidates — no kicking chains).
4. If the new entry's mini is ≥ the front's largest mini, it goes straight to
   back/stash. Otherwise the front's last (largest-mini) slot is evicted to
   back/stash and the new entry takes its front slot — keeping the prefix
   invariant. Stash insertion happens first; on stash-full nothing changed.
5. Reserve-then-write (`insert_with`) takes the slot first, then runs the
   caller's write; on error/panic the slot is rolled back through the same
   promotion path as a delete.

### Lookup and delete

`get_all` scans front `f` for matching `(mini, remainder)`, then — only
speculatively, when the key's mini suggests it may have overflowed (mini at
or above a load-dependent threshold, `speculates` in [`src/raw.rs`](src/raw.rs)) —
the two back buckets (tag-filtered to front `f`) and the stash quotient run.
`prefetch` issues those cache-line requests `PREFETCH_DISTANCE` (8) keys
ahead without reading the map, and `get_many` pipelines it with a one-time
key conversion per key.

Delete mirrors insert: erase from wherever the slot is; if a full front
loses a slot, `promote` lifts the smallest-mini overflow entry (back first,
then stash) back in, restoring `overflow mini ≥ front max`.

### The stash (third tier)

The paper's filter fails when both back buckets of a group are full. Here a
third tier absorbs that: a global exact RSQF
([`src/rsqf.rs`](src/rsqf.rs)) — 64-slot blocks, each with `occupieds` and
`runends` bitmaps plus per-block `offsets`, so rank/select finish inside one
block. A key's stash key is `(quotient, remainder)` where the quotient packs
front-bucket bits and high mini bits (configurable: neighboring fronts may
share a quotient, at ~0.95% of slots, or each front gets up to 64 quotients,
at ~3.8%). Entries of one quotient form a run scanned in order; promotion
picks the first run entry belonging to front `f`, which is also the
smallest-mini one because quotients are mini-ordered. The stash is shared,
so skewed keys can drain it early — watch `stash_len()`.

### Resizing without stopping

`ResizableMultimap` splits keys by their high `segment_bits` bits into
`2^segment_bits` segments, each an independent map. A segment grows at 97%
and shrinks below 92% (of the next-smaller size), building a new map while
the old one serves lookups; each mutating operation migrates one front
(≈50 entries), so no operation copies the whole map and latency stays
bounded. New inserts always go to the new map, migrated fronts are read only
there, and the phase of each segment's size ladder is offset so segments do
not all rebuild at once.

### Capacity bound

`Capacity::entries_within(p)` answers "how many entries can I hold while
keeping P(`Full`) ≤ p?" from the configuration alone. Overflow entries
`O = Σ_f max(0, X_f − a)` over fronts `f` (multinomial counts `X_f`, front
capacity `a`) must exceed back slots + stash slots for `Full`; the bound is
a Chernoff bound on the multinomial tail, computed by a saddlepoint
(θ = 3.0 max, 40 bisection steps), and is conservative by construction. It
assumes uniform keys and no stranded back slots, and excludes non-uniform
crowding — for that, also watch `stash_len()`.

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

## References

- Krapivin et al., **Breadcrumb Filters: Fast Fully Featured Filters**,
  Proc. ACM Manag. Data (SIGMOD) 4(1), Article 15, 2026.
  <https://doi.org/10.1145/3786629> — the layout this crate implements
  (front-yard/backyard, prefix invariant, CRUMB hashing, promotion on delete).
- Bender et al., **Iceberg Hashing: Optimizing Many Hash-Table Criteria at
  Once**, J. ACM, 2023. <https://doi.org/10.1145/3625817> — front-yard/backyard
  paradigm; waterfall addressing behind `ResizableMultimap`.
- Even, Even, Morrison, **Prefix Filter: Practically and Theoretically Better
  Than Bloom**, PVLDB 15(7):1311–1323, 2022.
  <https://doi.org/10.14778/3523210.3523211> — the prefix invariant: front
  holds the smallest fingerprints, sparing most queries the backyard.
- Pandey et al., **Vector Quotient Filters: Overcoming the Time/Space
  Trade-Off in Filter Design**, SIGMOD 2021.
  <https://doi.org/10.1145/3448016.3452841> — mini-filter lineage; this crate's
  stash is a rank-select quotient filter in that tradition.
- Fan et al., **Cuckoo Filter: Practically Better Than Bloom**, CoNEXT 2014 —
  the XOR trick generalized here to the total-collision property; bounded
  displacement when both back choices are full.

Techniques with no paper above: the Chernoff/saddlepoint capacity bound in
[`src/full_risk.rs`](src/full_risk.rs), SWAR head comparisons, and
`insert_with`'s reserve-then-write slot reservation.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

<!-- Built and tested with stable Rust. Extracted as a standalone crate from
     the OpenKache server's record-location index, where it maps a key
     fingerprint to candidate on-disk locations. -->
