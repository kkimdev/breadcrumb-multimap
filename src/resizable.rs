//! Multimap that resizes itself to match its entry count (`ResizableMultimap`).
//!
//! The high `segment_bits` bits of a key select one of `2^segment_bits` segments. A segment is one
//! `RawMap` with its own back buckets and stash, and the remaining key bits are the segment's key.
//! A segment's front bucket count need not be a power of two (fastrange split in
//! `raw::Geometry::split`), so a segment can grow and shrink in small steps of `1 + 1/growth_step`.
//!
//! Resizing is done per segment, incrementally.
//! - When a segment's entry count reaches `GROW_AT_PERMILLE` of its bucket slot count, a new
//!   `RawMap` with more fronts is built and the old map is kept as `old`. When the count falls
//!   below `SHRINK_TO_PERMILLE` of the slot count of the map one step smaller, a new map with fewer
//!   fronts is built the same way.
//! - Every later insert, remove, or replace then fills `FRONTS_PER_OP` fronts of the new map in
//!   index order. The old entries for one front are collected and their headers and values written
//!   at once (`RawMap::insert_front_batch`). So the work per operation is bounded, and the whole
//!   map never stops. The old map is only read during migration (except for remove and replace) and
//!   is dropped once migration completes.
//! - Front indices follow key order (`RawMap::front_of`), so in the new map, keys in fronts below
//!   `next_front` have been migrated.
//!   - A new insert always goes to the new map regardless of migration. So the old map filling up
//!     and returning `Full` cannot happen.
//!   - A migrated key is looked up only in the new map (the old copy is ignored). A key not yet
//!     migrated is looked up in both the old and new maps.
//!   - Removing or replacing a key not yet migrated looks in the old map first. An entry removed
//!     from the old map is not migrated later.
//! - Memory grows and shrinks in segment-size units. Only segments being rebuilt hold a new map and
//!   an old map at once.
//! - When keys are spread evenly, segments have nearly the same load factor, so using the same size
//!   ladder would make them all rebuild at about the same time. That would create many old and new
//!   maps at once and make memory jump. So segment `i` uses only the front counts `MIN_FRONTS *
//!   r^(k + i / segment count)` (r = `1 + 1/growth_step`, k an integer). The step ratio is the same
//!   and only the phase differs, so utilization is unchanged, and rebuild times spread evenly over
//!   one step.
//!
//! Correctness matches `RawMap`. A key is split into a segment index and a segment key and stored
//! exactly; during migration the key is recovered from the stored position
//! (`RawMap::for_each_in_front`).

use std::collections::VecDeque;
use std::marker::PhantomData;

use crate::arch::{Cpu, Scalar, Simd};
use crate::map::{BitRepr, ConfigError, Error, fits, from_bits, pipelined, replace_one_in};
use crate::raw::{self, InsertError, RawMap, StashConfig};

/// A segment grows when its entry count reaches this fraction of its bucket slot count (in
/// permille). Inserts after growth starts go to the grown new map, and the rebuild fills at least
/// one front per insert into that segment (`migrate_step`), so the old map never fills.
/// The waste of a map with repeated inserts and removes is set by the gap between this value and
/// `SHRINK_TO_PERMILLE`.
const GROW_AT_PERMILLE: usize = 970;
/// A segment shrinks when its entry count is below this fraction (in permille) of the bucket slot
/// count of the map one step smaller. Right after growth, the load factor of the map one step
/// smaller (the old size) is `GROW_AT`, and the load factor right after shrinking is below this
/// value. Since this value is below `GROW_AT`, a segment is not shrunk right after growing or grown
/// right after shrinking; it takes about a 5% change in segment entries before it changes again.
const SHRINK_TO_PERMILLE: usize = 920;
/// Smallest front bucket count of a segment. One back group needs 8 front buckets.
const MIN_FRONTS: usize = 8;
/// Number of front buckets of the new map filled by one mutating operation. One front holds about
/// 50 entries, and this work sets the insert latency p99. The rebuild advances on every operation
/// on that segment (`migrate_step`), so there is no need to raise it when several segments are
/// rebuilding.
const FRONTS_PER_OP: usize = 1;
/// The segment stash has `2^STASH_MINI_BITS` quotients per front (`StashConfig::mini_bits`). With
/// -1, two fronts share one quotient and the stash is about 0.95% of the BCMM slots. A segment
/// grows before the first `Full` (about 100% of slots), so it does not need as much as the
/// fixed-size map default (about 3.8%).
const STASH_MINI_BITS: i32 = -1;
/// Lower bound on the quotient count of a segment stash. A small segment has a small stash, so even
/// with evenly spread keys, if one bucket group overflows, the front being rebuilt may not fit. So
/// a small segment gets more quotients per front.
const MIN_STASH_QUOTIENTS: usize = 64;

/// Upper bound on the number of values a key can hold. (public)
///
/// During a rebuild, the values of a key not yet migrated are split between the old and new maps,
/// and migrating its front merges them into the new map. If the merged count does not fit in the
/// new map the rebuild never finishes, so insert limits the combined old and new value count to
/// this number. In the smallest segment (8-9 fronts) filled to 97% with neighboring keys and with
/// the stash grown to its maximum, one key held 260-400 values, so this is about half of that. An
/// insert beyond it returns `Error::TooManyValues`.
pub const MAX_VALUES_PER_KEY: usize = 128;

/// Stash configuration for a segment with `fronts` fronts.
fn stash_for(fronts: usize) -> StashConfig {
    let quotients = |mini_bits: i32| {
        if mini_bits < 0 {
            fronts.div_ceil(1 << -mini_bits)
        } else {
            fronts << mini_bits
        }
    };
    let mut mini_bits = STASH_MINI_BITS;
    while quotients(mini_bits) < MIN_STASH_QUOTIENTS && mini_bits < 6 {
        mini_bits += 1;
    }
    StashConfig {
        mini_bits,
        ..StashConfig::DEFAULT
    }
}

/// Initial capacity of `Migration::pool` for a rebuild. The pool holds the leftover entries of the
/// one or two old fronts (a front has at most 64 slots) that overlap one new front, so this much is
/// reserved up front to avoid growing several times from scratch in each rebuild. Each rebuild has
/// its own pool. Rebuilds of several segments advance in turn per operation, so sharing one pool
/// would force discarding and rescanning every time the segment changes.
const POOL_CAPACITY: usize = 128;

/// Lower bound on the segment key width: 8 fronts (3 bits), 6 mini bits, and 1 remainder bit.
const MIN_LOCAL_KEY_BITS: u32 = 10;
/// Upper bound on the segment bit count. Keeps the segment table from growing too large.
const MAX_SEGMENT_BITS: u32 = 20;
/// Upper bound on `growth_step` (about 1.6% per step). With finer steps, several ladder steps round
/// up to the same front count, finding a step takes long, and utilization barely improves.
const MAX_GROWTH_STEP: u32 = 64;

/// Configuration of `ResizableMultimap`. (public)
///
/// Fields may be added later, so build it with `ResizableConfig::new` and change only the fields
/// you need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResizableConfig {
    /// Key width in bits, from 10 to 64.
    pub key_bits: u32,
    /// Value width in bits, from 0 to 64.
    pub value_bits: u32,
    /// The segment count is `2^segment_bits`. The default is 8 (256 segments), reduced down to
    /// `key_bits - 10` for narrow keys. More segments make each rebuild smaller (and the memory
    /// slack smaller), and make the minimum size of an empty map larger.
    pub segment_bits: u32,
    /// Grows a segment by `1 + 1/growth_step` at a time and shrinks it by the same factor. From 1
    /// to 64; the default is 8 (12.5%). Larger values give higher memory utilization and move
    /// entries more often (each entry is moved `growth_step` times on average).
    pub growth_step: u32,
    /// Expected number of entries at the start. The initial size is chosen so segments do not grow
    /// until that many entries are inserted. A segment is never shrunk below this initial size.
    pub initial_entries: usize,
    /// Upper bound on memory the map may use, in bytes. Segments that would exceed it are not
    /// grown, and when such a segment fills it returns `Error::Full`. If the initial size (the
    /// size fitted to `initial_entries`) exceeds this value, `ResizableMultimap::new` returns
    /// `ConfigError::MemoryTooSmall`. A shrinking rebuild builds the new map next to the old one
    /// first, so when no other rebuild is running the bound can be briefly exceeded by the size of
    /// one shrunk segment.
    pub max_memory_bytes: Option<usize>,
}

impl ResizableConfig {
    /// Builds the default configuration from key width and value width.
    pub fn new(key_bits: u32, value_bits: u32) -> Self {
        ResizableConfig {
            key_bits,
            value_bits,
            segment_bits: 8.min(key_bits.saturating_sub(MIN_LOCAL_KEY_BITS)),
            growth_step: 8,
            initial_entries: 0,
            max_memory_bytes: None,
        }
    }
}

/// One segment. `old` is present while it is being rebuilt. (internal)
struct Segment<C> {
    /// The map in use. New inserts always go here.
    cur: RawMap<C>,
    /// The rebuild state if a rebuild is in progress. Most segments are not rebuilding, so it is
    /// boxed to keep the segment table small.
    migration: Option<Box<Migration<C>>>,
    /// Entry count of the segment. Old copies of migrated entries are not counted.
    len: usize,
    /// Grows when the entry count reaches this value. It is `GROW_AT` of the bucket slot count of
    /// `cur`.
    grow_at: usize,
    /// Shrinks when the entry count is below this value. It is `SHRINK_TO` of the bucket slot
    /// count of the map one step smaller, or 0 if it cannot shrink further.
    shrink_below: usize,
    /// Smallest front count of this segment. It is the initial size (fitted to
    /// `ResizableConfig::initial_entries`) and the segment is never shrunk below it.
    floor: usize,
}

/// The old map and migration position of a segment being rebuilt. (internal)
struct Migration<C> {
    old: RawMap<C>,
    /// Front `next_front` of `cur` through the end is the part not yet filled. A key placed in
    /// such a front may also be in the old map. Keys in earlier fronts have all been moved to
    /// `cur`, and their leftover copies in the old map are not read.
    next_front: usize,
    /// Entries from scanned old fronts not yet put into the new front. It correctly holds entries
    /// only up to old front `pool_next_old` while `pool_valid` is true. It becomes invalid when
    /// the old map changes (remove, replace).
    pool: Vec<(u64, u64)>,
    pool_next_old: usize,
    pool_valid: bool,
}

impl<C: Cpu> Segment<C> {
    /// The old map if `key` may still be only in the old map.
    fn unmigrated(&self, key: u64) -> Option<&RawMap<C>> {
        self.migration
            .as_deref()
            .filter(|m| self.cur.front_of(key) >= m.next_front)
            .map(|m| &m.old)
    }

    /// The rebuild state if `key` may still be only in the old map.
    fn unmigrated_mut(&mut self, key: u64) -> Option<&mut Migration<C>> {
        let front = self.cur.front_of(key);
        self.migration
            .as_deref_mut()
            .filter(|m| front >= m.next_front)
    }
}

/// Result of `GrowCore::start_rebuild`. (internal)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rebuild {
    Started,
    /// This segment cannot change further in that direction (end of the ladder, or the key width
    /// does not allow it).
    Impossible,
    /// Exceeds the memory limit. It may become possible if another segment shrinks.
    OverLimit,
}

/// Resizing core for one CPU path. Keys and values are handled only as bits. (internal)
pub(crate) struct GrowCore<C> {
    segments: Vec<Segment<C>>,
    /// Indices of segments being rebuilt. They are migrated from the front of the queue.
    pending: VecDeque<usize>,
    segment_bits: u32,
    /// Segment key width: `key_bits - segment_bits`.
    local_bits: u32,
    value_bits: u32,
    growth_step: usize,
    max_memory_bytes: Option<usize>,
    memory_bytes: usize,
    /// A segment whose `grow_at` was turned off because growth could not start under the memory
    /// limit. It is turned back on when a rebuild finishes and frees memory.
    grow_blocked: Vec<usize>,
    len: usize,
    /// Buffer holding the entries to put into one new front.
    scratch: Vec<(u64, u64)>,
    /// The configuration it was built from. Used by `clear` to restore the initial state.
    config: ResizableConfig,
    cpu: C,
}

impl<C: Cpu> GrowCore<C> {
    /// If the sum of the initial sizes exceeds `max_memory_bytes`, returns
    /// `ConfigError::MemoryTooSmall` before allocating.
    fn new(config: ResizableConfig, cpu: C) -> Result<Self, ConfigError> {
        let segments = 1usize << config.segment_bits;
        let local_bits = config.key_bits - config.segment_bits;
        // Initial size: choose the front count so the expected entries fall below the growth
        // threshold. Grow only as far as the key width allows.
        let per_segment = config.initial_entries.div_ceil(segments);
        let mut core = GrowCore {
            config,
            segments: Vec::with_capacity(segments),
            pending: VecDeque::new(),
            segment_bits: config.segment_bits,
            local_bits,
            value_bits: config.value_bits,
            growth_step: config.growth_step as usize,
            max_memory_bytes: config.max_memory_bytes,
            memory_bytes: 0,
            grow_blocked: Vec::new(),
            len: 0,
            scratch: Vec::new(),
            cpu,
        };
        let floors: Vec<usize> = (0..segments)
            .map(|s| core.fronts_for(s, per_segment))
            .collect();
        if let Some(limit) = config.max_memory_bytes {
            let min_bytes = floors.iter().fold(0usize, |sum, &fronts| {
                sum.saturating_add(core.sizing(fronts).bytes)
            });
            if min_bytes > limit {
                return Err(ConfigError::MemoryTooSmall {
                    memory_bytes: limit,
                    min_bytes,
                });
            }
        }
        for (s, floor) in floors.into_iter().enumerate() {
            let map = core
                .build(floor)
                .expect("`fronts_for` returns a buildable size");
            core.memory_bytes += map.heap_bytes();
            let (grow_at, shrink_below) = core.thresholds(s, &map, floor);
            core.segments.push(Segment {
                cur: map,
                migration: None,
                len: 0,
                grow_at,
                shrink_below,
                floor,
            });
        }
        Ok(core)
    }

    /// Front count at which `entries` entries in segment `s` fall below the growth threshold.
    /// Climbs from the first step of the ladder. If the key width does not allow it, the largest
    /// step it allows. If the key width does not allow even the first step, `MIN_FRONTS`
    /// (`MIN_LOCAL_KEY_BITS` guarantees at least this).
    fn fronts_for(&self, s: usize, entries: usize) -> usize {
        let mut fronts = self.rung(s, 0).max(MIN_FRONTS);
        if self.slots_of(fronts).is_none() {
            return MIN_FRONTS;
        }
        while let Some(map_slots) = self.slots_of(fronts) {
            if entries.saturating_mul(1000) < map_slots.saturating_mul(GROW_AT_PERMILLE) {
                break;
            }
            let next = self.grown(s, fronts);
            if self.slots_of(next).is_none() {
                break;
            }
            fronts = next;
        }
        fronts
    }

    /// Bucket slot count of a segment with `fronts` fronts, or `None` if the configuration cannot
    /// be built.
    fn slots_of(&self, fronts: usize) -> Option<usize> {
        let mut config = self.raw_config(fronts);
        config.stash = None;
        raw::sizing_of(config).ok().map(|s| s.slots)
    }

    fn raw_config(&self, fronts: usize) -> raw::Config {
        raw::Config {
            fronts,
            key_bits: self.local_bits,
            value_bits: self.value_bits,
            stash: Some(stash_for(fronts)),
        }
    }

    /// Size of a segment map with `fronts` fronts. Sizes chosen by `fronts_for` and the ladder can
    /// always be built.
    fn sizing(&self, fronts: usize) -> raw::RawSizing {
        raw::sizing_of(self.raw_config(fronts)).expect("a ladder size is buildable")
    }

    fn build(&self, fronts: usize) -> Result<RawMap<C>, raw::ConfigError> {
        RawMap::new(self.raw_config(fronts), self.cpu)
    }

    /// `(grow entry count, shrink entry count)` when the map of segment `s` is `map` and its
    /// smallest front count is `floor`. See `Segment::grow_at` and `shrink_below`.
    fn thresholds(&self, s: usize, map: &RawMap<C>, floor: usize) -> (usize, usize) {
        let grow_at = map.bucket_slots() * GROW_AT_PERMILLE / 1000;
        let fronts = map.fronts();
        let smaller = self.shrunk(s, fronts).max(floor);
        let shrink_below = if smaller < fronts {
            self.slots_of(smaller)
                .map_or(0, |slots| slots * SHRINK_TO_PERMILLE / 1000)
        } else {
            0
        };
        (grow_at, shrink_below)
    }

    /// Front count of step `k` in the size ladder of segment `s`: `MIN_FRONTS * r^(k + s / segment
    /// count)` rounded up.
    fn rung(&self, s: usize, k: i64) -> usize {
        let ratio = 1.0 + 1.0 / self.growth_step as f64;
        let phase = s as f64 / self.segments_len() as f64;
        (MIN_FRONTS as f64 * ratio.powf(k as f64 + phase)).ceil() as usize
    }

    /// Ladder step index to start from near `fronts`. Starts one step below to allow for
    /// floating-point error.
    fn rung_below(&self, s: usize, fronts: usize) -> i64 {
        let ratio = 1.0 + 1.0 / self.growth_step as f64;
        let phase = s as f64 / self.segments_len() as f64;
        ((fronts as f64 / MIN_FRONTS as f64).ln() / ratio.ln() - phase).floor() as i64 - 1
    }

    /// Front count after growing segment `s` by one step. The first ladder step larger than
    /// `fronts`, growing by at least one.
    fn grown(&self, s: usize, fronts: usize) -> usize {
        let mut k = self.rung_below(s, fronts);
        while self.rung(s, k) <= fronts {
            k += 1;
        }
        self.rung(s, k).max(fronts + 1)
    }

    /// Front count after shrinking segment `s` by one step. The last ladder step smaller than
    /// `fronts`, and never below `MIN_FRONTS`.
    fn shrunk(&self, s: usize, fronts: usize) -> usize {
        let mut k = self.rung_below(s, fronts) + 2;
        while k > i64::MIN / 2 && self.rung(s, k) >= fronts {
            k -= 1;
        }
        self.rung(s, k).clamp(MIN_FRONTS, fronts)
    }

    /// Segment count. It is also used during construction, so it is computed from the
    /// configuration, not from the length of `segments`.
    fn segments_len(&self) -> usize {
        1usize << self.segment_bits
    }

    /// Converts the key `local` of segment `s` back to a key of the whole map (the inverse of
    /// `route`).
    fn full_key(&self, s: usize, local: u64) -> u64 {
        if self.segment_bits == 0 {
            local
        } else {
            ((s as u64) << self.local_bits) | local
        }
    }

    /// Passes every entry visible in segment `s` to `sink(segment key, value)`. During a rebuild,
    /// these are the entries of the new map and the entries of keys in the old map not yet
    /// migrated. Leftover copies in the old map of migrated keys are not passed.
    fn for_each_in_segment(&self, s: usize, mut sink: impl FnMut(u64, u64)) {
        let seg = &self.segments[s];
        seg.cur.for_each(&mut sink);
        if let Some(m) = seg.migration.as_deref() {
            m.old.for_each(|local, value| {
                if seg.cur.front_of(local) >= m.next_front {
                    sink(local, value);
                }
            });
        }
    }

    fn for_each(&self, mut sink: impl FnMut(u64, u64)) {
        for s in 0..self.segments.len() {
            self.for_each_in_segment(s, |local, value| sink(self.full_key(s, local), value));
        }
    }

    fn remove_all(&mut self, key: u64) -> usize {
        let (s, local) = self.route(key);
        let seg = &mut self.segments[s];
        let removed_old = seg.unmigrated_mut(local).map_or(0, |m| {
            let removed = m.old.remove_all(local);
            m.pool_valid &= removed == 0;
            removed
        });
        let removed = removed_old + seg.cur.remove_all(local);
        seg.len -= removed;
        self.len -= removed;
        self.after_change(s);
        removed
    }

    /// Removes every entry for which `keep(key, value)` is false and returns the number removed.
    /// For each segment it first collects the entries to remove and then removes them with
    /// `remove_one`. Even if removal advances or starts a rebuild, the collected entries are found
    /// again by key and value, so this is correct.
    fn retain(&mut self, mut keep: impl FnMut(u64, u64) -> bool) -> usize {
        (0..self.segments.len())
            .map(|s| self.retain_segment(s, &mut keep))
            .sum()
    }

    /// Removes every entry of segment `s` for which `keep(key, value)` is false and returns the
    /// number removed.
    fn retain_segment(&mut self, s: usize, mut keep: impl FnMut(u64, u64) -> bool) -> usize {
        let mut doomed = Vec::new();
        self.for_each_in_segment(s, |local, value| {
            let key = self.full_key(s, local);
            if !keep(key, value) {
                doomed.push((key, value));
            }
        });
        let mut removed = 0;
        for (key, value) in doomed {
            let found = self.remove_one(key, value);
            debug_assert!(found, "an enumerated entry is removable");
            removed += usize::from(found);
        }
        removed
    }

    /// Fills the new map of rebuilding segments, in queue order, up to `max_fronts` fronts, and
    /// returns the remaining rebuild count.
    fn rebuild_step(&mut self, max_fronts: usize) -> usize {
        for _ in 0..max_fronts {
            let Some(&s) = self.pending.front() else {
                break;
            };
            self.migrate_step(s);
        }
        self.pending.len()
    }

    /// Resets all segments to their initial size. Discards maps being rebuilt and grown memory.
    fn clear(&mut self) {
        *self =
            GrowCore::new(self.config, self.cpu).expect("this configuration built the map before");
    }

    /// Splits a key into `(segment index, segment key)`.
    fn route(&self, key: u64) -> (usize, u64) {
        if self.segment_bits == 0 {
            return (0, key);
        }
        let local = key & (u64::MAX >> (64 - self.local_bits));
        ((key >> self.local_bits) as usize, local)
    }

    /// Two scans for the values of `key`. The first is the old-map scan for a key not yet migrated.
    fn get(&self, key: u64) -> (Option<raw::Values<'_, C>>, raw::Values<'_, C>) {
        let (s, local) = self.route(key);
        let seg = &self.segments[s];
        const IN_RANGE: &str = "routed key is in range";
        let old = seg
            .unmigrated(local)
            .map(|old| old.get(local).expect(IN_RANGE));
        (old, seg.cur.get(local).expect(IN_RANGE))
    }

    /// Requests prefetch of what `get` will read. If a rebuild is in progress and the key is not
    /// yet migrated, `get` also reads the old map, so it requests that too. Whether a key is
    /// migrated is decided only from the key and `next_front`, so this decision reads no memory.
    fn prefetch(&self, key: u64) {
        let (s, local) = self.route(key);
        let seg = &self.segments[s];
        if let Some(old) = seg.unmigrated(local) {
            old.prefetch(local);
        }
        seg.cur.prefetch(local);
    }

    fn insert(&mut self, key: u64, value: u64) -> Result<(), Error> {
        let (s, local) = self.route(key);
        if self.has_values(s, local, MAX_VALUES_PER_KEY) {
            return Err(Error::TooManyValues {
                max: MAX_VALUES_PER_KEY,
            });
        }
        // The segment filled earlier than the threshold (keys are crowded). If growing the stash
        // twofold is cheaper than growing one step, grow the stash. Otherwise, if not rebuilding,
        // grow right away and insert into the new map. If rebuilding or the grown map would not fit
        // either, grow the stash within the limit. If none of these is possible, `Full`. The stash
        // grows only a bounded number of times, so this loop terminates.
        loop {
            match self.segments[s].cur.insert(local, value) {
                Ok(()) => break,
                Err(InsertError::Full) => {
                    // If it is full while the load is below the threshold, keys are crowded. If
                    // doubling the stash needs less memory than growing the segment one step, grow
                    // the stash. Crowded keys stay crowded in a few fronts even when the segment
                    // grows, so growing alone would make the segment very large relative to its
                    // entries.
                    let seg = &self.segments[s];
                    if seg.len < seg.grow_at && self.grow_stash_if_cheaper(s) {
                        continue;
                    }
                    let grown = self.segments[s].migration.is_none()
                        && self.start_rebuild(s, true) == Rebuild::Started;
                    if grown {
                        // If it is full while the load is below the threshold, the shrink threshold
                        // is near the current entry count, so as soon as migration finishes it
                        // would return to the size that just filled. So in this rebuild it shrinks
                        // only after entries fall by the grow-shrink gap (about 5%).
                        let seg = &mut self.segments[s];
                        seg.shrink_below = seg.shrink_below.min(retry_shrink_below(seg.len));
                    } else if !self.grow_stash(s, |_| false) {
                        return Err(Error::Full);
                    }
                }
                Err(e) => unreachable!("routed key and checked value were rejected: {e}"),
            }
        }
        self.segments[s].len += 1;
        self.len += 1;
        self.after_change(s);
        Ok(())
    }

    /// Returns `true` if the values visible under key `local` of segment `s` number `limit` or
    /// more. For a key not yet migrated, it also counts old-map values.
    ///
    /// Most keys are decided from the front header alone. In a map where values cannot overflow,
    /// the value count is at most the front slot count (at most 64), so if the sum of those bounds
    /// is below `limit`, nothing is counted. The insert re-reads the same header soon after, so
    /// there is almost no extra memory latency.
    fn has_values(&self, s: usize, local: u64, limit: usize) -> bool {
        fn count<C: Cpu>(mut values: raw::Values<'_, C>, limit: usize) -> usize {
            let mut n = 0;
            while n < limit && values.next().is_some() {
                n += 1;
            }
            n
        }
        const IN_RANGE: &str = "routed key is in range";
        let seg = &self.segments[s];
        let old = seg.unmigrated(local);
        let bound = seg
            .cur
            .values_bound(local)
            .expect(IN_RANGE)
            .saturating_add(old.map_or(0, |old| old.values_bound(local).expect(IN_RANGE)));
        if bound < limit {
            return false;
        }
        let mut n = count(seg.cur.get(local).expect(IN_RANGE), limit);
        if let Some(old) = old {
            n += count(old.get(local).expect(IN_RANGE), limit - n);
        }
        n >= limit
    }

    fn remove_one(&mut self, key: u64, target: u64) -> bool {
        let (s, local) = self.route(key);
        let seg = &mut self.segments[s];
        let removed_old = seg.unmigrated_mut(local).is_some_and(|m| {
            let removed = m.old.remove_value(local, target);
            m.pool_valid &= !removed;
            removed
        });
        let removed = removed_old || seg.cur.remove_value(local, target);
        if removed {
            seg.len -= 1;
            self.len -= 1;
        }
        self.after_change(s);
        removed
    }

    fn replace_one(&mut self, key: u64, old: u64, new: u64) -> bool {
        let (s, local) = self.route(key);
        let seg = &mut self.segments[s];
        let replaced_old = seg.unmigrated_mut(local).is_some_and(|m| {
            let replaced = replace_one_in(&mut m.old, local, old, new);
            m.pool_valid &= !replaced;
            replaced
        });
        let replaced = replaced_old || replace_one_in(&mut seg.cur, local, old, new);
        self.migrate_step(s);
        replaced
    }

    /// Work to do after a mutating operation. Advances the rebuild one step, and starts a rebuild
    /// if the changed segment passed a threshold.
    fn after_change(&mut self, s: usize) {
        self.migrate_step(s);
        let seg = &self.segments[s];
        if seg.migration.is_some() {
            return;
        }
        // If growth cannot start (key width or memory limit), the threshold is turned off so the
        // size is not recomputed on every operation. When the segment fills, `insert` tries again.
        // If the cause is the memory limit, it is turned back on when a rebuild finishes and frees
        // memory (`grow_blocked`). Shrinking is turned off only when the key width prevents it. If
        // the cause is the memory limit, it may become possible after another segment releases
        // memory, so it is retried on the next mutation. A threshold turned off by key width is
        // recomputed the next time this segment is rebuilt.
        if seg.len >= seg.grow_at {
            match self.start_rebuild(s, true) {
                Rebuild::Started => {}
                Rebuild::Impossible => self.segments[s].grow_at = usize::MAX,
                Rebuild::OverLimit => {
                    self.segments[s].grow_at = usize::MAX;
                    self.grow_blocked.push(s);
                }
            }
        } else if seg.len < seg.shrink_below && self.start_rebuild(s, false) == Rebuild::Impossible
        {
            self.segments[s].shrink_below = 0;
        }
    }

    /// Starts rebuilding segment `s` into a new map grown (`grow`) or shrunk.
    /// Does not start if the key width does not allow a larger map or the memory limit would be
    /// exceeded.
    fn start_rebuild(&mut self, s: usize, grow: bool) -> Rebuild {
        let fronts = self.segments[s].cur.fronts();
        let target = if grow {
            self.grown(s, fronts)
        } else {
            self.shrunk(s, fronts).max(self.segments[s].floor)
        };
        if target == fronts {
            return Rebuild::Impossible;
        }
        let Ok(sizing) = raw::sizing_of(self.raw_config(target)) else {
            return Rebuild::Impossible;
        };
        // Shrinking builds the new map next to the old one first, so if every segment sits at the
        // limit, none could shrink. So when no other rebuild is running, shrinking starts even if
        // it exceeds the limit. The excess is the size of one shrunk segment, and it returns below
        // the limit once the old map is dropped.
        let over_limit = self
            .max_memory_bytes
            .is_some_and(|limit| self.memory_bytes + sizing.bytes > limit);
        if over_limit && (grow || !self.pending.is_empty()) {
            return Rebuild::OverLimit;
        }
        let Ok(map) = self.build(target) else {
            return Rebuild::Impossible;
        };
        self.memory_bytes += map.heap_bytes();
        let (grow_at, shrink_below) = self.thresholds(s, &map, self.segments[s].floor);
        let seg = &mut self.segments[s];
        seg.migration = Some(Box::new(Migration {
            old: std::mem::replace(&mut seg.cur, map),
            next_front: 0,
            pool: Vec::with_capacity(POOL_CAPACITY),
            pool_next_old: 0,
            pool_valid: false,
        }));
        seg.grow_at = grow_at;
        seg.shrink_below = shrink_below;
        self.pending.push_back(s);
        Rebuild::Started
    }

    /// Does one operation's share of rebuild work. If the segment `s` changed by the operation is
    /// rebuilding, advances it; otherwise advances the segment at the front of the queue. Fills
    /// `FRONTS_PER_OP` fronts of the new map.
    ///
    /// The changed segment advances first, so a rebuilding segment fills at least one front per
    /// incoming insert. Right after growth, the new map is filled to less than the average slot
    /// count per front (the load factor of `GROW_AT` divided by the step ratio), and that slack
    /// receives far more inserts than the front count, so with even keys the rebuild finishes
    /// before the new map fills. Following queue order only, with a small segment rebuilding
    /// alongside several others, a segment at the back waited its turn and hit `Full`.
    fn migrate_step(&mut self, s: usize) {
        let target = if self.segments[s].migration.is_some() {
            s
        } else {
            match self.pending.front() {
                Some(&front) => front,
                None => return,
            }
        };
        let seg = &mut self.segments[target];
        match fill_fronts(seg, &mut self.scratch, FRONTS_PER_OP) {
            Fill::Progress => {}
            Fill::Done => {
                let migration = seg.migration.take().expect("rebuilding");
                self.memory_bytes -= migration.old.heap_bytes();
                self.finish_rebuild(target);
            }
            // Keys are crowded and the new front does not fit. Grow the stash of the new map and
            // retry on the next operation. When the rebuild finishes the old map is released, so
            // even past the memory limit it grows as far as will be released then. Growing may
            // exceed the limit by up to the old map size, and shrinking may grow until the new map
            // is no larger than the old map (a larger one would make shrinking pointless).
            // - The per-key value cap (`MAX_VALUES_PER_KEY`) means values piled on one key cannot
            //   stall growth.
            // - If shrinking cannot grow the stash further, it is canceled (`abort_shrink`). Keys
            //   crowded at the end of the key range sit at the end of the stash, and the spare
            //   slots after them barely increase even when the stash grows. A shrink that never
            //   finishes held memory and also blocked other segments from shrinking.
            // - If neither works, and the segment is at the front of the queue, send it to the back
            //   so it does not block other segments' rebuilds.
            Fill::Stuck => {
                let m = seg.migration.as_deref().expect("rebuilding");
                let shrinking = m.old.fronts() > seg.cur.fronts();
                let budget = if shrinking {
                    m.old.heap_bytes().saturating_sub(seg.cur.heap_bytes())
                } else {
                    let limit = self.max_memory_bytes.unwrap_or(usize::MAX);
                    limit
                        .saturating_add(m.old.heap_bytes())
                        .saturating_sub(self.memory_bytes)
                };
                if !self.grow_stash(target, |added| added <= budget)
                    && !(shrinking && self.abort_shrink(target))
                    && self.pending.front() == Some(&target)
                {
                    self.pending.rotate_left(1);
                }
            }
        }
    }

    /// Cleanup after the rebuild of segment `s` finished or was canceled. Removes it from the
    /// queue, and since memory was released, turns the growth threshold that was disabled by the
    /// limit back on. If it still exceeds the limit, it is turned off again on the next mutation.
    fn finish_rebuild(&mut self, s: usize) {
        let at = self.pending.iter().position(|&p| p == s);
        self.pending
            .remove(at.expect("rebuilding segments are pending"));
        for blocked in std::mem::take(&mut self.grow_blocked) {
            let seg = &mut self.segments[blocked];
            if seg.migration.is_none() {
                seg.grow_at = seg.cur.bucket_slots() * GROW_AT_PERMILLE / 1000;
            }
        }
    }

    /// Cancels a stalled shrink. Puts all visible entries back into a new map of the old size and
    /// switches to that map. If they cannot be put back, changes nothing and returns `false`.
    ///
    /// It moves a whole segment at once, so the operation takes long, and three maps briefly
    /// coexist. It happens only in segments with crowded keys. Shrinking again with the same
    /// entries would stall again, so it shrinks again only after entries fall about 5% more
    /// (`retry_shrink_below`). If keys were being removed in order, they may fit after more are
    /// removed.
    fn abort_shrink(&mut self, s: usize) -> bool {
        let fronts = self.segments[s]
            .migration
            .as_deref()
            .expect("rebuilding")
            .old
            .fronts();
        let Ok(mut map) = self.build(fronts) else {
            return false;
        };
        let mut entries = Vec::with_capacity(self.segments[s].len);
        self.for_each_in_segment(s, |key, value| entries.push((key, value)));
        for (key, value) in entries {
            while map.insert(key, value) == Err(InsertError::Full) {
                if map.grow_stash(|_| true).is_none() {
                    return false;
                }
            }
        }
        let (grow_at, shrink_below) = self.thresholds(s, &map, self.segments[s].floor);
        let seg = &mut self.segments[s];
        let old = seg.migration.take().expect("rebuilding").old;
        self.memory_bytes =
            self.memory_bytes + map.heap_bytes() - old.heap_bytes() - seg.cur.heap_bytes();
        seg.cur = map;
        seg.grow_at = grow_at;
        seg.shrink_below = shrink_below.min(retry_shrink_below(seg.len));
        self.finish_rebuild(s);
        true
    }

    /// Grows the stash of segment `s` twofold if the bytes for that are at most the bytes of
    /// growing the segment one step and it is within the memory limit.
    fn grow_stash_if_cheaper(&mut self, s: usize) -> bool {
        let cur = &self.segments[s].cur;
        let target = self.grown(s, cur.fronts());
        let Ok(sizing) = raw::sizing_of(self.raw_config(target)) else {
            return false;
        };
        let step = sizing.bytes.saturating_sub(cur.heap_bytes());
        let room = self.memory_room();
        let cur = &mut self.segments[s].cur;
        let before = cur.heap_bytes();
        let grown = cur
            .grow_stash(|added| added <= step && room.is_none_or(|room| added <= room))
            .is_some();
        self.memory_bytes = self.memory_bytes - before + cur.heap_bytes();
        grown
    }

    /// Bytes remaining until the memory limit, or `None` if there is no limit.
    fn memory_room(&self) -> Option<usize> {
        self.max_memory_bytes
            .map(|limit| limit.saturating_sub(self.memory_bytes))
    }

    /// Grows the stash of the current map of segment `s` (`RawMap::grow_stash`). Grows only if
    /// within the memory limit or if `over_limit(bytes added)` is true.
    fn grow_stash(&mut self, s: usize, over_limit: impl FnOnce(usize) -> bool) -> bool {
        let room = self.memory_room();
        let cur = &mut self.segments[s].cur;
        let before = cur.heap_bytes();
        let grown = cur
            .grow_stash(|added| room.is_none_or(|room| added <= room) || over_limit(added))
            .is_some();
        // Counted as the bytes the stash actually changed by. A grown stash can get smaller if its
        // block count is the same and the remainder is one bit narrower.
        self.memory_bytes = self.memory_bytes - before + cur.heap_bytes();
        grown
    }
}

/// Threshold for shrinking again a segment (with `len` entries) that proved to be a size it cannot
/// fit into. As with the gap between the grow and shrink thresholds, it retries only after about 5%
/// more entries are removed. Used when growing a crowded segment at low load, and when canceling a
/// stalled shrink.
fn retry_shrink_below(len: usize) -> usize {
    len * SHRINK_TO_PERMILLE / GROW_AT_PERMILLE
}

/// Result of `fill_fronts`. (internal)
enum Fill {
    Progress,
    /// All fronts of the new map are filled. The old map may be dropped.
    Done,
    /// Stopped because the next front does not fit in the new map. The map is unchanged.
    Stuck,
}

/// Fills the fronts of the new map for rebuilding segment `seg`, up to `steps`, in index order.
///
/// To fill front `t` of the new map, it collects, from the entries of the old fronts overlapping
/// the key range `[first_key_of(t), first_key_of(t + 1))` (one or two for a one-step change), only
/// the entries in that range and writes them with `RawMap::insert_front_batch` at once. Each old
/// front is scanned once. The entries of the next `t` stay in `pool`, which is discarded if the old
/// map changes. If they do not fit (`Stuck`), the map is unchanged and front `t` stays unmigrated,
/// so lookup results remain correct.
fn fill_fronts<C: Cpu>(seg: &mut Segment<C>, scratch: &mut Vec<(u64, u64)>, steps: usize) -> Fill {
    let m = seg.migration.as_deref_mut().expect("rebuilding");
    if !m.pool_valid {
        m.pool.clear();
        m.pool_next_old = 0;
    }
    // `pool` is kept invalid while it is modified below, and marked valid again only when it ends
    // correctly.
    m.pool_valid = false;
    for _ in 0..steps {
        let t = m.next_front;
        if t == seg.cur.fronts() {
            return Fill::Done;
        }
        let (lo, hi) = (seg.cur.first_key_of(t), seg.cur.first_key_of(t + 1));
        let first_old = m.old.front_of(lo as u64);
        let last_old = m.old.front_of((hi - 1) as u64);
        if first_old >= m.pool_next_old {
            m.pool.clear();
            m.pool_next_old = first_old;
        }
        while m.pool_next_old <= last_old {
            let pool = &mut m.pool;
            m.old
                .for_each_in_front(m.pool_next_old, |key, value| pool.push((key, value)));
            m.pool_next_old += 1;
        }
        scratch.clear();
        m.pool.retain(|&(key, value)| {
            let key = u128::from(key);
            if key >= hi {
                return true;
            }
            if key >= lo {
                scratch.push((key as u64, value));
            }
            false
        });
        if seg.cur.insert_front_batch(t, scratch).is_err() {
            return Fill::Stuck;
        }
        m.next_front += 1;
    }
    // Prefetches the old front the next operation will read and the new front it will fill.
    m.old.prefetch_front(m.pool_next_old);
    seg.cur.prefetch_front(m.next_front);
    m.pool_valid = true;
    if m.next_front == seg.cur.fronts() {
        Fill::Done
    } else {
        Fill::Progress
    }
}

/// Core for each CPU path. Same approach as `Engine` in `map.rs`. (internal)
enum GrowEngine {
    Simd(GrowCore<Simd>),
    Scalar(GrowCore<Scalar>),
}

/// Applies the same expression to both variants of `GrowEngine` or `GrowEngineValues`.
macro_rules! dispatch {
    ($kind:ident, $value:expr, $core:ident => $body:expr) => {
        match $value {
            $kind::Simd($core) => $body,
            $kind::Scalar($core) => $body,
        }
    };
}

/// BCF multimap that resizes itself to match its entry count. (public)
///
/// Keys, values, multimap semantics, and errors are the same as `BreadcrumbMultimap`. Memory is not
/// fixed in advance; segments grow in small steps as entries grow and shrink as they decrease.
/// Resizing is spread across inserts, removes, and replaces, so the work per operation is bounded.
/// Lookups (`get_all`, `prefetch`) do not modify the map.
pub struct ResizableMultimap<K, V> {
    core: GrowEngine,
    key_bits: u32,
    value_bits: u32,
    _types: PhantomData<fn() -> (K, V)>,
}

impl<K: BitRepr, V: BitRepr> ResizableMultimap<K, V> {
    /// Builds an empty map for `config`. Allocates the smallest map for each segment (or a map
    /// fitted to `initial_entries`).
    pub fn new(config: ResizableConfig) -> Result<Self, ConfigError> {
        Self::build(config)
    }

    fn build(config: ResizableConfig) -> Result<Self, ConfigError> {
        Self::create(config, Simd::detect())
    }

    /// Builds a map on `cpu`, or the scalar path if `None`.
    fn create(config: ResizableConfig, cpu: Option<Simd>) -> Result<Self, ConfigError> {
        let ResizableConfig {
            key_bits,
            value_bits,
            segment_bits,
            growth_step,
            ..
        } = config;
        if !(MIN_LOCAL_KEY_BITS..=64).contains(&key_bits) {
            return Err(ConfigError::KeyBits { key_bits });
        }
        if value_bits > 64 {
            return Err(ConfigError::ValueBits { value_bits });
        }
        if segment_bits > MAX_SEGMENT_BITS || key_bits - MIN_LOCAL_KEY_BITS < segment_bits {
            return Err(ConfigError::SegmentBits {
                segment_bits,
                key_bits,
            });
        }
        if !(1..=MAX_GROWTH_STEP).contains(&growth_step) {
            return Err(ConfigError::GrowthStep { growth_step });
        }
        let core = match cpu {
            Some(cpu) => GrowEngine::Simd(GrowCore::new(config, cpu)?),
            None => GrowEngine::Scalar(GrowCore::new(config, Scalar)?),
        };
        Ok(ResizableMultimap {
            core,
            key_bits,
            value_bits,
            _types: PhantomData,
        })
    }

    /// Adds one more `value` to `key`. When a segment cannot grow (key width or memory limit),
    /// `Error::Full` is returned once that segment fills. If `key` already has `MAX_VALUES_PER_KEY`
    /// values, returns `Error::TooManyValues`.
    pub fn insert(&mut self, key: &K, value: &V) -> Result<(), Error> {
        let key = self.key_to_bits(key)?;
        let value = self.value_to_bits(value)?;
        dispatch!(GrowEngine, &mut self.core, core => core.insert(key, value))
    }

    /// Returns all values of `key`, in unspecified order.
    pub fn get_all(&self, key: &K) -> Result<ResizableValues<'_, V>, Error> {
        let key = self.key_to_bits(key)?;
        Ok(self.values_of_bits(key))
    }

    /// Passes all values of `keys`, in key order, to `f(key position, value)`. Same as
    /// `BreadcrumbMultimap::get_many`.
    pub fn get_many(&self, keys: &[K], mut f: impl FnMut(usize, V)) -> Result<(), Error> {
        pipelined(
            keys,
            self.key_bits,
            |bits| dispatch!(GrowEngine, &self.core, core => core.prefetch(bits)),
            |i, bits| {
                for value in self.values_of_bits(bits) {
                    f(i, value);
                }
            },
        )
    }

    /// Values of the range-checked key bits.
    fn values_of_bits(&self, key: u64) -> ResizableValues<'_, V> {
        let raw = match &self.core {
            GrowEngine::Simd(core) => {
                let (old, cur) = core.get(key);
                GrowEngineValues::Simd(old, cur)
            }
            GrowEngine::Scalar(core) => {
                let (old, cur) = core.get(key);
                GrowEngineValues::Scalar(old, cur)
            }
        };
        ResizableValues {
            raw,
            value_bits: self.value_bits,
            _value: PhantomData,
        }
    }

    /// Removes one value equal to `value` from `key`. Returns `true` if removed.
    pub fn remove_one(&mut self, key: &K, value: &V) -> Result<bool, Error> {
        let key = self.key_to_bits(key)?;
        let target = self.value_to_bits(value)?;
        Ok(dispatch!(GrowEngine, &mut self.core, core => core.remove_one(key, target)))
    }

    /// Replaces one value equal to `old` under `key` with `new`. Returns `true` if replaced.
    pub fn replace_one(&mut self, key: &K, old: &V, new: &V) -> Result<bool, Error> {
        let key = self.key_to_bits(key)?;
        let old = self.value_to_bits(old)?;
        let new = self.value_to_bits(new)?;
        Ok(dispatch!(GrowEngine, &mut self.core, core => core.replace_one(key, old, new)))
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
        Ok(dispatch!(GrowEngine, &mut self.core, core => core.remove_all(key)))
    }

    /// Passes every `(key, value)` to `f`. Order is unspecified. Each entry is passed once even
    /// during a rebuild.
    pub fn for_each(&self, mut f: impl FnMut(K, V)) {
        let (key_bits, value_bits) = (self.key_bits, self.value_bits);
        dispatch!(GrowEngine, &self.core, core => core.for_each(|key, value| {
            f(from_bits(key, key_bits), from_bits(value, value_bits));
        }));
    }

    /// Removes every entry for which `keep(&key, &value)` is false and returns the number removed.
    /// Segments may shrink during removal.
    pub fn retain(&mut self, mut keep: impl FnMut(&K, &V) -> bool) -> usize {
        let (key_bits, value_bits) = (self.key_bits, self.value_bits);
        dispatch!(GrowEngine, &mut self.core, core => core.retain(|key, value| {
            keep(&from_bits(key, key_bits), &from_bits(value, value_bits))
        }))
    }

    /// Number of segments (`2^segment_bits`). `for_each_in_segment` and `retain_in_segment` take
    /// `0..segments()`.
    pub fn segments(&self) -> usize {
        1 << dispatch!(GrowEngine, &self.core, core => core.segment_bits)
    }

    /// Passes every `(key, value)` of segment `segment` to `f`. Calling it for every segment sees
    /// the same entries as `for_each`. Use it to scan a large map in pieces between operations
    /// instead of all at once. Panics if `segment` is `segments()` or more.
    pub fn for_each_in_segment(&self, segment: usize, mut f: impl FnMut(K, V)) {
        let (key_bits, value_bits) = (self.key_bits, self.value_bits);
        dispatch!(GrowEngine, &self.core, core => core.for_each_in_segment(segment, |local, value| {
            f(from_bits(core.full_key(segment, local), key_bits), from_bits(value, value_bits));
        }));
    }

    /// Removes every entry of segment `segment` for which `keep(&key, &value)` is false and returns
    /// the number removed. Calling it for every segment is the same as `retain`. Use it to split
    /// conditional removal on a large map across operations. Panics if `segment` is `segments()` or
    /// more.
    pub fn retain_in_segment(
        &mut self,
        segment: usize,
        mut keep: impl FnMut(&K, &V) -> bool,
    ) -> usize {
        let (key_bits, value_bits) = (self.key_bits, self.value_bits);
        dispatch!(GrowEngine, &mut self.core, core => core.retain_segment(segment, |key, value| {
            keep(&from_bits(key, key_bits), &from_bits(value, value_bits))
        }))
    }

    /// Fills the new map of rebuilding segments up to `max_fronts` fronts and returns the remaining
    /// rebuild count.
    ///
    /// A rebuild advances one front per insert, remove, or replace, so a map with few writes holds
    /// the old map of a rebuilding segment for a long time, and lookups of its keys read both maps.
    /// Calling this when idle finishes the rebuild and restores the memory and lookup cost.
    /// One front moves about 50 entries (about 2 µs).
    pub fn rebuild_step(&mut self, max_fronts: usize) -> usize {
        dispatch!(GrowEngine, &mut self.core, core => core.rebuild_step(max_fronts))
    }

    /// Removes all entries and resets to the initial size (per `ResizableConfig`). Returns the
    /// grown memory.
    pub fn clear(&mut self) {
        dispatch!(GrowEngine, &mut self.core, core => core.clear());
    }

    /// Requests a cache prefetch of the memory a lookup of `key` will read. It does not affect
    /// results.
    pub fn prefetch(&self, key: &K) {
        if let Ok(key) = self.key_to_bits(key) {
            dispatch!(GrowEngine, &self.core, core => core.prefetch(key));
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

impl<K, V> ResizableMultimap<K, V> {
    /// Number of entries currently stored.
    pub fn len(&self) -> usize {
        dispatch!(GrowEngine, &self.core, core => core.len)
    }

    /// Returns `true` if no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Memory currently allocated, in bytes. Includes the old maps of rebuilding segments.
    pub fn memory_bytes(&self) -> usize {
        dispatch!(GrowEngine, &self.core, core => core.memory_bytes)
    }

    /// Number of segments being rebuilt. `rebuild_step` brings this to 0.
    pub fn rebuilding_segments(&self) -> usize {
        dispatch!(GrowEngine, &self.core, core => core.pending.len())
    }
}

impl<K, V> std::fmt::Debug for ResizableMultimap<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResizableMultimap")
            .field("key_bits", &self.key_bits)
            .field("value_bits", &self.value_bits)
            .field("len", &self.len())
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

/// Value scan returned by `GrowEngine`. The first is the old-map scan for a key not yet migrated.
/// (internal)
enum GrowEngineValues<'a> {
    Simd(Option<raw::Values<'a, Simd>>, raw::Values<'a, Simd>),
    Scalar(Option<raw::Values<'a, Scalar>>, raw::Values<'a, Scalar>),
}

/// Iterator over the values of one key. Created by `ResizableMultimap::get_all`. (public)
pub struct ResizableValues<'a, V> {
    raw: GrowEngineValues<'a>,
    value_bits: u32,
    _value: PhantomData<fn() -> V>,
}

impl<V: BitRepr> Iterator for ResizableValues<'_, V> {
    type Item = V;

    fn next(&mut self) -> Option<V> {
        fn next_of<C: Cpu>(
            old: &mut Option<raw::Values<'_, C>>,
            cur: &mut raw::Values<'_, C>,
        ) -> Option<u64> {
            old.as_mut().and_then(Iterator::next).or_else(|| cur.next())
        }
        let bits = match &mut self.raw {
            GrowEngineValues::Simd(old, cur) => next_of(old, cur),
            GrowEngineValues::Scalar(old, cur) => next_of(old, cur),
        }?;
        Some(from_bits(bits, self.value_bits))
    }
}

// After both scans end they keep returning `None`, so it is fused.
impl<V: BitRepr> std::iter::FusedIterator for ResizableValues<'_, V> {}

impl<V> std::fmt::Debug for ResizableValues<'_, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResizableValues").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Key(u64);
    impl BitRepr for Key {
        fn to_bits(&self, _num_bits: u32) -> u64 {
            self.0
        }
        fn from_bits(bits: u64, _num_bits: u32) -> Self {
            Key(bits)
        }
    }

    #[derive(Debug, PartialEq)]
    struct Val(u64);
    impl BitRepr for Val {
        fn to_bits(&self, _num_bits: u32) -> u64 {
            self.0
        }
        fn from_bits(bits: u64, _num_bits: u32) -> Self {
            Val(bits)
        }
    }

    type Map = ResizableMultimap<Key, Val>;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 29)
        }
    }

    fn sorted(map: &Map, key: u64) -> Vec<u64> {
        let mut out: Vec<u64> = map.get_all(&Key(key)).unwrap().map(|v| v.0).collect();
        out.sort_unstable();
        out
    }

    /// Checks that every key of the model returns the same value multiset from the map.
    fn check_all(map: &Map, model: &BTreeMap<u64, Vec<u64>>, what: &str) {
        let mut count = 0;
        for (&key, vals) in model {
            let mut expected = vals.clone();
            expected.sort_unstable();
            assert_eq!(sorted(map, key), expected, "{what}: key {key:#x}");
            count += vals.len();
        }
        assert_eq!(map.len(), count, "{what}: len");
    }

    fn take(model: &mut BTreeMap<u64, Vec<u64>>, key: u64, value: u64) {
        let vals = model.get_mut(&key).unwrap();
        let at = vals.iter().position(|&v| v == value).unwrap();
        vals.swap_remove(at);
        if vals.is_empty() {
            model.remove(&key);
        }
    }

    /// Inserts into an empty map while growing it, checks that lookups are correct even during a
    /// rebuild, removes most entries to shrink it, then replaces values. At every step it must
    /// match the model. Some keys hold several values.
    #[test]
    fn grows_shrinks_and_matches_model_during_rebuilds() {
        let mut config = ResizableConfig::new(32, 16);
        config.segment_bits = 3;
        let mut map = Map::new(config).unwrap();
        let empty_bytes = map.memory_bytes();
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut rng = Rng(7);
        let mut checked_during_rebuild = 0;
        for i in 0..40_000u64 {
            let key = if i % 7 == 6 && !live.is_empty() {
                live[rng.next() as usize % live.len()].0
            } else {
                rng.next() & 0xffff_ffff
            };
            let value = i & 0xffff;
            map.insert(&Key(key), &Val(value)).unwrap();
            model.entry(key).or_default().push(value);
            live.push((key, value));
            if map.rebuilding_segments() > 0 && i % 211 == 0 {
                checked_during_rebuild += 1;
                for _ in 0..50 {
                    let (k, _) = live[rng.next() as usize % live.len()];
                    let mut expected = model[&k].clone();
                    expected.sort_unstable();
                    assert_eq!(sorted(&map, k), expected, "insert {i}: key {k:#x}");
                }
            }
        }
        assert!(
            checked_during_rebuild > 10,
            "too few checks during rebuilds"
        );
        check_all(&map, &model, "after growth");
        let grown_bytes = map.memory_bytes();
        assert!(
            grown_bytes > 4 * empty_bytes,
            "{grown_bytes} vs {empty_bytes}: the map did not grow"
        );
        // Memory proportional to the entry count. With a 32-bit key split into 8 segments and
        // 16-bit values, about 4-5 bytes per entry.
        let per_entry = grown_bytes as f64 / map.len() as f64;
        assert!(per_entry < 6.5, "{per_entry} bytes per entry after growth");

        // Remove most entries. Segments shrink during removal. Lookups are also checked during a
        // rebuild.
        for step in 0..36_000u64 {
            let at = rng.next() as usize % live.len();
            let (key, value) = live.swap_remove(at);
            assert_eq!(
                map.remove_one(&Key(key), &Val(value)),
                Ok(true),
                "remove {step}"
            );
            take(&mut model, key, value);
            if map.rebuilding_segments() > 0 && step % 401 == 0 {
                for _ in 0..50 {
                    let (k, _) = live[rng.next() as usize % live.len()];
                    let mut expected = model[&k].clone();
                    expected.sort_unstable();
                    assert_eq!(sorted(&map, k), expected, "remove {step}: key {k:#x}");
                }
            }
        }
        check_all(&map, &model, "after shrinking");
        let shrunk_bytes = map.memory_bytes();
        assert!(
            shrunk_bytes * 3 < grown_bytes,
            "{shrunk_bytes} vs {grown_bytes}: the map did not shrink"
        );
    }

    /// Removing and replacing behave correctly whether the entry is in the old or the new map of a
    /// rebuilding segment.
    #[test]
    fn remove_and_replace_follow_the_model_through_rebuilds() {
        let mut config = ResizableConfig::new(28, 12);
        config.segment_bits = 2;
        let mut map = Map::new(config).unwrap();
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut rng = Rng(11);
        for i in 0..30_000u64 {
            let r = rng.next();
            match r % 10 {
                // Inserts outnumber removes, so the map grows, and it shrinks in the middle stretch
                // where removes cluster.
                0..=5 if !(10_000..15_000).contains(&i) => {
                    let key = if r.is_multiple_of(3) && !live.is_empty() {
                        live[(r >> 8) as usize % live.len()].0
                    } else {
                        (r >> 4) & 0x0fff_ffff
                    };
                    let value = (r >> 40) & 0xfff;
                    map.insert(&Key(key), &Val(value)).unwrap();
                    model.entry(key).or_default().push(value);
                    live.push((key, value));
                }
                6..=7 if !live.is_empty() => {
                    let (key, value) = live.swap_remove((r >> 8) as usize % live.len());
                    assert_eq!(map.remove_one(&Key(key), &Val(value)), Ok(true));
                    take(&mut model, key, value);
                }
                _ if !live.is_empty() => {
                    let at = (r >> 8) as usize % live.len();
                    let (key, old) = live[at];
                    let new = (r >> 32) & 0xfff;
                    assert_eq!(map.replace_one(&Key(key), &Val(old), &Val(new)), Ok(true));
                    take(&mut model, key, old);
                    model.entry(key).or_default().push(new);
                    live[at] = (key, new);
                }
                _ => {}
            }
            if i % 1_000 == 999 {
                check_all(&map, &model, &format!("step {i}"));
            }
        }
        check_all(&map, &model, "end");
    }

    /// If keys crowd into one segment, only that segment grows repeatedly and the others stay
    /// unchanged.
    #[test]
    fn a_crowded_segment_grows_alone() {
        let mut config = ResizableConfig::new(30, 8);
        config.segment_bits = 4;
        let mut map = Map::new(config).unwrap();
        let start = map.memory_bytes();
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut rng = Rng(3);
        // Insert only keys whose top 4 bits are 5.
        for i in 0..20_000u64 {
            let key = (5u64 << 26) | (rng.next() & ((1 << 26) - 1));
            map.insert(&Key(key), &Val(i & 0xff)).unwrap();
            model.entry(key).or_default().push(i & 0xff);
        }
        check_all(&map, &model, "crowded");
        // Only one of 16 segments grew, so memory grew roughly in proportion to that segment's
        // entries only.
        let grown = map.memory_bytes() - start;
        assert!(
            grown < 20_000 * 8,
            "{grown} bytes for 20000 entries in one segment"
        );
    }

    /// A rebuilding segment fills at least one front per insert into it regardless of queue order,
    /// so it finishes the rebuild before the new map fills. This is the case where a segment at the
    /// back of the queue waited its turn and hit `Full`.
    #[test]
    fn a_rebuilding_segment_keeps_pace_with_its_own_inserts() {
        let mut config = ResizableConfig::new(30, 8);
        config.segment_bits = 6;
        let mut map = Map::new(config).unwrap();
        let mut rng = Rng(11);
        // Insert evenly until several segments are rebuilding together.
        let mut i = 0u64;
        while map.rebuilding_segments() < 3 {
            map.insert(&Key(rng.next() & ((1 << 30) - 1)), &Val(i & 0xff))
                .unwrap();
            i += 1;
        }
        let (s, fronts) = dispatch!(GrowEngine, &map.core, core => {
            let s = *core.pending.back().unwrap();
            (s, core.segments[s].cur.fronts())
        });
        let rebuilding = |map: &Map| dispatch!(GrowEngine, &map.core, core => core.segments[s].migration.is_some());
        // Insert only into the segment at the back of the queue. The rebuild must finish before as
        // many inserts as the front count.
        let mut inserts = 0;
        while rebuilding(&map) {
            let key = ((s as u64) << 24) | (rng.next() & ((1 << 24) - 1));
            map.insert(&Key(key), &Val(i & 0xff)).unwrap();
            i += 1;
            inserts += 1;
            assert!(
                inserts <= fronts,
                "segment {s} still rebuilding after {inserts} inserts"
            );
        }
    }

    /// Sum of the bytes of the segment maps (including old maps while rebuilding). It must equal
    /// `memory_bytes`.
    fn heap_sum(map: &Map) -> usize {
        dispatch!(GrowEngine, &map.core, core => core.segments.iter().map(|seg| {
            seg.cur.heap_bytes() + seg.migration.as_ref().map_or(0, |m| m.old.heap_bytes())
        }).sum())
    }

    /// A key accepts up to `MAX_VALUES_PER_KEY` values. Even if a rebuild starts with that key's
    /// values split between the old and new maps, the rebuild finishes and the same segment keeps
    /// accepting even keys. Without the cap, the rebuild stalled in this situation and a segment
    /// returned `Full` even with no memory limit.
    #[test]
    fn one_key_holds_up_to_the_cap_and_rebuilds_finish() {
        let mut config = ResizableConfig::new(30, 16);
        config.segment_bits = 2;
        let mut map = Map::new(config).unwrap();
        let mut rng = Rng(7);
        let local_mask = (1u64 << 28) - 1;
        let hot = (2 << 28) | (0x2bad_beef & local_mask);
        let mut model = BTreeMap::<u64, Vec<u64>>::new();
        for i in 0..MAX_VALUES_PER_KEY as u64 {
            map.insert(&Key(hot), &Val(i)).unwrap();
            model.entry(hot).or_default().push(i);
            // Mix even keys into the same segment so the hot key's values are accepted even during
            // a rebuild.
            for _ in 0..20 {
                let key = (2 << 28) | (rng.next() & local_mask);
                let value = rng.next() & 0xffff;
                map.insert(&Key(key), &Val(value)).unwrap();
                model.entry(key).or_default().push(value);
            }
        }
        assert_eq!(
            map.insert(&Key(hot), &Val(0)),
            Err(Error::TooManyValues {
                max: MAX_VALUES_PER_KEY
            })
        );
        // The rebuild started by the last insert may still be running, so keep inserting until
        // every rebuild finishes. If a rebuild is stalled, it never finishes.
        let mut inserted = 0;
        while inserted < 200_000 || map.rebuilding_segments() > 0 {
            assert!(inserted < 400_000, "a rebuild stopped");
            let key = (2 << 28) | (rng.next() & local_mask);
            let value = rng.next() & 0xffff;
            map.insert(&Key(key), &Val(value)).unwrap();
            model.entry(key).or_default().push(value);
            inserted += 1;
        }
        assert_eq!(map.memory_bytes(), heap_sum(&map));
        check_all(&map, &model, "after a capped hot key");
    }

    /// The initial size chosen by `initial_entries` does not shrink on the first insert, and there
    /// are almost no rebuilds while inserting up to the expected entry count.
    #[test]
    fn presized_segments_keep_their_size() {
        let mut config = ResizableConfig::new(40, 16);
        config.segment_bits = 4;
        config.initial_entries = 1_000_000;
        let mut map = Map::new(config).unwrap();
        let initial = map.memory_bytes();
        let mut rng = Rng(11);
        for s in 0..16u64 {
            map.insert(&Key((s << 36) | (rng.next() >> 28)), &Val(s))
                .unwrap();
        }
        assert_eq!(map.rebuilding_segments(), 0);
        assert_eq!(map.memory_bytes(), initial);
        let mut least = initial;
        for i in 0..1_000_000u64 {
            map.insert(&Key(rng.next() >> 24), &Val(i & 0xffff))
                .unwrap();
            least = least.min(map.memory_bytes());
        }
        assert_eq!(least, initial, "a presized segment shrank");
        assert!(
            map.memory_bytes() < initial * 113 / 100,
            "{} > {initial}",
            map.memory_bytes()
        );
        assert_eq!(map.memory_bytes(), heap_sum(&map));
    }

    /// If the initial size exceeds the memory limit, returns an error before allocating. Even a
    /// very large `initial_entries` does not overflow.
    #[test]
    fn huge_initial_entries_fail_before_allocating() {
        for initial_entries in [1usize << 42, usize::MAX] {
            let mut config = ResizableConfig::new(64, 32);
            config.initial_entries = initial_entries;
            config.max_memory_bytes = Some(1 << 20);
            assert!(matches!(
                Map::new(config).err(),
                Some(ConfigError::MemoryTooSmall {
                    memory_bytes: 1_048_576,
                    ..
                })
            ));
        }
    }

    /// A segment that filled at low load because keys are crowded is not shrunk again right after
    /// growing. While only inserting, a segment's front count does not decrease.
    #[test]
    fn a_full_segment_does_not_shrink_right_back() {
        let fronts = |map: &Map| -> Vec<usize> {
            dispatch!(GrowEngine, &map.core, core => core.segments.iter().map(|seg| seg.cur.fronts()).collect())
        };
        let mut config = ResizableConfig::new(30, 16);
        config.segment_bits = 2;
        let mut map = Map::new(config).unwrap();
        let mut rng = Rng(3);
        let mut last = fronts(&map);
        let start = last.clone();
        // Crowd the keys of segment 0 into the lower 1/1024.
        for i in 0..20_000u64 {
            map.insert(&Key(rng.next() & ((1 << 18) - 1)), &Val(i & 0xffff))
                .unwrap();
            let now = fronts(&map);
            assert!(
                now.iter().zip(&last).all(|(n, l)| n >= l),
                "insert {i}: {last:?} -> {now:?}"
            );
            last = now;
        }
        assert!(last[0] > start[0], "the crowded segment grew");
        assert_eq!(map.memory_bytes(), heap_sum(&map));
    }

    /// A segment that could not grow because of the memory limit can grow again when another
    /// segment shrinks and frees memory.
    #[test]
    fn freed_memory_reenables_growth() {
        let mut config = ResizableConfig::new(30, 16);
        config.segment_bits = 2;
        config.max_memory_bytes = Some(200_000);
        let mut map = Map::new(config).unwrap();
        let mut rng = Rng(9);
        let blocked = |map: &Map| -> Vec<usize> {
            dispatch!(GrowEngine, &map.core, core => core.grow_blocked.clone())
        };
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        while blocked(&map).is_empty() {
            let key = rng.next() & ((1 << 30) - 1);
            match map.insert(&Key(key), &Val(1)) {
                Ok(()) => model.entry(key).or_default().push(1),
                Err(Error::Full) => {}
                Err(e) => panic!("{e}"),
            }
        }
        let stuck = blocked(&map)[0];
        // Shrink another segment by removing most of its keys.
        let donor = (stuck + 1) % 4;
        let doomed: Vec<u64> = model
            .keys()
            .copied()
            .filter(|key| (key >> 28) as usize == donor && key % 10 != 0)
            .collect();
        for key in doomed {
            assert_eq!(
                map.remove_all(&Key(key)),
                Ok(model.remove(&key).unwrap().len())
            );
        }
        let (&key, _) = model.iter().next().unwrap();
        for _ in 0..10_000 {
            assert_eq!(map.replace_one(&Key(key), &Val(1), &Val(1)), Ok(true));
        }
        assert_eq!(map.rebuilding_segments(), 0);
        let grow_at = dispatch!(GrowEngine, &map.core, core => core.segments[stuck].grow_at);
        assert!(blocked(&map).is_empty());
        assert!(grow_at < usize::MAX, "segment {stuck} cannot grow again");
        assert_eq!(map.memory_bytes(), heap_sum(&map));
    }

    /// With a memory limit, if only the end of each segment's key range is kept, the last front of
    /// the shrunk map does not fit. That shrink is canceled, memory returns within the limit, and
    /// the other segments keep shrinking.
    #[test]
    fn a_stuck_shrink_is_cancelled() {
        let limit = 400_000;
        let mut config = ResizableConfig::new(30, 16);
        config.segment_bits = 2;
        config.max_memory_bytes = Some(limit);
        let mut map = Map::new(config).unwrap();
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut rng = Rng(13);
        for i in 0..200_000u64 {
            let key = rng.next() & ((1 << 30) - 1);
            match map.insert(&Key(key), &Val(i & 0xffff)) {
                Ok(()) => model.entry(key).or_default().push(i & 0xffff),
                Err(Error::Full) => {}
                Err(e) => panic!("{e}"),
            }
        }
        // In each segment, remove the lower 90% of the key range.
        let local_end = 1u64 << 28;
        let doomed: Vec<u64> = model
            .keys()
            .copied()
            .filter(|key| key & (local_end - 1) < local_end / 10 * 9)
            .collect();
        for key in doomed {
            assert_eq!(
                map.remove_all(&Key(key)),
                Ok(model.remove(&key).unwrap().len())
            );
        }
        let (&key, values) = model.iter().next().unwrap();
        let value = values[0];
        for _ in 0..50_000 {
            assert_eq!(
                map.replace_one(&Key(key), &Val(value), &Val(value)),
                Ok(true)
            );
        }
        assert_eq!(map.rebuilding_segments(), 0, "a shrink never finished");
        assert!(map.memory_bytes() <= limit, "{}", map.memory_bytes());
        assert_eq!(map.memory_bytes(), heap_sum(&map));
        check_all(&map, &model, "after a cancelled shrink");
    }

    /// Even when writes stop, `rebuild_step` can finish the rebuild, and when it finishes the old
    /// map's memory is released.
    #[test]
    fn rebuild_step_finishes_rebuilds_without_writes() {
        let mut config = ResizableConfig::new(36, 16);
        config.segment_bits = 3;
        let mut map = Map::new(config).unwrap();
        let mut model = BTreeMap::<u64, Vec<u64>>::new();
        let mut rng = Rng(17);
        while map.rebuilding_segments() < 2 {
            let key = rng.next() >> 28;
            map.insert(&Key(key), &Val(key & 0xffff)).unwrap();
            model.entry(key).or_default().push(key & 0xffff);
        }
        let during = map.memory_bytes();
        let mut steps = 0;
        while map.rebuild_step(1) > 0 {
            steps += 1;
            assert!(steps < 100_000, "rebuild_step made no progress");
        }
        assert!(steps > 0);
        assert!(map.memory_bytes() < during);
        assert_eq!(map.rebuild_step(10), 0);
        assert_eq!(map.memory_bytes(), heap_sum(&map));
        check_all(&map, &model, "after rebuild_step");
    }

    /// Per-segment iteration and conditional removal over all segments equal the whole-map
    /// operations. Correct even during a rebuild.
    #[test]
    fn segment_scans_match_whole_map_scans() {
        let mut config = ResizableConfig::new(36, 16);
        config.segment_bits = 3;
        let mut map = Map::new(config).unwrap();
        let mut model = BTreeMap::<u64, Vec<u64>>::new();
        let mut rng = Rng(19);
        // Scan while a segment is rebuilding.
        let mut i = 0u64;
        while i < 20_000 || map.rebuilding_segments() == 0 {
            let key = rng.next() >> 28;
            map.insert(&Key(key), &Val(i & 0xffff)).unwrap();
            model.entry(key).or_default().push(i & 0xffff);
            i += 1;
        }
        assert_eq!(map.segments(), 8);
        let mut whole = Vec::new();
        map.for_each(|k, v| whole.push((k.0, v.0)));
        let mut parts = Vec::new();
        for segment in 0..map.segments() {
            map.for_each_in_segment(segment, |k, v| {
                assert_eq!(k.0 >> 33, segment as u64, "key from another segment");
                parts.push((k.0, v.0));
            });
        }
        whole.sort_unstable();
        parts.sort_unstable();
        assert_eq!(parts, whole);
        let mut removed = 0;
        for segment in 0..map.segments() {
            removed += map.retain_in_segment(segment, |_, v| v.0 % 3 != 0);
        }
        let before: usize = model.values().map(Vec::len).sum();
        for values in model.values_mut() {
            values.retain(|v| v % 3 != 0);
        }
        model.retain(|_, values| !values.is_empty());
        let after: usize = model.values().map(Vec::len).sum();
        assert_eq!(removed, before - after);
        check_all(&map, &model, "after retain_in_segment");
    }

    /// Removing keys in order leaves the remaining keys crowded in the later fronts of the segment,
    /// so the front of the shrunk map overflows. The rebuild does not stall and goes to the end by
    /// growing the stash of the new map.
    #[test]
    fn crowded_keys_do_not_stop_a_shrink() {
        let mut config = ResizableConfig::new(30, 16);
        config.segment_bits = 2;
        let mut map = Map::new(config).unwrap();
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut rng = Rng(21);
        for i in 0..50_000u64 {
            let key = rng.next() & ((1 << 30) - 1);
            map.insert(&Key(key), &Val(i & 0xffff)).unwrap();
            model.entry(key).or_default().push(i & 0xffff);
        }
        let keys: Vec<u64> = model.keys().copied().collect();
        for &key in &keys[..keys.len() * 9 / 10] {
            for value in model.remove(&key).unwrap() {
                assert_eq!(map.remove_one(&Key(key), &Val(value)), Ok(true));
            }
        }
        let (&key, values) = model.iter().next().unwrap();
        for _ in 0..20_000 {
            assert_eq!(
                map.replace_one(&Key(key), &Val(values[0]), &Val(values[0])),
                Ok(true)
            );
        }
        assert_eq!(map.rebuilding_segments(), 0, "a rebuild stopped");
        check_all(&map, &model, "after sorted removals");
    }

    /// At the memory limit it grows no further, and when a segment fills it returns `Full` and the
    /// map is unchanged.
    #[test]
    fn memory_limit_stops_growth_with_full() {
        let mut config = ResizableConfig::new(30, 16);
        config.segment_bits = 2;
        config.max_memory_bytes = Some(200_000);
        let mut map = Map::new(config).unwrap();
        let mut model: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut rng = Rng(5);
        let mut full = false;
        for i in 0..200_000u64 {
            let key = rng.next() & ((1 << 30) - 1);
            match map.insert(&Key(key), &Val(i & 0xffff)) {
                Ok(()) => model.entry(key).or_default().push(i & 0xffff),
                Err(Error::Full) => {
                    full = true;
                    break;
                }
                Err(e) => panic!("{e}"),
            }
        }
        assert!(full, "the limit never stopped growth");
        assert!(map.memory_bytes() <= 200_000, "{}", map.memory_bytes());
        check_all(&map, &model, "at the limit");

        // After reaching the limit, removing still shrinks. Shrinking starts even if it briefly
        // exceeds the limit when no other rebuild is running.
        let at_limit = map.memory_bytes();
        // The excess from shrinking is at most the new-map size of one shrunk segment. The limit is
        // set from the largest segment.
        let largest_segment = dispatch!(GrowEngine, &map.core, core => core
            .segments
            .iter()
            .map(|s| s.cur.heap_bytes())
            .max()
            .unwrap());
        let mut peak = 0;
        // Remove evenly, not in key order. Removing in key order leaves the remaining keys crowded
        // in the later fronts of one segment, and they do not fit in the shrunk map.
        let keys: Vec<u64> = model.keys().copied().filter(|key| key % 10 != 0).collect();
        for &key in &keys {
            for value in model.remove(&key).unwrap() {
                assert_eq!(map.remove_one(&Key(key), &Val(value)), Ok(true));
                peak = peak.max(map.memory_bytes());
            }
        }
        assert!(
            peak <= 200_000 + largest_segment,
            "shrinking peaked at {peak}, limit 200000 plus one segment {largest_segment}"
        );
        // Do more replaces (entry count unchanged) to finish the remaining rebuilds.
        let (&key, values) = model.iter().next().unwrap();
        for _ in 0..10_000 {
            assert_eq!(
                map.replace_one(&Key(key), &Val(values[0]), &Val(values[0])),
                Ok(true)
            );
        }
        assert_eq!(map.rebuilding_segments(), 0);
        assert!(
            map.memory_bytes() * 3 < at_limit,
            "{} -> {}",
            at_limit,
            map.memory_bytes()
        );
        check_all(&map, &model, "after shrinking at the limit");
    }

    /// A segment whose key width does not allow even the first ladder step is built at the smallest
    /// size.
    #[test]
    fn narrowest_segments_build_with_any_growth_step() {
        let mut config = ResizableConfig::new(18, 8);
        assert_eq!(config.segment_bits, 8);
        for step in [1, 2, 8, 64] {
            config.growth_step = step;
            let mut map = Map::new(config).unwrap();
            for key in 0..2000u64 {
                map.insert(&Key(key * 131 % (1 << 18)), &Val(key & 0xff))
                    .unwrap();
            }
            assert_eq!(map.len(), 2000);
        }
    }

    /// Each segment has a different phase of the size steps, so the same step index gives different
    /// front counts, and growing then shrinking returns to the same step.
    #[test]
    fn size_ladders_are_staggered_and_invertible() {
        let mut config = ResizableConfig::new(40, 16);
        config.segment_bits = 6;
        let core = GrowCore::new(config, Scalar).unwrap();
        let at_rung_20: Vec<usize> = (0..64).map(|s| core.rung(s, 20)).collect();
        assert!(
            at_rung_20.windows(2).all(|w| w[0] <= w[1]),
            "{at_rung_20:?}"
        );
        assert!(at_rung_20[63] > at_rung_20[0] * 105 / 100, "{at_rung_20:?}");
        for s in [0usize, 17, 63] {
            let mut fronts = core.rung(s, 0).max(MIN_FRONTS);
            for _ in 0..40 {
                let next = core.grown(s, fronts);
                assert!(next > fronts);
                assert_eq!(
                    core.shrunk(s, next),
                    fronts,
                    "segment {s}: {fronts} -> {next}"
                );
                fronts = next;
            }
        }
    }

    #[test]
    fn config_errors() {
        assert_eq!(
            Map::new(ResizableConfig::new(9, 8)).err(),
            Some(ConfigError::KeyBits { key_bits: 9 })
        );
        assert_eq!(
            Map::new(ResizableConfig::new(32, 65)).err(),
            Some(ConfigError::ValueBits { value_bits: 65 })
        );
        let mut config = ResizableConfig::new(20, 8);
        config.segment_bits = 11;
        assert_eq!(
            Map::new(config).err(),
            Some(ConfigError::SegmentBits {
                segment_bits: 11,
                key_bits: 20
            })
        );
        for growth_step in [0, 65, u32::MAX] {
            let mut config = ResizableConfig::new(32, 8);
            config.growth_step = growth_step;
            assert_eq!(
                Map::new(config).err(),
                Some(ConfigError::GrowthStep { growth_step })
            );
        }
        let mut config = ResizableConfig::new(40, 32);
        config.max_memory_bytes = Some(50_000);
        assert!(matches!(
            Map::new(config).err(),
            Some(ConfigError::MemoryTooSmall {
                memory_bytes: 50_000,
                ..
            })
        ));
        // The default segment bit count shrinks to fit a narrow key.
        assert_eq!(ResizableConfig::new(12, 8).segment_bits, 2);
    }
}
