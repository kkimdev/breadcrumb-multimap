//! Multimap with an RSQF (rank-select quotient filter) structure that stores exact keys and values.
//! (internal)
//!
//! Used as the last-resort store for entries overflowed from a BCMM group. A key is given as
//! `(quotient, remainder)`. The quotient determines the slot position, so it is not stored; only
//! the remainder and value are stored in a slot. There is no approximation.
//!
//! Slots are grouped into blocks of 64. Each block holds the following three items.
//! - `occupieds`: bit `q` is 1 if quotient `q` has at least one entry.
//! - `runends`: the entries of one quotient gather in consecutive slots (a run), and the bit of its
//!   last slot is 1. Runs are placed in quotient order, and run `q` starts at `max(q, end of
//!   previous run + 1)`. So the `k`-th set `occupieds` bit pairs with the `k`-th set `runends` bit.
//! - `offsets`: for block start slot `x`, the number of leading slots occupied by runs whose
//!   quotient is below `x`. If the last run with a quotient below `x` ends at `E`, it is `max(0, E
//!   - x + 1)`. With this value, rank and select finish near the block.
//!
//! Entries of the same quotient always gather in one run, so all entries of a quotient can be
//! scanned at once. The same key can be inserted any number of times (multiset). The order within a
//! run is unspecified. Spare slots after the quotient range keep runs at the end from overflowing
//! when they are pushed out. Memory is allocated once, in `new`.

use crate::arch::{Cpu, prefetch_read};

/// Number of slots in one block. Equals one bitmap word.
const BLOCK: usize = 64;

/// Configuration error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RsqfError {
    /// The quotient count is 0.
    #[error("quotients must be at least 1")]
    NoQuotients,
    /// The remainder width exceeds 64 bits.
    #[error("remainder_bits {0} exceeds 64")]
    RemainderBits(u32),
    /// The value width exceeds 64 bits.
    #[error("value_bits {0} exceeds 64")]
    ValueBits(u32),
    /// The maximum load is not greater than 0 and at most 1.
    #[error("max_load must be greater than 0 and at most 1")]
    MaxLoad,
    /// The size cannot be represented as a `usize`.
    #[error("the RSQF size overflows usize")]
    TooLarge,
}

/// `insert` failed because the entry count reached the maximum or there is no empty slot to shift
/// into. The contents are unchanged on failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("RSQF is full")]
pub struct RsqfFull;

/// Copy of the contents returned by `Rsqf::state`: two bitmaps, offsets, records, and the entry
/// count. Test only.
#[cfg(test)]
pub(crate) type RsqfState = (Vec<u64>, Vec<u64>, Vec<u16>, Vec<u64>, usize);

/// RSQF that stores exact keys and values. `C` is the CPU path used for select.
pub struct Rsqf<C> {
    quotients: usize,
    slots: usize,
    remainder_bits: u32,
    value_bits: u32,
    // Number of bits per slot: `remainder_bits + value_bits`.
    width: usize,
    occupieds: Vec<u64>,
    runends: Vec<u64>,
    offsets: Vec<u16>,
    // The remainder of slot `i` starts at bit `i * width`, and the value at `remainder_bits` after
    // it. One extra word is kept at the end.
    records: Vec<u64>,
    len: usize,
    max_len: usize,
    cpu: C,
}

impl<C> std::fmt::Debug for Rsqf<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rsqf")
            .field("quotients", &self.quotients)
            .field("slots", &self.slots)
            .field("remainder_bits", &self.remainder_bits)
            .field("value_bits", &self.value_bits)
            .field("len", &self.len)
            .field("max_len", &self.max_len)
            .finish()
    }
}

/// Mask with the low `len` bits set. `len` is at most 64.
fn mask(len: u32) -> u64 {
    if len >= 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    }
}

/// Reads `len` bits (at most 64) of `words` starting at bit `pos`. Low bits come first.
fn get_bits(words: &[u64], pos: usize, len: u32) -> u64 {
    if len == 0 {
        return 0;
    }
    let (w, s) = (pos / 64, pos % 64);
    let mut v = words[w] >> s;
    if s + len as usize > 64 {
        v |= words[w + 1] << (64 - s);
    }
    v & mask(len)
}

/// Writes the low bits of `value` into `len` bits (at most 64) of `words` starting at bit `pos`.
fn set_bits(words: &mut [u64], pos: usize, len: u32, value: u64) {
    if len == 0 {
        return;
    }
    let (w, s) = (pos / 64, pos % 64);
    let m = mask(len);
    let value = value & m;
    words[w] = (words[w] & !(m << s)) | (value << s);
    if s + len as usize > 64 {
        let hi = 64 - s;
        words[w + 1] = (words[w + 1] & !(m >> hi)) | (value >> hi);
    }
}

/// Moves `len` bits of `words` from bit `from` to `to`. The two ranges may overlap.
///
/// A middle word fully inside the destination range is built by shifting and combining two source
/// words; only the end words use masks. When moving right, process from the last word; when moving
/// left, from the first word, so unread source is not overwritten.
fn move_bits(words: &mut [u64], from: usize, to: usize, len: usize) {
    if from == to || len == 0 {
        return;
    }
    let end = to + len;
    let (first, last) = (to / 64, (end - 1) / 64);
    // For each destination word `w`, read from the source and write only the part inside the range.
    let edge = |words: &mut [u64], w: usize| {
        let lo = (w * 64).max(to);
        let hi = ((w + 1) * 64).min(end);
        let v = get_bits(words, lo - to + from, (hi - lo) as u32);
        set_bits(words, lo, (hi - lo) as u32, v);
    };
    if first == last {
        edge(words, first);
        return;
    }
    // The words fully inside the destination range are `[full_lo, full_hi)`.
    let (full_lo, full_hi) = (to.div_ceil(64), end / 64);
    let (low_edge, high_edge) = (!to.is_multiple_of(64), !end.is_multiple_of(64));
    if to > from {
        // Destination bit `64w + k` is source bit `64(w - ds) + k - bs`.
        let (ds, bs) = ((to - from) / 64, (to - from) % 64);
        if high_edge {
            edge(words, last);
        }
        for w in (full_lo..full_hi).rev() {
            words[w] = if bs == 0 {
                words[w - ds]
            } else {
                (words[w - ds] << bs) | (words[w - ds - 1] >> (64 - bs))
            };
        }
        if low_edge {
            edge(words, first);
        }
    } else {
        // Destination bit `64w + k` is source bit `64(w + ds) + k + bs`.
        let (ds, bs) = ((from - to) / 64, (from - to) % 64);
        if low_edge {
            edge(words, first);
        }
        for w in full_lo..full_hi {
            words[w] = if bs == 0 {
                words[w + ds]
            } else {
                (words[w + ds] >> bs) | (words[w + ds + 1] << (64 - bs))
            };
        }
        if high_edge {
            edge(words, last);
        }
    }
}

/// Position of the first 1 bit at or after `from` in bitmap `words`. Used only as a test reference.
#[cfg(test)]
fn next_one(words: &[u64], from: usize) -> Option<usize> {
    let mut w = from / 64;
    if w >= words.len() {
        return None;
    }
    let mut word = words[w] & (u64::MAX << (from % 64));
    loop {
        if word != 0 {
            return Some(w * 64 + word.trailing_zeros() as usize);
        }
        w += 1;
        if w >= words.len() {
            return None;
        }
        word = words[w];
    }
}

fn bit(words: &[u64], i: usize) -> bool {
    (words[i / 64] >> (i % 64)) & 1 == 1
}

fn set_bit(words: &mut [u64], i: usize, on: bool) {
    let m = 1u64 << (i % 64);
    if on {
        words[i / 64] |= m;
    } else {
        words[i / 64] &= !m;
    }
}

/// Size of one configuration. Computed without allocating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsqfSizing {
    /// Bytes to allocate. Equals `Rsqf::heap_bytes`.
    pub bytes: usize,
    /// Maximum number of entries that can be inserted. Equals `Rsqf::capacity`.
    pub capacity: usize,
}

/// Array sizes determined by the configuration. Shared by `sizing` and `Rsqf::new` so the two
/// values cannot diverge.
struct Shape {
    blocks: usize,
    slots: usize,
    width: usize,
    record_words: usize,
    max_len: usize,
}

impl Shape {
    /// Validates the configuration and determines the array sizes. Reserves about `10 *
    /// sqrt(quotients)` extra slots, in whole blocks, for runs at the end to be pushed into.
    fn new(
        quotients: usize,
        remainder_bits: u32,
        value_bits: u32,
        max_load: f64,
    ) -> Result<Self, RsqfError> {
        if quotients == 0 {
            return Err(RsqfError::NoQuotients);
        }
        if remainder_bits > 64 {
            return Err(RsqfError::RemainderBits(remainder_bits));
        }
        if value_bits > 64 {
            return Err(RsqfError::ValueBits(value_bits));
        }
        if !(max_load > 0.0 && max_load <= 1.0) {
            return Err(RsqfError::MaxLoad);
        }
        let slack = 10 * (quotients as f64).sqrt().ceil() as usize;
        let blocks = quotients
            .checked_add(slack)
            .and_then(|n| n.checked_add(BLOCK))
            .ok_or(RsqfError::TooLarge)?
            / BLOCK;
        let slots = blocks.checked_mul(BLOCK).ok_or(RsqfError::TooLarge)?;
        let width = (remainder_bits + value_bits) as usize;
        let record_words = slots
            .checked_mul(width)
            .ok_or(RsqfError::TooLarge)?
            .div_ceil(64)
            + 1;
        Ok(Shape {
            blocks,
            slots,
            width,
            record_words,
            // Clamp so floating-point rounding cannot produce 0 or a value above `quotients`.
            max_len: ((max_load * quotients as f64) as usize).clamp(1, quotients),
        })
    }

    /// Bytes of the two bitmaps, the offset array, and the record array.
    fn bytes(&self) -> usize {
        8 * (2 * self.blocks + self.record_words) + 2 * self.blocks
    }
}

/// Size of an RSQF built with this configuration. Does not allocate. Errors match `Rsqf::new`.
pub fn sizing(
    quotients: usize,
    remainder_bits: u32,
    value_bits: u32,
    max_load: f64,
) -> Result<RsqfSizing, RsqfError> {
    let shape = Shape::new(quotients, remainder_bits, value_bits, max_load)?;
    Ok(RsqfSizing {
        bytes: shape.bytes(),
        capacity: shape.max_len,
    })
}

impl<C: Cpu> Rsqf<C> {
    /// Builds an empty RSQF with `quotients` quotients, `remainder_bits` remainder bits, and
    /// `value_bits` value bits.
    ///
    /// Up to `max_load * quotients` entries can be inserted. The spare slots for runs at the end
    /// are included in the memory (`heap_bytes`).
    pub fn new(
        quotients: usize,
        remainder_bits: u32,
        value_bits: u32,
        max_load: f64,
        cpu: C,
    ) -> Result<Self, RsqfError> {
        let shape = Shape::new(quotients, remainder_bits, value_bits, max_load)?;
        Ok(Rsqf {
            quotients,
            slots: shape.slots,
            remainder_bits,
            value_bits,
            width: shape.width,
            occupieds: vec![0; shape.blocks],
            runends: vec![0; shape.blocks],
            offsets: vec![0; shape.blocks],
            records: vec![0; shape.record_words],
            len: 0,
            max_len: shape.max_len,
            cpu,
        })
    }

    /// Number of stored entries.
    pub fn len(&self) -> usize {
        self.len
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// Maximum number of entries that can be inserted: `max_load * quotients`.
    pub fn capacity(&self) -> usize {
        self.max_len
    }

    /// Number of quotients.
    pub fn quotients(&self) -> usize {
        self.quotients
    }

    /// Bytes of memory allocated, including spare slots.
    pub fn heap_bytes(&self) -> usize {
        8 * (self.occupieds.len() + self.runends.len() + self.records.len())
            + 2 * self.offsets.len()
    }

    /// Requests a cache prefetch of what a lookup of quotient `q` reads. It does not affect
    /// results.
    ///
    /// A lookup reads the `occupieds`, `runends`, and `offsets` words of the block containing `q`,
    /// and the record at the slot where the run starts. A run usually starts near `q`, so it
    /// requests the record of slot `q`. It does nothing if out of range.
    pub fn prefetch(&self, q: usize) {
        if q >= self.quotients {
            return;
        }
        let b = q / BLOCK;
        let word = q * self.width / 64;
        let ptrs = [
            self.occupieds.get(b).map(|w| w as *const u64 as *const u8),
            self.runends.get(b).map(|w| w as *const u64 as *const u8),
            self.offsets.get(b).map(|w| w as *const u16 as *const u8),
            self.records.get(word).map(|w| w as *const u64 as *const u8),
        ];
        for p in ptrs.into_iter().flatten() {
            prefetch_read(p);
        }
    }

    /// True if quotient `q` has at least one entry. Reads a single bit.
    pub fn is_occupied(&self, q: usize) -> bool {
        assert!(q < self.quotients, "quotient {q} out of range");
        bit(&self.occupieds, q)
    }

    /// Slot range `(start, end)` occupied by the run of quotient `q`, end inclusive. `None` if
    /// there are no entries. Slot numbers are valid only until the next insert or remove.
    pub fn slots_of(&self, q: usize) -> Option<(usize, usize)> {
        self.run_bounds(q)
    }

    /// First slot in run `q` that is at or after slot `from` and whose remainder is `remainder`.
    pub fn find(&self, q: usize, remainder: u64, from: usize) -> Option<usize> {
        let (start, end) = self.run_bounds(q)?;
        (from.max(start)..=end).find(|&i| self.remainder_at(i) == remainder)
    }

    /// Remainder of slot `i`. `i` must be a slot given by `slots_of` or `find`.
    pub fn remainder_at(&self, i: usize) -> u64 {
        get_bits(&self.records, i * self.width, self.remainder_bits)
    }

    /// Value of slot `i`. `i` must be a slot given by `slots_of` or `find`.
    pub fn value_at(&self, i: usize) -> u64 {
        get_bits(
            &self.records,
            i * self.width + self.remainder_bits as usize,
            self.value_bits,
        )
    }

    /// Changes the value of slot `i`. Slot position and remainder are unchanged.
    pub fn set_value(&mut self, i: usize, value: u64) {
        assert_eq!(value & !mask(self.value_bits), 0, "value too wide");
        set_bits(
            &mut self.records,
            i * self.width + self.remainder_bits as usize,
            self.value_bits,
            value,
        );
    }

    /// Removes slot `i` of run `q`. Slot numbers of the following slots change.
    pub fn remove_slot(&mut self, q: usize, i: usize) {
        let (start, end) = self.run_bounds(q).expect("quotient has entries");
        assert!((start..=end).contains(&i), "slot {i} is not in run {q}");
        self.remove_at(q, i, start, end);
    }

    fn write(&mut self, i: usize, remainder: u64, value: u64) {
        let at = i * self.width;
        set_bits(&mut self.records, at, self.remainder_bits, remainder);
        set_bits(
            &mut self.records,
            at + self.remainder_bits as usize,
            self.value_bits,
            value,
        );
    }

    /// Position of the `k`-th (0-based) 1 bit among the 1 bits of `runends` at or after position
    /// `pos`. Such a bit must exist.
    fn select_runend_from(&self, pos: usize, k: u32) -> usize {
        let mut k = k;
        let mut w = pos / 64;
        let mut word = self.runends[w] & (u64::MAX << (pos % 64));
        loop {
            let ones = word.count_ones();
            if k < ones {
                return w * 64 + self.cpu.select_in_word(word, k) as usize;
            }
            k -= ones;
            w += 1;
            word = self.runends[w];
        }
    }

    /// End slot of the last run whose quotient is at most `x`. `None` if there is no such run or it
    /// ended before the block start.
    ///
    /// If `None`, that end lies before `x`, so it can be ignored when deciding whether slot `x` is
    /// empty or when finding a run start.
    fn runend_le(&self, x: usize) -> Option<usize> {
        let b = x / BLOCK;
        let base = b * BLOCK;
        let off = self.offsets[b] as usize;
        // Number of quotients at most `x` within the block that have entries.
        let rank = (self.occupieds[b] & mask((x % BLOCK + 1) as u32)).count_ones();
        if rank == 0 {
            // The runs of the quotients before the block occupy up to `base + off - 1`.
            return (off > 0).then(|| base + off - 1);
        }
        // Runends from `base + off` on belong to quotients after this block and pair in order.
        Some(self.select_runend_from(base + off, rank - 1))
    }

    /// Run range `(start, end)` of quotient `q`, which has entries. End inclusive. `None` if there
    /// are no entries.
    ///
    /// Runs are placed in order, so the runend just before `end` is the end of the previous run.
    /// The larger of the slot after it and `q` is the start. The earlier runend is searched
    /// backward only as far as the word containing `q`. If it is farther back, the run starts at
    /// `q`.
    fn run_bounds(&self, q: usize) -> Option<(usize, usize)> {
        assert!(q < self.quotients, "quotient {q} out of range");
        if !bit(&self.occupieds, q) {
            return None;
        }
        let end = self.runend_le(q).expect("an occupied quotient has a run");
        if end == q {
            return Some((q, end));
        }
        let mut w = (end - 1) / 64;
        let mut word = self.runends[w] & mask(((end - 1) % 64 + 1) as u32);
        let start = loop {
            if word != 0 {
                let prev = w * 64 + 63 - word.leading_zeros() as usize;
                break (prev + 1).max(q);
            }
            if w * 64 <= q {
                break q;
            }
            w -= 1;
            word = self.runends[w];
        };
        Some((start, end))
    }

    /// Lower bound on the number of runs not yet ended at slot `x`. With `with_x`, counts runs
    /// whose quotient is at most `x`; otherwise those below `x`.
    ///
    /// Such runs start before `x`, end after `x`, and are contiguous, so that many slots starting
    /// at `x` are occupied. If 0, slot `x` is empty (`with_x`). Without `with_x`, slot `x` is empty
    /// or run `x` starts in place. Reads only the bitmap and offset of one block.
    fn pending_runs(&self, x: usize, with_x: bool) -> usize {
        let b = x / BLOCK;
        let i = x % BLOCK;
        let off = self.offsets[b] as usize;
        let quotient_mask = if with_x {
            mask(i as u32 + 1)
        } else {
            mask(i as u32)
        };
        let started = (self.occupieds[b] & quotient_mask).count_ones() as usize;
        if off <= i {
            // All runs that ended from `base + off` up to before `x` are quotients of this block.
            let ended = ((self.runends[b] & mask(i as u32)) >> off).count_ones() as usize;
            started - ended
        } else {
            // The runs of earlier-block quotients occupy slots up to before `base + off`, and this
            // block's runs come after.
            off - i + started
        }
    }

    /// First empty slot at or after `from`. Skips as many slots at once as there are unfinished
    /// runs.
    fn first_empty(&self, from: usize) -> Option<usize> {
        let mut x = from;
        while x < self.slots {
            match self.pending_runs(x, true) {
                0 => return Some(x),
                skip => x += skip,
            }
        }
        None
    }

    /// First slot at or after `from` that is empty or where a run starts in place. It is the end of
    /// the range to pull back on remove.
    fn first_unshifted(&self, from: usize) -> usize {
        let mut x = from;
        while x < self.slots {
            match self.pending_runs(x, false) {
                0 => return x,
                skip => x += skip,
            }
        }
        self.slots
    }

    /// Adds one more `value` to `(q, remainder)` and returns the slot it went to. Stores another
    /// copy even if the same key and value exist. The slot stays valid until the next insert or
    /// removal.
    ///
    /// The new entry goes to `p`, the end of run `q` (its start position if there is no run), and
    /// the slots from `p` up to the first empty slot shift by one. The shifted slots all have
    /// quotient at least `q`, so only blocks whose start slot is above `q` and at or below the
    /// empty slot get offset +1.
    ///
    /// A quotient out of range, or a remainder or value wider than its width, is a caller bug. It
    /// panics even in release builds so it is not silently truncated or mixed into the spare slots.
    pub fn insert(&mut self, q: usize, remainder: u64, value: u64) -> Result<usize, RsqfFull> {
        assert!(q < self.quotients, "quotient {q} out of range");
        assert_eq!(
            remainder & !mask(self.remainder_bits),
            0,
            "remainder too wide"
        );
        assert_eq!(value & !mask(self.value_bits), 0, "value too wide");
        if self.len >= self.max_len {
            return Err(RsqfFull);
        }
        let occupied = bit(&self.occupieds, q);
        let p = match self.runend_le(q) {
            Some(end) if occupied => end + 1,
            Some(end) => (end + 1).max(q),
            None => q,
        };
        let empty = self.first_empty(p);
        #[cfg(test)]
        assert_eq!(empty, self.first_empty_by_runs(p), "first empty slot");
        let empty = empty.ok_or(RsqfFull)?;
        let first_block = q / BLOCK + 1;
        let last_block = empty / BLOCK;
        if (first_block..=last_block).any(|b| self.offsets[b] == u16::MAX) {
            return Err(RsqfFull);
        }

        let w = self.width;
        move_bits(&mut self.records, p * w, (p + 1) * w, (empty - p) * w);
        move_bits(&mut self.runends, p, p + 1, empty - p);
        self.write(p, remainder, value);
        if occupied {
            set_bit(&mut self.runends, p - 1, false);
        } else {
            set_bit(&mut self.occupieds, q, true);
        }
        set_bit(&mut self.runends, p, true);
        for offset in &mut self.offsets[first_block..=last_block] {
            *offset += 1;
        }
        self.len += 1;
        Ok(p)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// Values of `(q, remainder)`. Order is unspecified.
    pub fn get(&self, q: usize, remainder: u64) -> impl Iterator<Item = u64> + '_ {
        self.run(q)
            .filter(move |&(r, _)| r == remainder)
            .map(|(_, v)| v)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// All `(remainder, value)` of quotient `q`. Used to pick entries to promote or to check
    /// whether entries remain.
    pub fn run(&self, q: usize) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.run_bounds(q)
            .into_iter()
            .flat_map(|(start, end)| start..=end)
            .map(move |i| (self.remainder_at(i), self.value_at(i)))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    /// Removes one entry with value `value` from `(q, remainder)`. Returns `true` if removed.
    pub fn remove_one(&mut self, q: usize, remainder: u64, value: u64) -> bool {
        let Some((start, end)) = self.run_bounds(q) else {
            return false;
        };
        let Some(i) =
            (start..=end).find(|&i| self.remainder_at(i) == remainder && self.value_at(i) == value)
        else {
            return false;
        };
        self.remove_at(q, i, start, end);
        true
    }

    /// Removes slot `i` of run `q` (range `[start, end]`).
    ///
    /// Pulls back by one slot the following runs that are not in place (run start is not its own
    /// quotient). The range to pull ends before slot `j`. `j` is the first slot after run `q` that
    /// is empty or belongs to a run starting in place. Only blocks whose start slot is above `q`
    /// and below `j` get offset -1.
    fn remove_at(&mut self, q: usize, i: usize, start: usize, end: usize) {
        // Find the end of the range to pull before changing bits.
        let j = self.first_unshifted(end + 1);
        #[cfg(test)]
        assert_eq!(j, self.first_unshifted_by_runs(q, end), "shift end");

        if start == end {
            set_bit(&mut self.occupieds, q, false);
            set_bit(&mut self.runends, end, false);
        } else if i == end {
            set_bit(&mut self.runends, end, false);
            set_bit(&mut self.runends, end - 1, true);
        }
        let w = self.width;
        move_bits(&mut self.records, (i + 1) * w, i * w, (j - i - 1) * w);
        move_bits(&mut self.runends, i + 1, i, j - i - 1);
        set_bit(&mut self.runends, j - 1, false);
        self.write(j - 1, 0, 0);
        let mut b = q / BLOCK + 1;
        while b * BLOCK < j {
            debug_assert!(self.offsets[b] > 0, "offset of block {b} would go negative");
            self.offsets[b] -= 1;
            b += 1;
        }
        self.len -= 1;
    }

    /// Copy of the entire contents. Used to check that a failed operation changed nothing. Test
    /// only.
    #[cfg(test)]
    pub(crate) fn state(&self) -> RsqfState {
        (
            self.occupieds.clone(),
            self.runends.clone(),
            self.offsets.clone(),
            self.records.clone(),
            self.len,
        )
    }

    /// Reference for `first_empty`. Skips runs one by one. Test only.
    #[cfg(test)]
    fn first_empty_by_runs(&self, from: usize) -> Option<usize> {
        let mut x = from;
        while x < self.slots {
            match self.runend_le(x) {
                Some(end) if end >= x => x = end + 1,
                _ => return Some(x),
            }
        }
        None
    }

    /// Reference for `first_unshifted`. Follows runs after run `q` (end `end`) one by one, up to
    /// the end of a run that is not in place. Test only.
    #[cfg(test)]
    fn first_unshifted_by_runs(&self, q: usize, end: usize) -> usize {
        let mut tail = end;
        let mut cur = q;
        loop {
            match next_one(&self.occupieds, cur + 1) {
                // If the next quotient is at or below the end of the previous run, that run starts
                // at the slot after the end, so it is not in place.
                Some(next) if next <= tail => {
                    tail = next_one(&self.runends, tail + 1)
                        .expect("each occupied quotient has a runend");
                    cur = next;
                }
                _ => return tail + 1,
            }
        }
    }

    /// Recomputes from scratch and checks that the bitmaps and offsets match their definition. Test
    /// only.
    #[cfg(test)]
    fn check_invariants(&self) {
        let mut runs = Vec::new();
        let mut q_from = 0;
        let mut e_from = 0;
        while let Some(q) = next_one(&self.occupieds, q_from) {
            let e = next_one(&self.runends, e_from).expect("runend for every occupied quotient");
            runs.push((q, e));
            q_from = q + 1;
            e_from = e + 1;
        }
        assert_eq!(
            next_one(&self.runends, e_from),
            None,
            "runend without an occupied quotient"
        );
        let mut prev_end: Option<usize> = None;
        let mut total = 0;
        for &(q, e) in &runs {
            let start = prev_end.map_or(q, |p| (p + 1).max(q));
            assert!(start <= e, "run {q} ends at {e} before its start {start}");
            assert!(q < self.quotients);
            total += e - start + 1;
            prev_end = Some(e);
        }
        assert_eq!(total, self.len, "slot count differs from len");
        for (b, &offset) in self.offsets.iter().enumerate() {
            let x = b * BLOCK;
            let last = runs.iter().take_while(|&&(q, _)| q < x).last();
            let expected = last.map_or(0, |&(_, e)| (e + 1).saturating_sub(x));
            assert_eq!(offset as usize, expected, "offset of block {b}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{Scalar, Simd};
    use std::collections::BTreeMap;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn simd() -> Simd {
        Simd::detect().expect("tests need this architecture's SIMD path (AVX2 and BMI2 on x86-64)")
    }

    type Model = BTreeMap<(usize, u64), Vec<u64>>;

    /// Compares the contents of every quotient with the model. Value order is unspecified, so
    /// compare after sorting.
    fn assert_matches<C: Cpu>(f: &Rsqf<C>, model: &Model) {
        let mut seen = 0;
        for q in 0..f.quotients {
            let mut got: Vec<(u64, u64)> = f.run(q).collect();
            got.sort_unstable();
            let mut want: Vec<(u64, u64)> = model
                .range((q, 0)..=(q, u64::MAX))
                .flat_map(|(&(_, r), vs)| vs.iter().map(move |&v| (r, v)))
                .collect();
            want.sort_unstable();
            assert_eq!(got, want, "quotient {q}");
            seen += got.len();
        }
        assert_eq!(seen, f.len());
    }

    /// How quotients are chosen in the random workload.
    #[derive(Clone, Copy, Debug)]
    enum Keys {
        Uniform,
        /// Crowds half into the last three quotients, so runs are pushed into the spare slots.
        HotTail,
        /// Uses only block boundaries (multiples of 64 and the slot before).
        BlockEdges,
    }

    fn snapshot<C: Cpu>(f: &Rsqf<C>) -> RsqfState {
        f.state()
    }

    /// Compares random inserts and removes with the model. A narrow remainder makes the same key
    /// occur often. Rechecks invariants from scratch at every step for small tables and every 31
    /// steps for large ones.
    fn random_workload<C: Cpu>(
        cpu: C,
        (quotients, rbits, vbits, max_load): (usize, u32, u32, f64),
        keys_by: Keys,
        seed: u64,
    ) {
        let mut f = Rsqf::new(quotients, rbits, vbits, max_load, cpu).unwrap();
        let mut model = Model::new();
        let mut keys: Vec<(usize, u64, u64)> = Vec::new();
        let mut rng = Rng(seed);
        let every = if quotients <= 256 { 1 } else { 31 };
        let steps = 20 * quotients.max(64);
        for step in 0..steps {
            // The first half mostly fills; the second half mixes inserts and removes and runs long
            // at high occupancy.
            let fill = step < steps / 2;
            if keys.is_empty() || rng.below(100) < if fill { 80 } else { 50 } {
                let q = match keys_by {
                    Keys::Uniform => rng.below(quotients as u64) as usize,
                    Keys::HotTail if rng.below(2) == 0 => {
                        quotients - 1 - rng.below(3.min(quotients) as u64) as usize
                    }
                    Keys::HotTail => rng.below(quotients as u64) as usize,
                    Keys::BlockEdges => {
                        let edge = 64 * rng.below(quotients as u64 / 64 + 1) as usize;
                        edge.saturating_sub(rng.below(2) as usize)
                            .min(quotients - 1)
                    }
                };
                let r = rng.next() & mask(rbits);
                let v = rng.next() & mask(vbits);
                let before = snapshot(&f);
                match f.insert(q, r, v) {
                    Ok(slot) => {
                        assert_eq!(
                            (f.remainder_at(slot), f.value_at(slot)),
                            (r, v),
                            "insert returned another slot"
                        );
                        model.entry((q, r)).or_default().push(v);
                        keys.push((q, r, v));
                    }
                    Err(RsqfFull) => assert_eq!(snapshot(&f), before, "Full changed the table"),
                }
            } else {
                let at = rng.below(keys.len() as u64) as usize;
                let (q, r, v) = keys.swap_remove(at);
                assert!(f.remove_one(q, r, v), "stored ({q}, {r}, {v}) not found");
                let vs = model.get_mut(&(q, r)).unwrap();
                let pos = vs.iter().position(|&x| x == v).unwrap();
                vs.swap_remove(pos);
                if vs.is_empty() {
                    model.remove(&(q, r));
                }
            }
            if step % every == 0 {
                f.check_invariants();
            }
        }
        f.check_invariants();
        assert_matches(&f, &model);
    }

    #[test]
    fn random_workload_matches_model() {
        let configs = [
            ((1000, 3, 7, 0.95), Keys::Uniform),
            ((4096, 8, 32, 0.95), Keys::Uniform),
            ((300, 1, 0, 0.95), Keys::Uniform),
            ((2048, 64, 64, 0.98), Keys::Uniform),
            ((1, 4, 4, 1.0), Keys::Uniform),
            ((63, 2, 3, 1.0), Keys::Uniform),
            ((65, 2, 3, 1.0), Keys::HotTail),
            ((129, 5, 9, 1.0), Keys::BlockEdges),
            ((700, 3, 5, 0.98), Keys::HotTail),
            ((1000, 6, 6, 0.98), Keys::BlockEdges),
        ];
        for (seed, (shape, keys_by)) in configs.into_iter().enumerate() {
            random_workload(simd(), shape, keys_by, seed as u64 + 1);
        }
    }

    #[test]
    fn random_workload_matches_model_on_scalar_path() {
        random_workload(Scalar, (1500, 5, 13, 0.95), Keys::Uniform, 9);
        random_workload(Scalar, (200, 3, 3, 1.0), Keys::HotTail, 10);
    }

    #[test]
    fn running_out_of_slack_is_full_and_changes_nothing() {
        // Leave almost no spare slots and crowd entries into the last quotient, pushing to the end
        // of the table.
        let mut f = Rsqf::new(128, 4, 4, 1.0, simd()).unwrap();
        f.slots = 130;
        let mut stored = 0;
        loop {
            let before = snapshot(&f);
            match f.insert(127, 1, stored % 16) {
                Ok(_) => stored += 1,
                Err(RsqfFull) => {
                    assert_eq!(snapshot(&f), before);
                    break;
                }
            }
        }
        // Only three slots, from quotient 127 up to slot 129, are usable.
        assert_eq!(stored, 3);
        f.check_invariants();
    }

    #[test]
    fn offset_limit_is_full_and_changes_nothing() {
        // Stretching one run at quotient 0 makes the offset of block 1 reach the u16 limit.
        let mut f = Rsqf::new(1 << 17, 0, 0, 1.0, Scalar).unwrap();
        // The run starts at slot 0, so if its end reaches slot 64 + 65534, the offset of block 1
        // becomes 65535.
        for _ in 0..64 + u16::MAX as usize {
            f.insert(0, 0, 0).unwrap();
        }
        let before = snapshot(&f);
        assert_eq!(f.insert(0, 0, 0), Err(RsqfFull));
        assert_eq!(snapshot(&f), before);
        assert_eq!(f.offsets[1], u16::MAX);
        assert_eq!(f.len(), 64 + u16::MAX as usize);
        f.check_invariants();
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn quotient_out_of_range_panics() {
        let mut f = Rsqf::new(64, 4, 4, 1.0, Scalar).unwrap();
        let _ = f.insert(64, 0, 0);
    }

    #[test]
    #[should_panic(expected = "remainder too wide")]
    fn too_wide_remainder_panics() {
        let mut f = Rsqf::new(64, 4, 4, 1.0, Scalar).unwrap();
        let _ = f.insert(0, 16, 0);
    }

    #[test]
    fn max_len_is_at_least_one_and_at_most_quotients() {
        assert_eq!(Rsqf::new(3, 4, 4, 0.1, Scalar).unwrap().capacity(), 1);
        assert_eq!(Rsqf::new(64, 4, 4, 1.0, Scalar).unwrap().capacity(), 64);
    }

    #[test]
    fn one_key_can_hold_many_values() {
        // One run spans several blocks and pushes the runs after it.
        let mut f = Rsqf::new(1024, 4, 16, 0.95, simd()).unwrap();
        for v in 0..400 {
            f.insert(10, 3, v).unwrap();
        }
        f.insert(11, 1, 7).unwrap();
        f.insert(500, 2, 8).unwrap();
        f.check_invariants();
        let mut got: Vec<u64> = f.get(10, 3).collect();
        got.sort_unstable();
        assert_eq!(got, (0..400).collect::<Vec<_>>());
        assert_eq!(f.get(11, 1).collect::<Vec<_>>(), [7]);
        for v in (0..400).rev() {
            assert!(f.remove_one(10, 3, v));
            if v % 37 == 0 {
                f.check_invariants();
            }
        }
        assert_eq!(f.get(10, 3).count(), 0);
        assert_eq!(f.get(11, 1).collect::<Vec<_>>(), [7]);
        assert_eq!(f.get(500, 2).collect::<Vec<_>>(), [8]);
        f.check_invariants();
    }

    #[test]
    fn duplicate_key_and_value_are_kept_and_removed_one_at_a_time() {
        let mut f = Rsqf::new(64, 8, 8, 1.0, simd()).unwrap();
        for _ in 0..3 {
            f.insert(5, 9, 1).unwrap();
        }
        assert_eq!(f.get(5, 9).count(), 3);
        assert!(f.remove_one(5, 9, 1));
        assert_eq!(f.get(5, 9).count(), 2);
        assert!(!f.remove_one(5, 9, 2));
        assert!(!f.remove_one(6, 9, 1));
        f.check_invariants();
    }

    #[test]
    fn insert_stops_at_capacity_without_changes() {
        let mut f = Rsqf::new(200, 6, 10, 0.9, simd()).unwrap();
        let mut rng = Rng(5);
        let mut model = Model::new();
        while f.len() < f.capacity() {
            let (q, r, v) = (rng.below(200) as usize, rng.below(64), rng.below(1024));
            f.insert(q, r, v).unwrap();
            model.entry((q, r)).or_default().push(v);
        }
        assert_eq!(f.capacity(), 180);
        assert_eq!(f.insert(0, 0, 0), Err(RsqfFull));
        f.check_invariants();
        assert_matches(&f, &model);
    }

    #[test]
    fn last_quotients_spill_into_the_slack_slots() {
        let mut f = Rsqf::new(128, 2, 4, 1.0, simd()).unwrap();
        for v in 0..100 {
            f.insert(127, 1, v % 16).unwrap();
        }
        f.insert(126, 0, 3).unwrap();
        f.check_invariants();
        assert_eq!(f.get(127, 1).count(), 100);
        assert_eq!(f.get(126, 0).collect::<Vec<_>>(), [3]);
    }

    #[test]
    fn widths_round_trip_at_their_limits() {
        for (rbits, vbits) in [(0, 0), (0, 64), (64, 0), (1, 1), (13, 51), (64, 64)] {
            let mut f = Rsqf::new(256, rbits, vbits, 1.0, simd()).unwrap();
            let r = mask(rbits) & 0xA5A5_A5A5_A5A5_A5A5;
            let v = mask(vbits) & 0x5A5A_5A5A_5A5A_5A5A;
            for q in [0, 1, 63, 64, 255] {
                f.insert(q, r, v).unwrap();
                f.insert(q, mask(rbits), mask(vbits)).unwrap();
            }
            for q in [0, 1, 63, 64, 255] {
                let mut got: Vec<(u64, u64)> = f.run(q).collect();
                got.sort_unstable();
                let mut want = vec![(r, v), (mask(rbits), mask(vbits))];
                want.sort_unstable();
                assert_eq!(got, want, "rbits {rbits} vbits {vbits} q {q}");
            }
            f.check_invariants();
        }
    }

    #[test]
    fn move_bits_matches_bit_by_bit_copy() {
        let mut rng = Rng(11);
        for _ in 0..3000 {
            let words: Vec<u64> = (0..6).map(|_| rng.next()).collect();
            let total = 6 * 64;
            let len = rng.below(total as u64 / 2) as usize;
            let from = rng.below((total - len) as u64 + 1) as usize;
            let to = rng.below((total - len) as u64 + 1) as usize;
            let mut want = words.clone();
            let source: Vec<bool> = (0..len).map(|k| bit(&words, from + k)).collect();
            for (k, &on) in source.iter().enumerate() {
                set_bit(&mut want, to + k, on);
            }
            let mut got = words.clone();
            move_bits(&mut got, from, to, len);
            assert_eq!(got, want, "from {from} to {to} len {len}");
        }
    }

    #[test]
    fn config_is_validated() {
        assert_eq!(
            Rsqf::new(0, 8, 8, 0.9, Scalar).err(),
            Some(RsqfError::NoQuotients)
        );
        assert_eq!(
            Rsqf::new(64, 65, 8, 0.9, Scalar).err(),
            Some(RsqfError::RemainderBits(65))
        );
        assert_eq!(
            Rsqf::new(64, 8, 65, 0.9, Scalar).err(),
            Some(RsqfError::ValueBits(65))
        );
        assert_eq!(
            Rsqf::new(64, 8, 8, 0.0, Scalar).err(),
            Some(RsqfError::MaxLoad)
        );
        assert_eq!(
            Rsqf::new(64, 8, 8, 1.5, Scalar).err(),
            Some(RsqfError::MaxLoad)
        );
        assert_eq!(
            Rsqf::new(usize::MAX, 8, 8, 0.9, Scalar).err(),
            Some(RsqfError::TooLarge)
        );
    }

    #[test]
    fn heap_bytes_counts_slack_and_metadata() {
        let f = Rsqf::new(1 << 16, 16, 32, 0.95, Scalar).unwrap();
        // Includes 48 bits per slot plus 2.25 bits of metadata, and about 2560 spare slots.
        let per_quotient = f.heap_bytes() as f64 * 8.0 / (1 << 16) as f64;
        assert!(
            (50.0..52.5).contains(&per_quotient),
            "{per_quotient} bits per quotient"
        );
        assert!(f.slots >= (1 << 16) + 2560);
    }
}
