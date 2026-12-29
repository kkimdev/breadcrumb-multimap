//! An exact multimap built on the BCF (breadcrumb filter) layout, which splits a key into a bucket
//! index and remainder bits.
//!
//! The public API is only:
//! - [`BreadcrumbMultimap`]: a multimap over key type `K` and value type `V`. Key and value widths
//!   are set at run time through [`Config`].
//! - [`BitRepr`]: the bit representation that key and value types implement. The crate implements
//!   it for no type.
//! - [`Values`]: the iterator over the values of one key.
//! - [`Config`], [`ConfigError`], [`Error`], [`InsertWithError`]: configuration and errors.
//! - [`Capacity`]: capacity (maximum entries, the stash's share of them, actual memory) computed
//!   from the configuration alone.
//! - [`ResizableMultimap`], [`ResizableConfig`], [`ResizableValues`]: a multimap that resizes
//!   itself incrementally to fit its entry count.

mod arch;
mod full_risk;
mod map;
mod raw;
mod resizable;

pub use map::{
    BitRepr, BreadcrumbMultimap, Capacity, Config, ConfigError, Error, InsertWithError, Values,
};
pub use resizable::{MAX_VALUES_PER_KEY, ResizableConfig, ResizableMultimap, ResizableValues};

/// The exact RSQF that receives entries overflowing from BCMM groups.
mod rsqf;

/// Reads `width` bits from `data` starting at bit position `start`, low bits first. (internal)
#[inline]
pub(crate) fn read_bits(data: &[u8], start: usize, width: u32) -> u128 {
    // Fast path: read 8 bytes from the start byte at once, shift, and mask. Adding the start bit
    // offset (0..7) must still fit in 64 bits.
    let byte = start / 8;
    let shift = start % 8;
    if width as usize + shift <= 64 && byte + 8 <= data.len() {
        let word = u64::from_le_bytes(data[byte..byte + 8].try_into().unwrap());
        let mask = u64::MAX.checked_shr(64 - width).unwrap_or(0);
        return u128::from((word >> shift) & mask);
    }
    let width = width as usize;
    let mut value = 0u128;
    let mut done = 0usize;
    // Read in pieces that each fit within one byte.
    while done < width {
        let pos = start + done;
        let shift = pos % 8;
        let take = (8 - shift).min(width - done);
        let bits = (data[pos / 8] >> shift) & ((1u16 << take) - 1) as u8;
        value |= (bits as u128) << done;
        done += take;
    }
    value
}

/// Writes `value` into `width` bits of `data` starting at bit position `start`, low bits first.
/// (internal)
#[inline]
pub(crate) fn write_bits(data: &mut [u8], start: usize, width: u32, value: u128) {
    // Fast path: read 8 bytes from the start byte, change only the target bits, and write them
    // back.
    let byte = start / 8;
    let shift = start % 8;
    if width as usize + shift <= 64 && byte + 8 <= data.len() {
        let slot: &mut [u8; 8] = (&mut data[byte..byte + 8]).try_into().unwrap();
        let word = u64::from_le_bytes(*slot);
        let mask = u64::MAX.checked_shr(64 - width).unwrap_or(0) << shift;
        let bits = ((value as u64) << shift) & mask;
        *slot = ((word & !mask) | bits).to_le_bytes();
        return;
    }
    let width = width as usize;
    let mut done = 0usize;
    // Write in pieces that each fit within one byte.
    while done < width {
        let pos = start + done;
        let shift = pos % 8;
        let take = (8 - shift).min(width - done);
        let field = ((1u16 << take) - 1) as u8;
        let bits = ((value >> done) as u8 & field) << shift;
        let mask = field << shift;
        let byte = &mut data[pos / 8];
        *byte = (*byte & !mask) | bits;
        done += take;
    }
}
