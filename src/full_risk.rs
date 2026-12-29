//! Computes the number of entries that can be inserted before the first `Full`, as an upper bound
//! on the `Full` probability. (internal)
//!
//! Model: `n` keys hash uniformly into `F` front buckets. The key count `X_f` of front `f` follows
//! a multinomial distribution. A front with overflowed entries is always full because of the
//! promotion rule. So the total number of entries in back and stash is exactly
//! `O = Σ_f max(0, X_f − a)` (`a` is the front slot count), and the stash entry count is
//! `O − (used back slots)`. Assuming empty back slots are never stranded (the stash is used only
//! after all `B` back slots are in use), `Full` happens only when `O ≥ S + B` (`S` is the stash
//! limit). This assumption is unproven. A key can use only two back buckets, so while one group
//! overflows, back slots elsewhere may be empty. In measurements, the mean computed under this
//! assumption matched the actual value to within 0.02 percentage points.
//!
//! Bound: for `θ ≥ 0`, `P(O ≥ t) ≤ exp(−θ·t) · E[exp(θ·O)]` (Chernoff). For a multinomial, this
//! expectation is exactly a generating-function coefficient:
//! `E[exp(θ·O)] = n!/F^n · [z^n] G_θ(z)^F`, `G_θ(z) = Σ_k z^k · exp(θ·max(0, k − a)) / k!`. All
//! coefficients are nonnegative, so `[z^n] H(z) ≤ H(z) / z^n` for any `z = e^s > 0`. Therefore
//! `ln P(O ≥ t) ≤ min_{θ ≥ 0, s} −θ·t + ln n! − n·ln F − n·s + F·ln G_θ(e^s)`. This form keeps the
//! effect of the fixed total entry count `n` (when one front receives more, the others receive
//! less), which matters most for small maps.
//! In place of `ln n!`, Robbins' Stirling upper bound `n·ln n − n + ½·ln(2πn) + 1/(12n)` is used,
//! so the result remains a bound.
//!
//! The objective is jointly convex in `(θ, s)` (`ln G_θ(e^s)` is a log-sum-exp of affine functions
//! of `(θ, s)`).
//! `θ` is found by golden-section search, and `s` at each `θ` by Newton iteration. Any `(θ, s)`
//! gives a valid bound, so an unfinished optimization only makes the result slightly conservative,
//! never wrong. The true probability `P(O ≥ t)` increases with `n`, so the probability is `≤ p` at
//! every entry count up to the `n` that the bisection finds.
//!
//! Failures this model does not include: the stash failing before its limit because the spare slots
//! at the end of the RSQF run out or a block offset hits its limit, and non-uniform keys. The
//! probability is for a single moment when there are `n` entries.

use std::f64::consts::PI;

/// The map structure needed to compute the first-`Full` probability. Determined by the
/// configuration. (internal)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OverflowModel {
    /// The number of front buckets `F`.
    pub(crate) front_buckets: u64,
    /// The slot count `a` of one front bucket.
    pub(crate) front_cap: u64,
    /// The total back slot count `B`.
    pub(crate) back_slots: u64,
    /// The number of entries the stash can hold, `S`. 0 if there is no stash.
    pub(crate) stash_slots: u64,
}

/// The number of golden-section search steps. The interval shrinks by `0.618^n`, locating θ
/// precisely enough.
const THETA_STEPS: usize = 40;
/// The upper limit of the θ search. A bound holds for any θ, so narrowing the range only makes the
/// result slightly conservative, never wrong. In the range of use (where the mean overflow is below
/// the threshold), the optimal θ is below 1, and a small range makes the series sum finish quickly.
const THETA_MAX: f64 = 3.0;
/// The iteration limit for finding `s`. Newton starts from the previous θ's `s`, so it usually
/// finishes in a few steps, and even bisection alone shrinks the interval by `2^-60`.
const NEWTON_STEPS: usize = 60;

/// The log of `G_θ(e^s)`, and the mean and variance of `k` when the terms
/// `z^k·exp(θ·max(0, k − a))/k!` are treated as weights.
struct Series {
    ln_sum: f64,
    mean: f64,
    var: f64,
}

impl OverflowModel {
    /// Assuming empty back slots are never stranded, the largest entry count at which the
    /// probability of `Full` is at most `p`.
    pub(crate) fn entries_within(&self, p: f64) -> u64 {
        self.max_entries(self.back_slots + self.stash_slots, p)
    }

    /// The largest `n` whose upper bound on `P(O ≥ threshold)` is at most `p`.
    fn max_entries(&self, threshold: u64, p: f64) -> u64 {
        assert!(p > 0.0 && p < 1.0, "probability {p} must be in (0, 1)");
        let ln_p = p.ln();
        // Since `O ≥ n − F·a`, `n ≥ F·a + threshold` guarantees `O ≥ threshold`.
        let (mut lo, mut hi) = (0u64, self.front_buckets * self.front_cap + threshold);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if self.ln_tail(mid, threshold) <= ln_p {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    /// An upper bound on `ln P(O ≥ t)` for `n` keys.
    fn ln_tail(&self, n: u64, t: u64) -> f64 {
        // `O ≤ n`, so `n < t` is impossible, and `t = 0` is always true.
        if n < t {
            return f64::NEG_INFINITY;
        }
        if t == 0 {
            return 0.0;
        }
        let (n, t, fronts) = (n as f64, t as f64, self.front_buckets as f64);
        let ln_fact = n * n.ln() - n + 0.5 * (2.0 * PI * n).ln() + 1.0 / (12.0 * n);
        let base = ln_fact - n * fronts.ln();
        let s0 = (n / fronts).ln();
        // The optimal `s` moves only slightly when θ changes, so start from the previous value.
        let mut s = s0;
        let mut objective = |theta: f64| {
            // The derivative in `s` is `F·mean − n`, which increases in `s`. The weights are
            // Poisson(n/F) times `exp(θ·max(0, k − a) − θ·k)`, which decreases in `k`, so at
            // `s = s0 − θ` the mean is at most `n/F`, and at `s = s0` it is at least that. The
            // optimal `s` therefore lies in this interval. For `θ ≥ 1` the weights have two peaks
            // around `a`, so Newton alone oscillates; a step that leaves the interval or does not
            // shrink it enough is replaced by bisection.
            let (mut lo, mut hi) = (s0 - theta, s0);
            s = s.clamp(lo, hi);
            // Every value computed at each `s` is a bound, so use the smallest of them.
            let mut best = f64::INFINITY;
            for _ in 0..NEWTON_STEPS {
                let series = self.series(s, theta);
                best = best.min(-theta * t + base - n * s + fronts * series.ln_sum);
                let slope = fronts * series.mean - n;
                if slope > 0.0 {
                    hi = s;
                } else {
                    lo = s;
                }
                let newton = s - slope / (fronts * series.var);
                let next = if newton > lo && newton < hi && (newton - s).abs() < 0.5 * (hi - lo) {
                    newton
                } else {
                    0.5 * (lo + hi)
                };
                if slope == 0.0 || (next - s).abs() < 1e-12 {
                    break;
                }
                s = next;
            }
            best
        };
        // The objective is convex in θ. At θ = 0 it is a small positive number on the order of the
        // Stirling error.
        let golden = (5f64.sqrt() - 1.0) / 2.0;
        let (mut lo, mut hi) = (0.0, THETA_MAX);
        let mut x1 = hi - golden * (hi - lo);
        let mut x2 = lo + golden * (hi - lo);
        let (mut f1, mut f2) = (objective(x1), objective(x2));
        for _ in 0..THETA_STEPS {
            if f1 <= f2 {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - golden * (hi - lo);
                f1 = objective(x1);
            } else {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + golden * (hi - lo);
                f2 = objective(x2);
            }
        }
        f1.min(f2).min(0.0)
    }

    /// The log of `G_θ(e^s) = Σ_k exp(k·s + θ·max(0, k − a) − ln k!)`, and the mean and variance of
    /// `k` when those terms are treated as weights.
    ///
    /// Terms are handled in log space and summed relative to the largest term so far (log-sum-exp),
    /// so adding very small and very large terms together does not overflow. The term ratio is
    /// `e^s/(k+1)` (`e^(s+θ)/(k+1)` for `k ≥ a`), so once `k` passes `e^(s+θ)` the terms keep
    /// shrinking. Stop when a term becomes `e^-40` times smaller than the largest term.
    fn series(&self, s: f64, theta: f64) -> Series {
        let a = self.front_cap;
        let peak = (s + theta).exp();
        let mut ln_fact = 0.0;
        let (mut max, mut m0, mut m1, mut m2) = (f64::NEG_INFINITY, 0.0, 0.0, 0.0);
        let mut k = 0u64;
        loop {
            let kf = k as f64;
            let ln_term = kf * s + theta * k.saturating_sub(a) as f64 - ln_fact;
            if ln_term > max {
                let scale = (max - ln_term).exp();
                (m0, m1, m2) = (m0 * scale, m1 * scale, m2 * scale);
                max = ln_term;
            }
            let w = (ln_term - max).exp();
            (m0, m1, m2) = (m0 + w, m1 + w * kf, m2 + w * kf * kf);
            if k > a && kf > peak && ln_term < max - 40.0 {
                break;
            }
            k += 1;
            ln_fact += (k as f64).ln();
        }
        let mean = m1 / m0;
        Series {
            ln_sum: max + m0.ln(),
            mean,
            var: (m2 / m0 - mean * mean).max(f64::MIN_POSITIVE),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Counts the fraction of random key insertions that reach `O ≥ t`. The bound must not be
    /// smaller than this fraction.
    #[test]
    fn tail_bound_is_above_the_sampled_frequency() {
        let model = OverflowModel {
            front_buckets: 16,
            front_cap: 6,
            back_slots: 0,
            stash_slots: 0,
        };
        let mut rng = Rng(3);
        let trials = 20_000;
        for (n, t) in [(80u64, 8u64), (90, 12), (100, 20), (96, 30)] {
            let mut hits = 0;
            for _ in 0..trials {
                let mut counts = [0u64; 16];
                for _ in 0..n {
                    counts[(rng.next() % 16) as usize] += 1;
                }
                let o: u64 = counts.iter().map(|&x| x.saturating_sub(6)).sum();
                hits += u64::from(o >= t);
            }
            let freq = hits as f64 / trials as f64;
            let bound = model.ln_tail(n, t).exp();
            // The bound must be at least the frequency even after subtracting the sampling error (3
            // standard deviations).
            let slack = 3.0 * (freq * (1.0 - freq) / trials as f64).sqrt();
            assert!(
                bound >= freq - slack,
                "n {n} t {t}: bound {bound} < freq {freq}"
            );
        }
    }

    #[test]
    fn entries_grow_with_probability() {
        let model = OverflowModel {
            front_buckets: 1 << 12,
            front_cap: 49,
            back_slots: (1 << 9) * 34,
            stash_slots: (2 << 12) * 95 / 100,
        };
        let entries = model.front_buckets * model.front_cap + model.back_slots + model.stash_slots;
        let mut last = 0;
        for p in [1e-12, 1e-9, 1e-6, 1e-3, 0.1, 0.5] {
            let assumed = model.entries_within(p);
            assert!(assumed < entries, "p {p}");
            assert!(assumed >= last, "p {p}");
            last = assumed;
        }
    }

    /// For large maps the bound concentrates near the mean. This is also a regression test for the
    /// bug where a small probability and a large θ produced 0·∞.
    #[test]
    fn large_maps_concentrate_near_the_pooled_mean() {
        let front_buckets = 1u64 << 20;
        let model = OverflowModel {
            front_buckets,
            front_cap: 49,
            back_slots: front_buckets / 8 * 34,
            stash_slots: 2 * front_buckets * 95 / 100,
        };
        let entries = (front_buckets * 49 + model.back_slots + model.stash_slots) as f64;
        let assumed = model.entries_within(1e-9) as f64 / entries;
        assert!((0.980..0.9816).contains(&assumed), "assumed {assumed}");
    }

    /// For small maps the effect of the fixed total entry count is large.
    /// A computation that uses only the stash as the threshold has an optimal θ above
    /// 1, so this is also a regression test for the bug where the `s` iteration oscillated between
    /// two peaks (the value that should be 80.3% was 67.6%).
    #[test]
    fn small_maps_use_the_fixed_total() {
        let front_buckets = 1u64 << 8;
        let model = OverflowModel {
            front_buckets,
            front_cap: 49,
            back_slots: front_buckets / 8 * 34,
            stash_slots: 2 * front_buckets * 95 / 100,
        };
        let entries = (front_buckets * 49 + model.back_slots + model.stash_slots) as f64;
        let assumed = model.entries_within(1e-6) as f64 / entries;
        let stash_only = model.max_entries(model.stash_slots, 1e-6) as f64 / entries;
        assert!((0.96..0.97).contains(&assumed), "assumed {assumed}");
        assert!(
            (0.81..0.82).contains(&stash_only),
            "stash only {stash_only}"
        );
    }

    #[test]
    #[should_panic(expected = "must be in (0, 1)")]
    fn probability_outside_the_open_interval_panics() {
        let model = OverflowModel {
            front_buckets: 8,
            front_cap: 49,
            back_slots: 8 * 34,
            stash_slots: 15,
        };
        model.entries_within(1.0);
    }
}
