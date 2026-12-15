//! Index-based candidate streaming for the GPU and CPU searches.
//!
//! Yields fixed `[u16; 12]` arrays of BIP-39 word indices. With 10-12 known
//! words, each missing word is written once into every combination of open
//! positions. With more than 12 words, [`stream_pool`] yields every ordered
//! selection of 12. Two missing words used to be inserted in both orders, which
//! emitted every finished phrase twice.

use itertools::Itertools;

/// Streams every candidate as 12 word indices.
///
/// `known` has 10, 11, or 12 indices. Each of the `12 - known.len()` open
/// positions ranges over `0..wordlist_len`.
pub fn stream(known: Vec<u16>, wordlist_len: usize) -> impl Iterator<Item = [u16; 12]> + Send {
    stream_slots(known, wordlist_len, 12).map(|v| {
        let mut a = [0u16; 12];
        a.copy_from_slice(&v);
        a
    })
}

/// Ordered selections of `take` words from a pool of `pool_len`.
///
/// This is `P(pool_len, take) = pool_len! / (pool_len - take)!`: every way to
/// choose `take` entries and arrange them. `None` when that product does not
/// fit in `usize`. A repeated word in the pool is a separate entry, so a phrase
/// can use it more than once.
pub fn total_ordered_selections(pool_len: usize, take: usize) -> Option<usize> {
    if take > pool_len {
        return None;
    }
    let mut count = 1usize;
    for i in 0..take {
        count = count.checked_mul(pool_len - i)?;
    }
    Some(count)
}

/// Every ordered 12-word selection from `words`, which has more than 12 entries.
pub fn stream_pool(words: Vec<u16>) -> impl Iterator<Item = [u16; 12]> + Send {
    ordered_selections(words, 12).map(|v| {
        let mut a = [0u16; 12];
        a.copy_from_slice(&v);
        a
    })
}

fn ordered_selections(words: Vec<u16>, take: usize) -> impl Iterator<Item = Vec<u16>> + Send {
    words.into_iter().permutations(take)
}

/// How many candidates [`stream`] yields for `known_len` known words and
/// `missing` slots filled from a wordlist of `wordlist_len` entries.
///
/// This is `C(known_len + missing, missing) * known_len! * wordlist_len^missing`:
/// one combination of open positions, every permutation of the known words, and
/// every filler index in those positions. It is the number of items `stream`
/// actually produces, including a repeated phrase when a filler index collides
/// with a known word.
pub fn total_candidates(known_len: usize, wordlist_len: usize, missing: usize) -> usize {
    let slots = known_len + missing;
    let mut positions = 1usize;
    for i in 0..missing {
        positions = positions * (slots - i) / (i + 1);
    }
    let mut count = positions * (1..=known_len).product::<usize>();
    for _ in 0..missing {
        count *= wordlist_len;
    }
    count
}

fn stream_slots(
    known: Vec<u16>,
    wordlist_len: usize,
    slots: usize,
) -> impl Iterator<Item = Vec<u16>> + Send {
    let n = known.len();
    known
        .into_iter()
        .permutations(n)
        .flat_map(move |base| Placement::new(base, slots, wordlist_len))
}

/// One permutation of the known words, with the open slots filled.
///
/// Missing positions advance as combinations (`i < j` when two are open), so
/// each placement is emitted once.
struct Placement {
    base: Vec<u16>,
    slots: usize,
    wordlist_len: usize,
    missing: usize,
    /// First open position. Also the only open position when `missing == 1`.
    pos_a: usize,
    /// Second open position. Unused when `missing < 2`.
    pos_b: usize,
    wa: usize,
    wb: usize,
    started: bool,
}

impl Placement {
    fn new(base: Vec<u16>, slots: usize, wordlist_len: usize) -> Self {
        let missing = slots - base.len();
        debug_assert!(missing <= 2, "only 10-12 known words are supported");
        debug_assert!(wordlist_len <= u16::MAX as usize);
        Self {
            base,
            slots,
            wordlist_len,
            missing,
            pos_a: 0,
            pos_b: 1,
            wa: 0,
            wb: 0,
            started: false,
        }
    }

    fn build(&self) -> Vec<u16> {
        let mut out = Vec::with_capacity(self.slots);
        let mut k = 0;
        for p in 0..self.slots {
            if self.missing >= 1 && p == self.pos_a {
                out.push(self.wa as u16);
            } else if self.missing == 2 && p == self.pos_b {
                out.push(self.wb as u16);
            } else {
                out.push(self.base[k]);
                k += 1;
            }
        }
        out
    }

    /// Next pair `(pos_a, pos_b)` with `pos_a < pos_b`, after the filler
    /// indices have wrapped. Returns false when the combinations are exhausted.
    fn advance_pair(&mut self) -> bool {
        self.pos_b += 1;
        if self.pos_b < self.slots {
            return true;
        }
        self.pos_a += 1;
        if self.pos_a + 1 >= self.slots {
            return false;
        }
        self.pos_b = self.pos_a + 1;
        true
    }

    fn advance_two(&mut self) -> bool {
        self.wb += 1;
        if self.wb < self.wordlist_len {
            return true;
        }
        self.wb = 0;
        self.wa += 1;
        if self.wa < self.wordlist_len {
            return true;
        }
        self.wa = 0;
        self.advance_pair()
    }
}

impl Iterator for Placement {
    type Item = Vec<u16>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.missing == 0 {
            if self.started {
                return None;
            }
            self.started = true;
            return Some(std::mem::take(&mut self.base));
        }
        if self.wordlist_len == 0 || self.missing > 2 {
            return None;
        }

        if self.missing == 1 {
            if !self.started {
                self.started = true;
            } else {
                self.wa += 1;
                if self.wa == self.wordlist_len {
                    self.wa = 0;
                    self.pos_a += 1;
                    if self.pos_a == self.slots {
                        return None;
                    }
                }
            }
            return Some(self.build());
        }

        if !self.started {
            self.started = true;
            self.pos_a = 0;
            self.pos_b = 1;
        } else if !self.advance_two() {
            return None;
        }
        Some(self.build())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn totals_for_a_twelve_word_phrase_count_each_open_position_once() {
        assert_eq!(total_candidates(12, 2048, 0), 479_001_600);
        // 12 open slots for the single missing word: 12! * 2048.
        assert_eq!(total_candidates(11, 2048, 1), 980_995_276_800);
        // C(12, 2) * 10! * 2048^2. Inserting the two words in either order
        // used to emit twice this many phrases (10! * 11 * 12 * 2048^2).
        assert_eq!(total_candidates(10, 2048, 2), 1_004_539_163_443_200);
        let old_double_insertion = 3_628_800usize * 11 * 12 * 2048 * 2048;
        assert_eq!(total_candidates(10, 2048, 2) * 2, old_double_insertion);
    }

    #[test]
    fn two_missing_words_on_a_three_slot_phrase_are_each_phrase_once() {
        let got: Vec<Vec<u16>> = stream_slots(vec![7], 1, 3).collect();
        assert_eq!(got, vec![vec![0, 0, 7], vec![0, 7, 0], vec![7, 0, 0]]);
        assert_eq!(got.len(), total_candidates(1, 1, 2));
    }

    #[test]
    fn one_missing_word_hits_every_slot_of_every_permutation() {
        let got: Vec<Vec<u16>> = stream_slots(vec![7, 8], 1, 3).collect();
        let set: HashSet<Vec<u16>> = got.iter().cloned().collect();
        let expect: HashSet<Vec<u16>> = [
            vec![0, 7, 8],
            vec![7, 0, 8],
            vec![7, 8, 0],
            vec![0, 8, 7],
            vec![8, 0, 7],
            vec![8, 7, 0],
        ]
        .into_iter()
        .collect();
        assert_eq!(set, expect);
        assert_eq!(got.len(), total_candidates(2, 1, 1));
        assert_eq!(got.len(), set.len());
    }

    #[test]
    fn no_missing_words_is_just_the_permutations() {
        let got: Vec<Vec<u16>> = stream_slots(vec![1, 2, 3], 9, 3).collect();
        let set: HashSet<Vec<u16>> = got.iter().cloned().collect();
        assert_eq!(got.len(), 6);
        assert_eq!(set.len(), 6);
        assert_eq!(got.len(), total_candidates(3, 9, 0));
        assert!(set.contains(&vec![1, 2, 3]));
        assert!(set.contains(&vec![3, 2, 1]));
    }

    #[test]
    fn stream_count_matches_total_without_insertion_order_duplicates() {
        // Fillers 0..3 never collide with the known indices, so each emitted
        // phrase is unique. C(4, 2) * 2! * 3^2 = 108.
        let got: Vec<Vec<u16>> = stream_slots(vec![50, 60], 3, 4).collect();
        assert_eq!(got.len(), 108);
        assert_eq!(got.len(), total_candidates(2, 3, 2));
        assert_eq!(got.iter().cloned().collect::<HashSet<_>>().len(), 108);
    }

    #[test]
    fn twelve_slots_cover_each_position_pair_and_filler_once() {
        let base: Vec<u16> = (100..110).collect();
        let wordlist_len = 2;
        let got: Vec<Vec<u16>> = Placement::new(base.clone(), 12, wordlist_len).collect();
        assert_eq!(got.len(), 66 * wordlist_len * wordlist_len);

        let mut seen = HashSet::new();
        for seq in &got {
            let known: Vec<u16> = seq.iter().copied().filter(|w| *w >= 100).collect();
            assert_eq!(known, base);
            let miss: Vec<usize> = seq
                .iter()
                .enumerate()
                .filter(|(_, w)| **w < 100)
                .map(|(p, _)| p)
                .collect();
            assert_eq!(miss.len(), 2);
            assert!(miss[0] < miss[1]);
            assert!(seen.insert((miss[0], miss[1], seq[miss[0]], seq[miss[1]])));
        }
        assert_eq!(seen.len(), got.len());
    }

    #[test]
    fn filler_that_collides_with_a_known_word_is_still_one_placement_each() {
        // Three placements, one identical phrase: the count is placements,
        // which is what the search loop walks.
        let got: Vec<Vec<u16>> = stream_slots(vec![0], 1, 3).collect();
        assert_eq!(got.len(), total_candidates(1, 1, 2));
        assert!(got.iter().all(|seq| seq == &vec![0, 0, 0]));
    }

    #[test]
    fn public_stream_matches_the_twelve_slot_generator() {
        let known: Vec<u16> = (100..110).collect();
        let from_slots: Vec<[u16; 12]> = stream_slots(known.clone(), 2, 12)
            .take(100)
            .map(|v| {
                let mut a = [0u16; 12];
                a.copy_from_slice(&v);
                a
            })
            .collect();
        let from_stream: Vec<[u16; 12]> = stream(known, 2).take(100).collect();
        assert_eq!(from_slots, from_stream);
    }

    #[test]
    fn pool_selections_cover_each_order_once() {
        let words: Vec<u16> = vec![10, 20, 30, 40, 50];
        let got: Vec<Vec<u16>> = ordered_selections(words.clone(), 3).collect();
        assert_eq!(got.len(), 60);
        assert_eq!(got.len(), total_ordered_selections(5, 3).unwrap());
        assert_eq!(got.iter().cloned().collect::<HashSet<_>>().len(), 60);
        for seq in &got {
            assert_eq!(seq.len(), 3);
            assert_eq!(seq.iter().collect::<HashSet<_>>().len(), 3);
            assert!(seq.iter().all(|w| words.contains(w)));
        }
    }

    #[test]
    fn twelve_word_pool_totals_match_the_factorial_growth() {
        assert_eq!(total_ordered_selections(12, 12), Some(479_001_600));
        assert_eq!(total_ordered_selections(13, 12), Some(13 * 479_001_600));
        assert_eq!(total_ordered_selections(11, 12), None);
        assert_eq!(total_ordered_selections(80, 12), None);
    }
}
