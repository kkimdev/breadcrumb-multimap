//! How to use a struct with several fields as the value. The bit layout is written once, in the
//! `BitRepr` implementation.

use breadcrumb_multimap::{BitRepr, BreadcrumbMultimap, Config};

/// Key: a player ID.
#[derive(Clone, Copy, Debug)]
struct PlayerKey(u32);

impl BitRepr for PlayerKey {
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.0 as u64
    }
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        PlayerKey(bits as u32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Melee,
    Ranged,
    Magic,
}

/// Value: a score and a kind. player 10 bits + points 6 bits + kind 2 bits = 18 bits.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Score {
    player: u16,
    points: u16,
    kind: Kind,
}

impl BitRepr for Score {
    // Place player, points, kind in that order, from the low bits.
    fn to_bits(&self, _num_bits: u32) -> u64 {
        self.player as u64 | (self.points as u64) << 10 | (self.kind as u64) << 16
    }
    // Read from the same positions as `to_bits`.
    fn from_bits(bits: u64, _num_bits: u32) -> Self {
        let kind = match (bits >> 16) & 0b11 {
            0 => Kind::Melee,
            1 => Kind::Ranged,
            _ => Kind::Magic,
        };
        Score {
            player: (bits & 0x3ff) as u16,
            points: ((bits >> 10) & 0x3f) as u16,
            kind,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A 32-bit key width matches PlayerKey (u32). The 18-bit value width must equal the bit count
    // of Score.
    let mut map: BreadcrumbMultimap<PlayerKey, Score> =
        BreadcrumbMultimap::new(Config::new(32, 18, 1 << 20))?;

    let player = PlayerKey(7);
    map.insert(
        &player,
        &Score {
            player: 700,
            points: 45,
            kind: Kind::Ranged,
        },
    )?;
    map.insert(
        &player,
        &Score {
            player: 3,
            points: 9,
            kind: Kind::Magic,
        },
    )?;

    // Receive a Score directly, without handling bits.
    for score in map.get_all(&player)? {
        println!("{score:?}");
    }
    Ok(())
}
