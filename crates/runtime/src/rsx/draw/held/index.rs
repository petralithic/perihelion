//! Which slots are at an address. Every texture unit of every draw asks, so it may not cost a walk
//! over the list.

const BUCKETS: usize = 2048;
const END: u16 = u16::MAX;

/// Chains of slots by the hash of their address, each in slot order.
pub(super) struct Index {
    heads: Box<[u16; BUCKETS]>,
    /// The address of each slot and the one after it in its chain.
    slots: Vec<((u32, u32), u16)>,
}

impl Default for Index {
    fn default() -> Self {
        Self {
            heads: Box::new([END; BUCKETS]),
            slots: Vec::new(),
        }
    }
}

const fn bucket((location, offset): (u32, u32)) -> usize {
    let at = ((location as u64) << 32) | offset as u64;
    (at.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize
}

impl Index {
    pub fn build(&mut self, addresses: impl Iterator<Item = (u32, u32)>) {
        self.heads.fill(END);
        self.slots.clear();
        self.slots.extend(addresses.map(|at| (at, END)));
        for (i, (at, next)) in self.slots.iter_mut().enumerate().rev() {
            let head = &mut self.heads[bucket(*at)];
            #[allow(clippy::cast_possible_truncation, reason = "the lists hold far fewer")]
            let slot = i as u16;
            *next = std::mem::replace(head, slot);
        }
    }

    /// The slots at an address, lowest first.
    pub fn at(&self, location: u32, offset: u32) -> impl Iterator<Item = usize> + '_ {
        let at = (location, offset);
        let mut slot = self.heads[bucket(at)];
        std::iter::from_fn(move || {
            loop {
                let i = usize::from(slot);
                let &(address, next) = self.slots.get(i)?;
                slot = next;
                if address == at {
                    return Some(i);
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_at_an_address_come_in_order() {
        let mut index = Index::default();
        assert_eq!(index.at(0, 0).count(), 0);
        let addresses: Vec<_> = (0..3000u32).map(|i| (i % 2, (i / 2 % 700) << 8)).collect();
        index.build(addresses.iter().copied());
        for at in [(0, 0), (1, 0), (1, 699 << 8), (0, 5), (2, 0)] {
            let all: Vec<_> = (0..addresses.len())
                .filter(|&i| addresses[i] == at)
                .collect();
            assert_eq!(index.at(at.0, at.1).collect::<Vec<_>>(), all, "{at:?}");
        }
        index.build(std::iter::empty());
        assert_eq!(index.at(0, 0).count(), 0);
    }
}
