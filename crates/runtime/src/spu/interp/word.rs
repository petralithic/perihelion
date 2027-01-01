//! An instruction's fields.

use crate::spu::Q;
use crate::spu::ls::LS_SIZE;

const LS_MASK: u32 = LS_SIZE as u32 - 1;

/// One instruction as it is in local store. The opcode is its first 4 to 11 bits.
#[derive(Clone, Copy)]
pub struct Word(pub u32);

impl Word {
    /// The register most instructions write.
    #[inline]
    pub const fn rt(self) -> usize {
        self.0 as usize & 0x7F
    }
    #[inline]
    pub const fn ra(self) -> usize {
        (self.0 >> 7) as usize & 0x7F
    }
    #[inline]
    pub const fn rb(self) -> usize {
        (self.0 >> 14) as usize & 0x7F
    }
    /// The register the instructions with three operands write.
    #[inline]
    pub const fn rc(self) -> usize {
        (self.0 >> 21) as usize & 0x7F
    }

    /// The 10-bit immediate, sign-extended.
    #[inline]
    pub const fn i10(self) -> u32 {
        ((self.0 << 8).cast_signed() >> 22).cast_unsigned()
    }
    #[inline]
    pub const fn u16(self) -> u32 {
        self.0 >> 7 & 0xFFFF
    }
    /// The 16-bit immediate, sign-extended.
    #[inline]
    pub const fn s16(self) -> u32 {
        ((self.0 << 9).cast_signed() >> 16).cast_unsigned()
    }

    /// The 10-bit immediate in every word.
    #[inline]
    pub const fn w10(self) -> Q {
        Q([self.i10(); 4])
    }
    /// In every halfword.
    #[inline]
    pub const fn h10(self) -> Q {
        Q([(self.i10() & 0xFFFF) * 0x1_0001; 4])
    }
    /// Its low 8 bits in every byte.
    #[inline]
    pub const fn b10(self) -> Q {
        Q([(self.i10() & 0xFF) * 0x0101_0101; 4])
    }
    /// The 7-bit immediate in every word. It is a shift count or an offset into a quadword, so
    /// its sign makes no difference.
    #[inline]
    pub const fn w7(self) -> Q {
        Q([self.rb() as u32; 4])
    }
    #[inline]
    pub const fn h7(self) -> Q {
        Q([self.rb() as u32 * 0x1_0001; 4])
    }
    /// The 8-bit scale of a conversion.
    #[inline]
    pub const fn scale(self) -> i32 {
        (self.0 >> 14 & 0xFF).cast_signed()
    }

    /// An address in words from the start of local store.
    #[inline]
    pub const fn absolute(self) -> u32 {
        self.s16() << 2 & LS_MASK
    }
    /// An address in words from this instruction, which is at `pc`.
    #[inline]
    pub const fn relative(self, pc: u32) -> u32 {
        pc.wrapping_add(self.s16() << 2) & LS_MASK
    }
}
