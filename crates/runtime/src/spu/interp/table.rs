//! The instruction set: what to run for each opcode.
//!
//! An opcode is a prefix of the first 11 bits, so a table of 2,048 handlers finds the instruction
//! in one load, and each handler knows its own operands. The table is built when this is compiled,
//! which fails if two opcodes overlap.

use std::sync::atomic::Ordering;

use super::ops::{self, b, carry, double, h, hi, lo, negated, preferred, product, w};
use super::ops::{bytes, each, halfwords, words, words3};
use super::word::Word;
use super::{Cpu, Flow};
use crate::spu::Q;
use crate::spu::float;

type Run = unsafe fn(Cpu, Word) -> Flow;

/// An instruction: its name, how many bits its opcode has, and those bits.
pub struct Entry {
    pub name: &'static str,
    bits: u32,
    opcode: usize,
    run: Run,
}

impl Entry {
    /// The indices whose first bits are this opcode.
    const fn range(&self) -> (usize, usize) {
        let spare = 11 - self.bits;
        (self.opcode << spare, (self.opcode + 1) << spare)
    }
}

/// Instructions that write a register.
///
/// `name opcode/bits operand` for each encoding of one operation, and then the value: of the
/// register `ra` and that operand, and for some also of the old contents of the one written, or of
/// the thread's floating-point mode.
macro_rules! compute {
    ($($($name:ident $opcode:literal/$bits:literal $operand:ident),+ => $value:tt;)*) => {
        &[$($(Entry {
            name: stringify!($name),
            bits: $bits,
            opcode: $opcode,
            // SAFETY: the caller's context.
            run: |c, i| unsafe {
                let v = value!(c, i, operand::$operand(c, i), $value);
                c.set(i.rt(), v);
                Flow::Next
            },
        }),+),*]
    };
}
macro_rules! value {
    ($c:ident, $i:ident, $operand:expr, (|$a:ident, $b:ident $(, $t:ident)? $(; $f:ident)?| $value:expr)) => {{
        let ($a, $b) = ($c.reg($i.ra()), $operand);
        $(let $t = $c.reg($i.rt());)?
        $(let $f = $c.fpu;)?
        $value
    }};
}

/// Instructions with three registers to read and a fourth to write.
macro_rules! compute3 {
    ($($name:ident $opcode:literal => |$a:ident, $b:ident, $t:ident $(; $f:ident)?| $value:expr;)*) => {
        &[$(Entry {
            name: stringify!($name),
            bits: 4,
            opcode: $opcode,
            // SAFETY: the caller's context.
            run: |c, i| unsafe {
                let ($a, $b, $t) = (c.reg(i.ra()), c.reg(i.rb()), c.reg(i.rt()));
                $(let $f = c.fpu;)?
                c.set(i.rc(), $value);
                Flow::Next
            },
        }),*]
    };
}

/// The rest.
macro_rules! act {
    ($($($name:ident $opcode:literal/$bits:literal),+ => |$c:ident, $i:ident| $flow:expr;)*) => {
        &[$($(Entry {
            name: stringify!($name),
            bits: $bits,
            opcode: $opcode,
            #[allow(unused_unsafe, reason = "some do nothing")]
            // SAFETY: the caller's context.
            run: |$c, $i| unsafe { $flow },
        }),+),*]
    };
}

/// What `compute` takes as the second operand.
mod operand {
    use super::{Cpu, Q, Word};

    /// The register `rb`.
    pub unsafe fn rb(c: Cpu, i: Word) -> Q {
        // SAFETY: the caller's context.
        unsafe { c.reg(i.rb()) }
    }
    pub unsafe fn w10(_: Cpu, i: Word) -> Q {
        i.w10()
    }
    pub unsafe fn h10(_: Cpu, i: Word) -> Q {
        i.h10()
    }
    pub unsafe fn b10(_: Cpu, i: Word) -> Q {
        i.b10()
    }
    pub unsafe fn w7(_: Cpu, i: Word) -> Q {
        i.w7()
    }
    pub unsafe fn h7(_: Cpu, i: Word) -> Q {
        i.h7()
    }
    /// The scale of a conversion.
    pub unsafe fn i8(_: Cpu, i: Word) -> i32 {
        i.scale()
    }
    /// The whole instruction, for one with an immediate of its own.
    pub unsafe fn word(_: Cpu, i: Word) -> Word {
        i
    }
}

/// What the code a program writes for itself is made of (`code::stub`): loads and stores, branches
/// and a little arithmetic.
const SIMPLE: &[&[Entry]] = &[
    compute! {
        a 0x0C0/11 rb, ai 0x01C/8 w10 => (|a, b| words(a, b, u32::wrapping_add));
        sf 0x040/11 rb => (|a, b| words(b, a, u32::wrapping_sub));
        xori 0x044/8 w10 => (|a, b| words(a, b, |a, b| a ^ b));
        il 0x081/9 word => (|_a, i| Q::splat(i.s16()));
        ilhu 0x082/9 word => (|_a, i| Q::splat(i.u16() << 16));
        ila 0x021/7 word => (|_a, i| Q::splat(i.0 >> 7 & 0x3_FFFF));
        iohl 0x0C1/9 word => (|_a, i, t| each(t, |t| t | i.u16()));
    },
    act! {
        lqd 0x034/8 => |c, i| c.load(i, c.word(i.ra()).wrapping_add(i.i10() << 4));
        lqa 0x061/9 => |c, i| c.load(i, i.absolute());
        lqr 0x067/9 => |c, i| c.load(i, i.relative(c.pc()));
        stqd 0x024/8 => |c, i| c.store(i, c.word(i.ra()).wrapping_add(i.i10() << 4));
        stqa 0x041/9 => |c, i| c.store(i, i.absolute());
        stqr 0x047/9 => |c, i| c.store(i, i.relative(c.pc()));

        // To an address in the instruction. The ones with a link leave the return address.
        br 0x064/9 => |c, i| Flow::Jump(i.relative(c.pc()));
        bra 0x060/9 => |_c, i| Flow::Jump(i.absolute());
        brsl 0x066/9 => |c, i| { c.link(i); Flow::Jump(i.relative(c.pc())) };
        brasl 0x062/9 => |c, i| { c.link(i); Flow::Jump(i.absolute()) };
        brz 0x040/9 => |c, i| c.branch_if(c.word(i.rt()) == 0, i);
        brnz 0x042/9 => |c, i| c.branch_if(c.word(i.rt()) != 0, i);
        brhz 0x044/9 => |c, i| c.branch_if(c.word(i.rt()) & 0xFFFF == 0, i);
        brhnz 0x046/9 => |c, i| c.branch_if(c.word(i.rt()) & 0xFFFF != 0, i);

        // To an address in a register, read before the link is written: they may be the same.
        bi 0x1A8/11 => |c, i| c.jump(i, c.word(i.ra()));
        bisl 0x1A9/11 => |c, i| { let to = c.word(i.ra()); c.link(i); c.jump(i, to) };
        iret 0x1AA/11 => |c, i| c.interrupt_return(i);
        // Only if an event it has enabled is pending.
        bisled 0x1AB/11 => |c, i| {
            let to = c.word(i.ra());
            c.link(i);
            if (*c.ctx).event_status.load(Ordering::Acquire) & (*c.ctx).event_mask == 0 {
                Flow::Next
            } else {
                c.jump(i, to)
            }
        };
        biz 0x128/11 => |c, i| c.jump_if(c.word(i.rt()) == 0, i);
        binz 0x129/11 => |c, i| c.jump_if(c.word(i.rt()) != 0, i);
        bihz 0x12A/11 => |c, i| c.jump_if(c.word(i.rt()) & 0xFFFF == 0, i);
        bihnz 0x12B/11 => |c, i| c.jump_if(c.word(i.rt()) & 0xFFFF != 0, i);

        // Hints, and an order nothing here departs from.
        nop 0x201/11, lnop 0x001/11, sync 0x002/11, dsync 0x003/11,
        hbr 0x1AC/11, hbra 0x008/7, hbrr 0x009/7 => |_c, _i| Flow::Next;
    },
];

const REST: &[&[Entry]] = &[
    compute! {
        ah 0x0C8/11 rb, ahi 0x01D/8 h10 => (|a, b| halfwords(a, b, u16::wrapping_add));
        sfi 0x00C/8 w10 => (|a, b| words(b, a, u32::wrapping_sub));
        sfh 0x048/11 rb, sfhi 0x00D/8 h10 => (|a, b| halfwords(b, a, u16::wrapping_sub));
        addx 0x340/11 rb => (|a, b, t| words3(a, b, t, |a, b, t| a.wrapping_add(b).wrapping_add(t & 1)));
        sfx 0x341/11 rb => (|a, b, t| words3(a, b, t, |a, b, t| b.wrapping_add(!a).wrapping_add(t & 1)));
        cg 0x0C2/11 rb => (|a, b| words(a, b, |a, b| carry(a, b, 0)));
        cgx 0x342/11 rb => (|a, b, t| words3(a, b, t, |a, b, t| carry(a, b, t & 1)));
        bg 0x042/11 rb => (|a, b| words(a, b, |a, b| carry(!a, b, 1)));
        bgx 0x343/11 rb => (|a, b, t| words3(a, b, t, |a, b, t| carry(!a, b, t & 1)));
        absdb 0x053/11 rb => (|a, b| bytes(a, b, u8::abs_diff));
        avgb 0x0D3/11 rb => (|a, b| bytes(a, b, |a, b| (u16::from(a) + u16::from(b)).div_ceil(2) as u8));
        sumb 0x253/11 rb => (|a, b| ops::sumb(a, b));

        // 16 by 16 bits: the low halfwords, or the high ones of `..hh..`.
        mpy 0x3C4/11 rb, mpyi 0x074/8 w10 => (|a, b| words(a, b, |a, b| product(lo(a), lo(b))));
        mpyu 0x3CC/11 rb, mpyui 0x075/8 w10 => (|a, b| words(a, b, |a, b| (a & 0xFFFF) * (b & 0xFFFF)));
        mpyh 0x3C5/11 rb => (|a, b| words(a, b, |a, b| product(hi(a), lo(b)) << 16));
        mpys 0x3C7/11 rb => (|a, b| words(a, b, |a, b| hi(product(lo(a), lo(b))).cast_unsigned()));
        mpyhh 0x3C6/11 rb => (|a, b| words(a, b, |a, b| product(hi(a), hi(b))));
        mpyhhu 0x3CE/11 rb => (|a, b| words(a, b, |a, b| (a >> 16) * (b >> 16)));
        mpyhha 0x346/11 rb => (|a, b, t| words3(a, b, t, |a, b, t| t.wrapping_add(product(hi(a), hi(b)))));
        mpyhhau 0x34E/11 rb => (|a, b, t| words3(a, b, t, |a, b, t| t.wrapping_add((a >> 16) * (b >> 16))));

        and 0x0C1/11 rb, andi 0x014/8 w10, andhi 0x015/8 h10, andbi 0x016/8 b10
            => (|a, b| words(a, b, |a, b| a & b));
        or 0x041/11 rb, ori 0x004/8 w10, orhi 0x005/8 h10, orbi 0x006/8 b10
            => (|a, b| words(a, b, |a, b| a | b));
        xor 0x241/11 rb, xorhi 0x045/8 h10, xorbi 0x046/8 b10 => (|a, b| words(a, b, |a, b| a ^ b));
        nand 0x0C9/11 rb => (|a, b| words(a, b, |a, b| !(a & b)));
        nor 0x049/11 rb => (|a, b| words(a, b, |a, b| !(a | b)));
        eqv 0x249/11 rb => (|a, b| words(a, b, |a, b| !(a ^ b)));
        andc 0x2C1/11 rb => (|a, b| words(a, b, |a, b| a & !b));
        orc 0x2C9/11 rb => (|a, b| words(a, b, |a, b| a | !b));
        orx 0x1F0/11 rb => (|a, _b| preferred(a.orx()));

        ceq 0x3C0/11 rb, ceqi 0x07C/8 w10 => (|a, b| words(a, b, |a, b| w(a == b)));
        ceqh 0x3C8/11 rb, ceqhi 0x07D/8 h10 => (|a, b| halfwords(a, b, |a, b| h(a == b)));
        ceqb 0x3D0/11 rb, ceqbi 0x07E/8 b10 => (|x, y| bytes(x, y, |x, y| b(x == y)));
        cgt 0x240/11 rb, cgti 0x04C/8 w10
            => (|a, b| words(a, b, |a, b| w(a.cast_signed() > b.cast_signed())));
        cgth 0x248/11 rb, cgthi 0x04D/8 h10
            => (|a, b| halfwords(a, b, |a, b| h(a.cast_signed() > b.cast_signed())));
        cgtb 0x250/11 rb, cgtbi 0x04E/8 b10
            => (|x, y| bytes(x, y, |x, y| b(x.cast_signed() > y.cast_signed())));
        clgt 0x2C0/11 rb, clgti 0x05C/8 w10 => (|a, b| words(a, b, |a, b| w(a > b)));
        clgth 0x2C8/11 rb, clgthi 0x05D/8 h10 => (|a, b| halfwords(a, b, |a, b| h(a > b)));
        clgtb 0x2D0/11 rb, clgtbi 0x05E/8 b10 => (|x, y| bytes(x, y, |x, y| b(x > y)));

        // Shifts to the right take their count negated.
        shl 0x05B/11 rb, shli 0x07B/11 w7 => (|a, b| words(a, b, ops::shl));
        shlh 0x05F/11 rb, shlhi 0x07F/11 h7 => (|a, b| halfwords(a, b, ops::shl16));
        rot 0x058/11 rb, roti 0x078/11 w7 => (|a, b| words(a, b, |a, b| a.rotate_left(b & 31)));
        roth 0x05C/11 rb, rothi 0x07C/11 h7
            => (|a, b| halfwords(a, b, |a, b| a.rotate_left(u32::from(b & 15))));
        rotm 0x059/11 rb, rotmi 0x079/11 w7 => (|a, b| words(a, b, |a, b| ops::shr(a, negated(b, 64))));
        rothm 0x05D/11 rb, rothmi 0x07D/11 h7 => (|a, b| halfwords(a, b, ops::shr16));
        rotma 0x05A/11 rb, rotmai 0x07A/11 w7 => (|a, b| words(a, b, |a, b| ops::sar(a, negated(b, 64))));
        rotmah 0x05E/11 rb, rotmahi 0x07E/11 h7 => (|a, b| halfwords(a, b, ops::sar16));

        // The whole register, by bits, bytes, or bytes with the count in bits.
        shlqbi 0x1DB/11 rb, shlqbii 0x1FB/11 w7 => (|a, b| ops::quad_shl(a, b.0[0] & 7));
        rotqbi 0x1D8/11 rb, rotqbii 0x1F8/11 w7 => (|a, b| ops::quad_rot(a, b.0[0] & 7));
        rotqmbi 0x1D9/11 rb, rotqmbii 0x1F9/11 w7 => (|a, b| ops::quad_shr(a, negated(b.0[0], 8)));
        shlqby 0x1DF/11 rb, shlqbyi 0x1FF/11 w7 => (|a, b| ops::quad_shl(a, 8 * (b.0[0] & 31)));
        rotqby 0x1DC/11 rb, rotqbyi 0x1FC/11 w7 => (|a, b| ops::quad_rot(a, 8 * (b.0[0] & 15)));
        rotqmby 0x1DD/11 rb, rotqmbyi 0x1FD/11 w7 => (|a, b| ops::quad_shr(a, 8 * negated(b.0[0], 32)));
        shlqbybi 0x1CF/11 rb => (|a, b| ops::quad_shl(a, 8 * (b.0[0] >> 3 & 31)));
        rotqbybi 0x1CC/11 rb => (|a, b| ops::quad_rot(a, 8 * (b.0[0] >> 3 & 15)));
        rotqmbybi 0x1CD/11 rb => (|a, b| ops::quad_shr(a, 8 * negated(b.0[0] >> 3, 32)));

        cbx 0x1D4/11 rb, cbd 0x1F4/11 w7 => (|a, b| ops::insert(a.0[0].wrapping_add(b.0[0]), 1));
        chx 0x1D5/11 rb, chd 0x1F5/11 w7 => (|a, b| ops::insert(a.0[0].wrapping_add(b.0[0]), 2));
        cwx 0x1D6/11 rb, cwd 0x1F6/11 w7 => (|a, b| ops::insert(a.0[0].wrapping_add(b.0[0]), 4));
        cdx 0x1D7/11 rb, cdd 0x1F7/11 w7 => (|a, b| ops::insert(a.0[0].wrapping_add(b.0[0]), 8));
        gb 0x1B0/11 rb => (|a, _b| ops::gather_words(a));
        gbh 0x1B1/11 rb => (|a, _b| ops::gather_halves(a));
        gbb 0x1B2/11 rb => (|a, _b| ops::gather_bytes(a));
        fsm 0x1B4/11 rb => (|a, _b| ops::spread_words(a.0[0]));
        fsmh 0x1B5/11 rb => (|a, _b| ops::spread_halves(a.0[0]));
        fsmb 0x1B6/11 rb => (|a, _b| ops::spread_bytes(a.0[0]));
        fsmbi 0x065/9 word => (|_a, i| ops::spread_bytes(i.u16()));
        ilh 0x083/9 word => (|_a, i| Q::splat(i.u16() * 0x1_0001));

        clz 0x2A5/11 rb => (|a, _b| each(a, u32::leading_zeros));
        cntb 0x2B4/11 rb => (|a, b| bytes(a, b, |a, _| a.count_ones() as u8));
        xsbh 0x2B6/11 rb => (|a, b| halfwords(a, b, |a, _| (a as i8 as i16).cast_unsigned()));
        xshw 0x2AE/11 rb => (|a, _b| each(a, |a| lo(a).cast_unsigned()));
        xswd 0x2A6/11 rb => (|a, _b| Q([ops::sar(a.0[1], 31), a.0[1], ops::sar(a.0[3], 31), a.0[3]]));

        // Single precision.
        fa 0x2C4/11 rb => (|a, b; f| a.fa(b, f));
        fs 0x2C5/11 rb => (|a, b; f| a.fs(b, f));
        fm 0x2C6/11 rb => (|a, b; f| a.fm(b, f));
        fceq 0x3C2/11 rb => (|a, b| words(a, b, |a, b| w(float::key32(a) == float::key32(b))));
        fcgt 0x2C2/11 rb => (|a, b| words(a, b, |a, b| w(float::key32(a) > float::key32(b))));
        fcmeq 0x3CA/11 rb => (|a, b| words(a, b, |a, b| w(ops::magnitude(a) == ops::magnitude(b))));
        fcmgt 0x2CA/11 rb => (|a, b| words(a, b, |a, b| w(ops::magnitude(a) > ops::magnitude(b))));
        frest 0x1B8/11 rb => (|a, _b| each(a, float::frest));
        frsqest 0x1B9/11 rb => (|a, _b| each(a, float::frsqest));
        fi 0x3D4/11 rb => (|a, b| words(a, b, float::fi));
        cflts 0x1D8/10 i8 => (|a, scale| ops::cflts(a, scale));
        cfltu 0x1D9/10 i8 => (|a, scale| ops::cfltu(a, scale));
        csflt 0x1DA/10 i8 => (|a, scale| ops::csflt(a, scale));
        cuflt 0x1DB/10 i8 => (|a, scale| ops::cuflt(a, scale));

        dfa 0x2CC/11 rb => (|a, b| double::add(a, b));
        dfs 0x2CD/11 rb => (|a, b| double::sub(a, b));
        dfm 0x2CE/11 rb => (|a, b| double::mul(a, b));
        dfma 0x35C/11 rb => (|a, b, t| double::mul_add(a, b, t));
        dfms 0x35D/11 rb => (|a, b, t| double::mul_sub(a, b, t));
        dfnms 0x35E/11 rb => (|a, b, t| double::negated(double::mul_sub(a, b, t)));
        dfnma 0x35F/11 rb => (|a, b, t| double::negated(double::mul_add(a, b, t)));
        dfceq 0x3C3/11 rb => (|a, b| double::compare(a, b, |a, b| a == b));
        dfcgt 0x2C3/11 rb => (|a, b| double::compare(a, b, |a, b| a > b));
        dfcmeq 0x3CB/11 rb => (|a, b| double::compare(a, b, |a, b| a.abs() == b.abs()));
        dfcmgt 0x2CB/11 rb => (|a, b| double::compare(a, b, |a, b| a.abs() > b.abs()));
        dftsv 0x3BF/11 word => (|a, i| double::is_special(a, i.rb() as u32));
        fesd 0x3B8/11 rb => (|a, _b| double::extend(a));
        frds 0x3B9/11 rb => (|a, _b| double::round(a));

        // The special registers and the floating-point status aren't kept.
        mfspr 0x00C/11 rb, fscrrd 0x398/11 rb => (|_a, _b| Q::ZERO);
    },
    compute3! {
        selb 0x8 => |a, b, t| a.sel(b, t);
        shufb 0xB => |a, b, t| ops::shufb(a, b, t);
        mpya 0xC => |a, b, t| words3(a, b, t, |a, b, t| product(lo(a), lo(b)).wrapping_add(t));
        fnms 0xD => |a, b, t; f| a.fnms(b, t, f);
        fma 0xE => |a, b, t; f| a.fma(b, t, f);
        fms 0xF => |a, b, t; f| ops::fms(a, b, t, f);
    },
    act! {
        lqx 0x1C4/11 => |c, i| c.load(i, c.word(i.ra()).wrapping_add(c.word(i.rb())));
        stqx 0x144/11 => |c, i| c.store(i, c.word(i.ra()).wrapping_add(c.word(i.rb())));

        // The channel is where other instructions have `ra`. One may end the run from inside.
        rdch 0x00D/11 => |c, i| c.read_channel(i);
        rchcnt 0x00F/11 => |c, i| c.count_channel(i);
        wrch 0x10D/11 => |c, i| c.write_channel(i);

        stop 0x000/11 => |c, i| c.stop(i.0 & 0x3FFF);
        // Without a code of its own.
        stopd 0x140/11 => |c, _i| c.stop(0x3FFF);
        // A program's assertions.
        heq 0x3D8/11 => |c, i| c.halt_if(c.word(i.ra()) == c.word(i.rb()));
        heqi 0x07F/8 => |c, i| c.halt_if(c.word(i.ra()) == i.i10());
        hgt 0x258/11 => |c, i| c.halt_if(c.word(i.ra()).cast_signed() > c.word(i.rb()).cast_signed());
        hgti 0x04F/8 => |c, i| c.halt_if(c.word(i.ra()).cast_signed() > i.i10().cast_signed());
        hlgt 0x2D8/11 => |c, i| c.halt_if(c.word(i.ra()) > c.word(i.rb()));
        hlgti 0x05F/8 => |c, i| c.halt_if(c.word(i.ra()) > i.i10());

        mtspr 0x10C/11, fscrwr 0x3BA/11 => |_c, _i| Flow::Next;
    },
];

/// # Safety
/// `c` has this thread's running context.
unsafe fn unknown(c: Cpu, i: Word) -> Flow {
    // SAFETY: the caller's.
    unsafe {
        eprintln!(
            "[spu_interp] 0x{:08X} at LS 0x{:05X} is no instruction",
            i.0,
            c.pc()
        );
        c.halted()
    }
}

static RUN: [Run; 2048] = {
    let mut table: [Run; 2048] = [unknown; 2048];
    let mut taken = [false; 2048];
    let mut set = 0;
    while set < 2 {
        let lists = if set == 0 { SIMPLE } else { REST };
        let mut l = 0;
        while l < lists.len() {
            let mut e = 0;
            while e < lists[l].len() {
                let entry = &lists[l][e];
                let (mut at, end) = entry.range();
                while at < end {
                    assert!(!taken[at], "two instructions with one opcode");
                    taken[at] = true;
                    table[at] = entry.run;
                    at += 1;
                }
                e += 1;
            }
            l += 1;
        }
        set += 1;
    }
    table
};

static IS_SIMPLE: [bool; 2048] = {
    let mut table = [false; 2048];
    let mut l = 0;
    while l < SIMPLE.len() {
        let mut e = 0;
        while e < SIMPLE[l].len() {
            let (mut at, end) = SIMPLE[l][e].range();
            while at < end {
                table[at] = true;
                at += 1;
            }
            e += 1;
        }
        l += 1;
    }
    table
};

/// What to run for `i`.
#[inline]
pub fn handler(i: Word) -> Run {
    RUN[(i.0 >> 21) as usize]
}

/// Whether `i` is one of those a program's own stubs are made of.
#[inline]
pub fn is_simple(i: Word) -> bool {
    IS_SIMPLE[(i.0 >> 21) as usize]
}

/// Every instruction, with the first word that is one and how many bits its opcode has.
#[cfg(test)]
pub fn all() -> impl Iterator<Item = (&'static str, u32, u32)> {
    SIMPLE
        .iter()
        .chain(REST)
        .flat_map(|l| l.iter())
        .map(|e| (e.name, (e.opcode as u32) << (32 - e.bits), e.bits))
}
