//! What a title says about visibility: which draws have their pixels counted, where a count goes, and which
//! draws are only made when a count isn't 0 (SET_RENDER_ENABLE). It asks with an object's depth and draws the
//! object in colour some hundred draws later, in the same frame, so the GPU has to answer itself: the backend is
//! told ([`Backend::visibility`]) and the CPU never waits.
//!
//! The registers are looked at where it matters, at a draw and at a report, not as they are written. A draw that
//! waits for a count the backend was not told of is made.
//!
//! Counting costs about 1 ms a frame each of GPU and driver time for 500 objects (M1 Pro), and mostly saves
//! nothing that shows: where nothing of an object was seen, the depth test hides its colour as well. So nothing is
//! counted, and every draw made, until a draw waits that isn't tested against depth, such as a lamp's flare; from
//! there on all of it is.
//!
//! `RSX_VISIBILITY=1`: from the start. `RSX_VISIBILITY=0`: never.

use crate::rsx::be_proxy::Fx;
use crate::rsx::be_proxy::backend::{Backend, visibility as say};
use crate::rsx::dispatch::Rsx;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;

const CLEAR_REPORT: u32 = 0x17C8;
const COUNT_PIXELS: u32 = 0x17CC;
const RENDER_ENABLE: u32 = 0x1E98;
const DEPTH_FUNC: u32 = 0x0A6C;
const ALWAYS: u32 = 0x207;
const DEPTH_TEST_ENABLE: u32 = 0x0A74;
/// GET_REPORT's kind for the pixels that passed the depth test.
const PIXELS: u32 = 1;
/// Where reports go: a DMA context.
const REPORTS: u32 = 0x1A8;

pub(super) struct Visible {
    /// Something is counted: a draw needed it.
    on: bool,
    /// The clears looked at so far, by how often the register was written.
    clears: u32,
    counting: bool,
    /// The last report's number; 0 before the first.
    last: u32,
    /// By where it went, the report there: a context and an offset.
    there: HashMap<u64, u32, BuildHasherDefault<Fx>>,
    /// What SET_RENDER_ENABLE said when `wait` was looked up, and `last` then.
    asked: (u32, u32),
    /// The report the backend's draws wait for, 0 for none.
    wait: u32,
}

/// The draw waits for a count that alone can hide it.
fn needs(rsx: &Rsx) -> bool {
    rsx.reg(RENDER_ENABLE) >> 24 == 2
        && (rsx.reg(DEPTH_TEST_ENABLE) & 1 == 0 || rsx.reg(DEPTH_FUNC) == ALWAYS)
}

/// `word`'s low 24 bits are the offset.
fn place(rsx: &Rsx, word: u32) -> u64 {
    u64::from(rsx.reg(REPORTS)) << 32 | u64::from(word & 0xFF_FFFF)
}

impl Visible {
    /// None when it is off.
    pub(super) fn new(said: Option<&str>) -> Option<Self> {
        (!said.is_some_and(|v| v.starts_with('0'))).then(|| Self {
            on: said.is_some_and(|v| v.starts_with('1')),
            clears: 0,
            counting: false,
            last: 0,
            there: HashMap::default(),
            asked: (0, 0),
            wait: 0,
        })
    }

    fn cleared(&mut self, rsx: &Rsx, be: &Backend) {
        let clears = rsx.seen[(CLEAR_REPORT >> 2) as usize];
        if std::mem::replace(&mut self.clears, clears) != clears {
            tell(be, say::CLEAR, 0);
        }
    }

    /// Before a draw.
    pub(super) fn draw(&mut self, rsx: &Rsx, be: &Backend) {
        if !self.on {
            if !needs(rsx) {
                return;
            }
            eprintln!(
                "[rsx engine] visibility is counted: a draw without a depth test waits for it"
            );
            self.on = true;
        }
        self.cleared(rsx, be);
        let counting = rsx.reg(COUNT_PIXELS) & 1 != 0;
        if std::mem::replace(&mut self.counting, counting) != counting {
            tell(be, say::COUNT, u32::from(counting));
        }
        let asked = (rsx.reg(RENDER_ENABLE), self.last);
        if self.asked == asked {
            return;
        }
        self.asked = asked;
        let wait = if asked.0 >> 24 == 2 {
            self.there.get(&place(rsx, asked.0)).copied().unwrap_or(0)
        } else {
            0
        };
        if std::mem::replace(&mut self.wait, wait) != wait {
            tell(be, say::WAIT, wait);
        }
    }

    /// The draw was left out: if it is counted, the count isn't whole.
    pub(super) fn left_out(&self, be: &Backend) {
        if self.counting {
            tell(be, say::LOST, 0);
        }
    }

    /// Reports from before a restart are not waited for.
    pub(super) fn restart(&mut self) {
        self.there.clear();
        self.asked = (u32::MAX, 0);
    }

    /// GET_REPORT: `word` is the kind above the offset.
    pub(super) fn report(&mut self, rsx: &Rsx, word: u32, be: &Backend) {
        if !self.on {
            return;
        }
        // One since the last draw came before this.
        self.cleared(rsx, be);
        let at = place(rsx, word);
        if word >> 24 != PIXELS {
            self.there.remove(&at);
            return;
        }
        self.last = self.last.wrapping_add(1).max(1);
        self.there.insert(at, self.last);
        tell(be, say::REPORT, self.last);
    }
}

fn tell(be: &Backend, what: u32, arg: u32) {
    if let Some(f) = be.visibility {
        // SAFETY: the live backend's function with its own `user`.
        unsafe { f(be.user, what, arg) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::ffi::c_void;

    type Said = RefCell<Vec<(u32, u32)>>;

    unsafe extern "C" fn note(user: *mut c_void, what: u32, arg: u32) {
        // SAFETY: `with`'s list.
        unsafe { &*user.cast::<Said>() }
            .borrow_mut()
            .push((what, arg));
    }

    fn with(f: impl FnOnce(&mut Visible, &mut Rsx, &Backend)) -> Vec<(u32, u32)> {
        let said = Said::default();
        let be = Backend {
            user: (&raw const said).cast_mut().cast(),
            visibility: Some(note),
            ..Backend::EMPTY
        };
        let mut rsx = crate::rsx::dispatch::tests::file();
        let mut v = Visible::new(Some("1")).expect("on");
        f(&mut v, &mut rsx, &be);
        said.into_inner()
    }

    #[test]
    fn a_draw_waits_for_the_last_count_at_its_place() {
        let said = with(|v, rsx, be| {
            rsx.method(COUNT_PIXELS, 1);
            rsx.method(CLEAR_REPORT, 1);
            v.draw(rsx, be);
            v.report(rsx, 0x0100_5000, be);
            rsx.method(CLEAR_REPORT, 1);
            v.draw(rsx, be);
            v.report(rsx, 0x0100_5010, be);
            rsx.method(RENDER_ENABLE, 0x0200_5000);
            v.draw(rsx, be);
            v.draw(rsx, be);
            // Counted again: the draw waits for the new one.
            v.report(rsx, 0x0100_5000, be);
            v.draw(rsx, be);
            rsx.method(RENDER_ENABLE, 0x0100_0000);
            v.draw(rsx, be);
        });
        assert_eq!(
            said,
            [
                (say::CLEAR, 0),
                (say::COUNT, 1),
                (say::REPORT, 1),
                (say::CLEAR, 0),
                (say::REPORT, 2),
                (say::WAIT, 1),
                (say::REPORT, 3),
                (say::WAIT, 3),
                (say::WAIT, 0),
            ]
        );
    }

    #[test]
    fn a_draw_that_waits_for_what_nobody_counted_is_made() {
        let said = with(|v, rsx, be| {
            v.report(rsx, 0x0100_5000, be);
            // Another context, another offset, and a place since used for something else.
            rsx.method(RENDER_ENABLE, 0x0200_5000);
            rsx.method(REPORTS, 8);
            v.draw(rsx, be);
            rsx.method(REPORTS, 0);
            rsx.method(RENDER_ENABLE, 0x0200_5010);
            v.draw(rsx, be);
            v.report(rsx, 0x0000_5000, be);
            rsx.method(RENDER_ENABLE, 0x0200_5000);
            v.draw(rsx, be);
        });
        assert_eq!(said, [(say::REPORT, 1)]);
    }

    #[test]
    fn nothing_is_counted_until_a_draw_needs_it() {
        let said = with(|v, rsx, be| {
            *v = Visible::new(None).expect("not off");
            rsx.method(COUNT_PIXELS, 1);
            rsx.method(DEPTH_TEST_ENABLE, 1);
            rsx.method(DEPTH_FUNC, 0x203);
            let object = |v: &mut Visible, rsx: &mut Rsx| {
                rsx.method(RENDER_ENABLE, 0x0100_0000);
                rsx.method(CLEAR_REPORT, 1);
                v.draw(rsx, be);
                v.report(rsx, 0x0100_5000, be);
                rsx.method(RENDER_ENABLE, 0x0200_5000);
                v.draw(rsx, be);
                v.left_out(be);
            };
            object(v, rsx);
            // The first that needs it is made: nobody counted.
            rsx.method(DEPTH_FUNC, ALWAYS);
            v.draw(rsx, be);
            rsx.method(DEPTH_FUNC, 0x203);
            object(v, rsx);
        });
        assert_eq!(
            said,
            [
                (say::CLEAR, 0),
                (say::COUNT, 1),
                (say::CLEAR, 0),
                (say::REPORT, 1),
                (say::WAIT, 1),
                (say::LOST, 0),
            ]
        );
        for (test, func, needed) in [(0, 0x203, true), (1, ALWAYS, true), (1, 0x203, false)] {
            let mut rsx = crate::rsx::dispatch::tests::file();
            rsx.method(DEPTH_TEST_ENABLE, test);
            rsx.method(DEPTH_FUNC, func);
            assert!(!needs(&rsx), "it waits for nothing");
            rsx.method(RENDER_ENABLE, 0x0200_5000);
            assert_eq!(needs(&rsx), needed);
        }
    }

    #[test]
    fn a_draw_left_out_is_told_while_it_is_counted() {
        let said = with(|v, rsx, be| {
            v.draw(rsx, be);
            v.left_out(be);
            rsx.method(COUNT_PIXELS, 1);
            v.draw(rsx, be);
            v.left_out(be);
        });
        assert_eq!(said, [(say::COUNT, 1), (say::LOST, 0)]);
    }

    #[test]
    fn a_clear_between_two_reports_goes_between_them() {
        let said = with(|v, rsx, be| {
            v.report(rsx, 0x0100_5000, be);
            rsx.method(CLEAR_REPORT, 1);
            v.report(rsx, 0x0100_5010, be);
        });
        assert_eq!(said, [(say::REPORT, 1), (say::CLEAR, 0), (say::REPORT, 2)]);
        let off = Visible::new(Some("0"));
        assert!(off.is_none());
    }
}
