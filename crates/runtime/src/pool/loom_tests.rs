//! [`super::team`] on loom: every interleaving of a caller and its helpers. A batch that is read
//! after its caller has left, a task done twice or a wake that is lost fails here.

mod sync {
    pub use loom::hint::spin_loop as pause;
    pub use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    pub use loom::sync::{Condvar, Mutex, MutexGuard};
}

#[path = "team.rs"]
#[allow(clippy::duplicate_mod, reason = "on loom's types here")]
#[allow(dead_code, reason = "some of it is for the callers alone")]
mod team;

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::thread;
use team::Team;

fn model(f: impl Fn() + Sync + Send + 'static) {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = Some(3);
    b.check(f);
}

/// What each task writes: loom reports two at once, or a read here that isn't after it.
struct Out(Vec<UnsafeCell<u32>>);
// SAFETY: loom watches every access.
unsafe impl Sync for Out {}

fn batch(team: &Team, tasks: usize) {
    let out = Out((0..tasks).map(|_| UnsafeCell::new(0)).collect());
    let out = &out;
    // SAFETY: one task each, and after the run nobody.
    team.run(tasks, |i| out.0[i].with_mut(|x| unsafe { *x += 1 }));
    for x in &out.0 {
        // SAFETY: as above.
        assert_eq!(x.with(|x| unsafe { *x }), 1);
    }
}

#[test]
fn a_batch_is_done_once_the_caller_goes_on() {
    model(|| {
        let team = Arc::new(Team::new());
        let helper = thread::spawn({
            let team = Arc::clone(&team);
            move || team.serve()
        });
        batch(&team, 2);
        batch(&team, 2);
        team.stop();
        helper.join().unwrap();
    });
}

#[test]
fn two_callers_share_a_helper() {
    model(|| {
        let team = Arc::new(Team::new());
        let start = |f: fn(&Team)| {
            let team = Arc::clone(&team);
            thread::spawn(move || f(&team))
        };
        let helper = start(Team::serve);
        let other = start(|t| batch(t, 2));
        batch(&team, 2);
        other.join().unwrap();
        team.stop();
        helper.join().unwrap();
    });
}
