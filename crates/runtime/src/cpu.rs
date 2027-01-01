//! How the runtime's threads wait, and on Windows which cores they run on.
//!
//! Waits come in two styles. With CPUs to spare a thread waiting on another spins for a while,
//! for the lowest hand-off latency; on a small CPU it steps aside early and sleeps, freeing the
//! CPU the other thread needs ([`few_cpus`]). The rule is 16 CPU threads. On Windows a CPU with
//! two core classes always sleeps: spinners would hold its fast cores doing nothing while the
//! threads that wake with real work land on efficiency cores and move between them, which
//! scatters frame times. `APH_CPU_WAITS=spin|sleep` forces a style there.
//!
//! Placement (Windows, [`windows`]): with 6 or more fast cores a hybrid CPU keeps the game on
//! them, and the two threads that set the frame rate on most PCs, the RSX FIFO walker and the
//! PPU main thread, get a physical core each on SMT CPUs. Elsewhere the system places threads.

#[cfg(any(windows, test))]
mod plan {
    //! The decisions, apart from the calls that read the CPU and apply them.

    /// One logical processor the process may run on.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CpuSet {
        pub id: u32,
        pub core: u8,
        pub llc: u8,
        pub class: u8,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct Topology {
        /// Empty when Windows gave no details.
        pub sets: Vec<CpuSet>,
        /// Logical processors within the process affinity.
        pub threads: usize,
        /// The affinity is narrower than the system's: someone set it by hand.
        pub user_mask: bool,
    }

    fn distinct(values: impl Iterator<Item = u8>) -> usize {
        let mut seen = [false; 256];
        values
            .filter(|&v| !std::mem::replace(&mut seen[usize::from(v)], true))
            .count()
    }

    /// A physical core's logical processors.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Core {
        pub core: u8,
        pub llc: u8,
        pub ids: Vec<u32>,
    }

    impl Topology {
        pub fn classes(&self) -> usize {
            distinct(self.sets.iter().map(|s| s.class))
        }
        pub fn caches(&self) -> usize {
            distinct(self.sets.iter().map(|s| s.llc))
        }
        pub fn cores(&self) -> usize {
            distinct(self.sets.iter().map(|s| s.core))
        }
        /// The logical processors of the highest efficiency class.
        pub fn fast(&self) -> impl Iterator<Item = &CpuSet> {
            let top = self.sets.iter().map(|s| s.class).max();
            self.sets.iter().filter(move |s| Some(s.class) == top)
        }
        pub fn fast_cores(&self) -> usize {
            distinct(self.fast().map(|s| s.core))
        }
        /// The physical cores: all, or the fast ones.
        pub fn core_list(&self, fast_only: bool) -> Vec<Core> {
            let top = self.sets.iter().map(|s| s.class).max();
            let mut out: Vec<Core> = Vec::new();
            for s in &self.sets {
                if fast_only && Some(s.class) != top {
                    continue;
                }
                match out.iter_mut().find(|c| c.core == s.core) {
                    Some(c) => c.ids.push(s.id),
                    None => out.push(Core {
                        core: s.core,
                        llc: s.llc,
                        ids: vec![s.id],
                    }),
                }
            }
            out
        }
    }

    /// The wait style, and why.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Waits {
        /// Sleep early.
        pub sleep: bool,
        /// For a reason other than the thread count: the SPU idle wait's short form too.
        pub short_spins: bool,
        pub why: &'static str,
    }

    pub fn waits(setting: Option<&str>, t: &Topology) -> Waits {
        let (sleep, short_spins, why) = match setting {
            Some("spin") => (false, false, "spin (APH_CPU_WAITS)"),
            Some("sleep") => (true, true, "sleep (APH_CPU_WAITS)"),
            _ if t.classes() > 1 => (true, true, "sleep (hybrid CPU)"),
            _ if (1..16).contains(&t.threads) => (true, false, "sleep (under 16 CPU threads)"),
            _ => (false, false, "spin (16+ CPU threads)"),
        };
        Waits {
            sleep,
            short_spins,
            why,
        }
    }

    /// A spin limit for this CPU: `ns` of its own pauses, within an eighth and twice `legacy`,
    /// the count the limit was tuned as on a CPU whose pause is 11.9 ns.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "between 8 and twice a u32 count"
    )]
    pub fn spin_count(legacy: u32, ns: u32, pause_ns: f64) -> u32 {
        let legacy = f64::from(legacy);
        (f64::from(ns) / pause_ns)
            .max((legacy / 8.0).max(8.0))
            .min(legacy * 2.0)
            .round() as u32
    }

    /// What to do for the walker and the main thread.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Quiet {
        Nothing,
        /// A step up in priority for the walker, so SPU lanes don't preempt it.
        RaiseWalker {
            cores: usize,
        },
        /// A core for the walker, one for the main thread when there is one to spare, and the
        /// logical processors left to every other thread.
        Cores {
            walker: Core,
            main: Option<Core>,
            rest: Vec<u32>,
        },
    }

    /// `force` (`APH_QUIET_CORES=1`) applies it with a hand-set affinity and on 4 or 5 cores.
    pub fn quiet(t: &Topology, fast_only: bool, force: bool) -> Quiet {
        if t.sets.is_empty() || (t.user_mask && !force) {
            return Quiet::Nothing;
        }
        let cores = t.core_list(fast_only);
        let enough = cores.len() >= 6 || (force && cores.len() >= 4);
        if !enough {
            return Quiet::Nothing;
        }
        if cores.iter().all(|c| c.ids.len() == 1) {
            return Quiet::RaiseWalker { cores: cores.len() };
        }
        // From the L3 group with the most cores (the first of equals), its last ones: core 0
        // takes most of the system's interrupts.
        let sharing = |llc| cores.iter().filter(|c| c.llc == llc).count();
        let most = cores.iter().map(|c| sharing(c.llc)).max().unwrap_or(0);
        let Some(llc) = cores.iter().map(|c| c.llc).find(|&l| sharing(l) == most) else {
            return Quiet::Nothing;
        };
        let mut group: Vec<&Core> = cores.iter().filter(|c| c.llc == llc).collect();
        group.sort_by_key(|c| c.core);
        let Some(walker) = group.pop().cloned() else {
            return Quiet::Nothing;
        };
        let main = if cores.len() >= 6 {
            match group.pop() {
                Some(c) => Some(c.clone()),
                None => return Quiet::Nothing,
            }
        } else {
            None
        };
        let kept =
            |c: &Core| c.core == walker.core || main.as_ref().is_some_and(|m| m.core == c.core);
        let rest: Vec<u32> = cores
            .iter()
            .filter(|c| !kept(c))
            .flat_map(|c| c.ids.iter().copied())
            .collect();
        if rest.is_empty() {
            return Quiet::Nothing;
        }
        Quiet::Cores { walker, main, rest }
    }
}

#[cfg(not(windows))]
mod host {
    use std::sync::OnceLock;

    pub fn few_cpus() -> bool {
        static FEW: OnceLock<bool> = OnceLock::new();
        *FEW.get_or_init(|| online().is_some_and(|n| n < 16))
    }

    /// The CPUs online, whatever this process may use of them.
    fn online() -> Option<i64> {
        // SAFETY: a plain query.
        let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        #[allow(
            clippy::useless_conversion,
            reason = "a c_long, 32 bits on some targets"
        )]
        (n > 0).then(|| i64::from(n))
    }

    pub fn fast_cores() -> usize {
        #[cfg(target_vendor = "apple")]
        {
            let (mut n, mut len) = (0i32, size_of::<i32>());
            // SAFETY: an integer of our own and its size.
            let rc = unsafe {
                libc::sysctlbyname(
                    c"hw.perflevel0.physicalcpu".as_ptr(),
                    (&raw mut n).cast(),
                    &raw mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            // An Intel Mac has one level and no such name.
            if rc == 0 {
                return usize::try_from(n).unwrap_or(0);
            }
        }
        // A phone's cores are of two or three kinds, and few of them fast.
        if cfg!(target_os = "android") {
            return 0;
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        if cfg!(target_arch = "x86_64") {
            threads / 2
        } else {
            threads
        }
    }

    pub const fn short_spins() -> bool {
        false
    }

    pub const fn spin_count(legacy: u32, _ns: u32) -> u32 {
        legacy
    }
}

#[cfg(windows)]
mod host {
    use std::fmt::Write;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Performance::{
        QueryPerformanceCounter, QueryPerformanceFrequency,
    };
    use windows_sys::Win32::System::SystemInformation::{
        CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetProcessAffinityMask, SetProcessDefaultCpuSets,
        SetThreadPriority, SetThreadSelectedCpuSets, THREAD_PRIORITY_ABOVE_NORMAL,
    };

    use super::plan::{self, CpuSet, Quiet, Topology, Waits};

    fn topology() -> &'static Topology {
        static T: OnceLock<Topology> = OnceLock::new();
        T.get_or_init(read)
    }

    fn read() -> Topology {
        let (mut mine, mut all) = (0usize, 0usize);
        // SAFETY: out-parameters of our own; the pseudo handle needs no close.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &raw mut mine, &raw mut all) } == 0
        {
            (mine, all) = (0, 0);
        }
        let sets = cpu_sets(mine);
        Topology {
            threads: if sets.is_empty() {
                mine.count_ones() as usize
            } else {
                sets.len()
            },
            sets,
            user_mask: mine != 0 && all != 0 && mine != all,
        }
    }

    /// Every CPU set within the affinity `mask`; none when Windows does not say.
    fn cpu_sets(mask: usize) -> Vec<CpuSet> {
        const ONE: usize = size_of::<SYSTEM_CPU_SET_INFORMATION>();
        let mut len = 0u32;
        // SAFETY: a size query.
        unsafe {
            GetSystemCpuSetInformation(
                std::ptr::null_mut(),
                0,
                &raw mut len,
                GetCurrentProcess(),
                0,
            );
        }
        if len == 0 || len > 1 << 20 {
            return Vec::new();
        }
        // u64s, for the entries' alignment.
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: a buffer of `len` bytes.
        let ok = unsafe {
            GetSystemCpuSetInformation(
                buf.as_mut_ptr().cast(),
                len,
                &raw mut len,
                GetCurrentProcess(),
                0,
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        let (mut out, mut off) = (Vec::new(), 0);
        while off + ONE <= len as usize {
            // SAFETY: a whole entry within the buffer; entries are 8-byte aligned in it.
            let e = unsafe {
                buf.as_ptr()
                    .byte_add(off)
                    .cast::<SYSTEM_CPU_SET_INFORMATION>()
                    .read_unaligned()
            };
            if (e.Size as usize) < ONE {
                break;
            }
            off += e.Size as usize;
            if e.Type != CpuSetInformation {
                continue;
            }
            // SAFETY: the member that this type of entry holds.
            let c = unsafe { e.Anonymous.CpuSet };
            let bit = u32::from(c.LogicalProcessorIndex);
            if c.Group == 0 && mask != 0 && mask.checked_shr(bit).is_some_and(|m| m & 1 == 0) {
                continue;
            }
            out.push(CpuSet {
                id: c.Id,
                core: c.CoreIndex,
                llc: c.LastLevelCacheIndex,
                class: c.EfficiencyClass,
            });
        }
        out
    }

    fn waits() -> Waits {
        static W: OnceLock<Waits> = OnceLock::new();
        *W.get_or_init(|| plan::waits(std::env::var("APH_CPU_WAITS").ok().as_deref(), topology()))
    }

    pub fn few_cpus() -> bool {
        waits().sleep
    }

    pub fn fast_cores() -> usize {
        let t = topology();
        if t.sets.is_empty() {
            t.threads / 2
        } else {
            t.fast_cores()
        }
    }

    pub fn short_spins() -> bool {
        waits().short_spins
    }

    /// This CPU's pause, in ns: the fastest of a few timings, since a preempted one reads slow.
    fn pause_ns() -> f64 {
        static NS: AtomicU64 = AtomicU64::new(0);
        let known = f64::from_bits(NS.load(Ordering::Relaxed));
        if known > 0.0 {
            return known;
        }
        let (mut hz, mut a, mut b) = (0, 0, 0);
        // SAFETY: out-parameters of our own.
        unsafe { QueryPerformanceFrequency(&raw mut hz) };
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            // SAFETY: as above.
            unsafe { QueryPerformanceCounter(&raw mut a) };
            for _ in 0..2000 {
                std::hint::spin_loop();
            }
            // SAFETY: as above.
            unsafe { QueryPerformanceCounter(&raw mut b) };
            #[allow(clippy::cast_precision_loss, reason = "a short interval")]
            let ns = (b - a) as f64 * 1e9 / hz as f64 / 2000.0;
            if ns > 0.0 {
                best = best.min(ns);
            }
        }
        let ns = if best.is_finite() { best } else { 11.9 };
        NS.store(ns.to_bits(), Ordering::Relaxed);
        ns
    }

    pub fn spin_count(legacy: u32, ns: u32) -> u32 {
        static TIMED: OnceLock<bool> = OnceLock::new();
        let timed = cfg!(target_arch = "x86_64")
            && *TIMED
                .get_or_init(|| !std::env::var("APH_SPIN_TIMED").is_ok_and(|v| v.starts_with('0')));
        if !timed || ns == 0 || legacy == 0 {
            return legacy;
        }
        plan::spin_count(legacy, ns, pause_ns())
    }

    fn count(ids: &[u32]) -> u32 {
        u32::try_from(ids.len()).unwrap_or(0)
    }

    /// Keeps every thread without a choice of its own on `ids`.
    fn set_process(ids: &[u32]) -> bool {
        // SAFETY: `ids` lives through the call.
        unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), ids.as_ptr(), count(ids)) != 0 }
    }

    /// Keeps the calling thread on `ids`.
    fn set_thread(ids: &[u32]) -> bool {
        // SAFETY: as `set_process`.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), ids.as_ptr(), count(ids)) != 0 }
    }

    fn last_error() -> u32 {
        // SAFETY: a plain query.
        unsafe { GetLastError() }
    }

    fn setting(name: &str) -> Option<u8> {
        std::env::var(name).ok()?.bytes().next()
    }

    static QUIET: OnceLock<Quiet> = OnceLock::new();

    fn place_quiet(t: &Topology, fast_only: bool, said: &mut String) {
        let setting = setting("APH_QUIET_CORES");
        if setting == Some(b'0') {
            said.push_str("; quiet cores off (APH_QUIET_CORES=0)");
            return;
        }
        let plan = plan::quiet(t, fast_only, setting == Some(b'1'));
        match &plan {
            Quiet::Nothing => return,
            Quiet::RaiseWalker { cores } => {
                let _ = write!(
                    said,
                    "; walker raised a priority step ({cores} cores, no SMT)"
                );
            }
            Quiet::Cores { walker, main, rest } => {
                if !set_process(rest) {
                    let _ = write!(said, "; quiet cores not set (error {})", last_error());
                    return;
                }
                // This thread becomes the game's main thread.
                if let Some(main) = main {
                    set_thread(&main.ids);
                    let _ = write!(
                        said,
                        "; quiet cores: walker core {}, main core {}",
                        walker.core, main.core
                    );
                } else {
                    set_thread(rest);
                    let _ = write!(said, "; quiet core: walker core {}", walker.core);
                }
            }
        }
        let _ = QUIET.set(plan);
    }

    /// Keeps the game on a hybrid CPU's fast cores; true when it does.
    fn place_fast(t: &Topology, allowed: bool, said: &mut String) -> bool {
        let setting = setting("APH_FAST_CORES");
        let cores = t.fast_cores();
        let by_windows = if !allowed {
            "shader prepare".to_owned()
        } else if setting == Some(b'0') {
            "APH_FAST_CORES=0".to_owned()
        } else if t.user_mask {
            "process affinity set by hand".to_owned()
        } else if cores < 6 && setting != Some(b'1') {
            format!("{cores} fast cores are too few to hold the game")
        } else {
            let ids: Vec<u32> = t.fast().map(|s| s.id).collect();
            if set_process(&ids) {
                // This thread was made before.
                set_thread(&ids);
                said.push_str("; game kept on the fast cores");
                return true;
            }
            let _ = write!(
                said,
                "; could not keep the game on the fast cores (error {})",
                last_error()
            );
            return false;
        };
        let _ = write!(said, "; threads placed by Windows ({by_windows})");
        false
    }

    pub fn setup(allow_placement: bool) {
        let (t, waits, pause) = (topology(), waits(), pause_ns());
        let hybrid = t.classes() > 1;
        let mut place = String::new();
        let on_fast = hybrid && place_fast(t, allow_placement, &mut place);
        // On a one-class CPU, or among the fast cores once the game is kept there.
        if allow_placement && (!hybrid || on_fast) {
            place_quiet(t, on_fast, &mut place);
        }
        let (caches, cores) = (t.caches(), t.cores());
        let details = if t.sets.is_empty() {
            format!("{} threads (no core details from Windows)", t.threads)
        } else {
            let groups = format!(
                "{caches} L3 cache group{}",
                if caches == 1 { "" } else { "s" }
            );
            if hybrid {
                let (fast, on_them) = (t.fast_cores(), t.fast().count());
                format!(
                    "{fast} fast cores ({on_them} threads) + {} efficiency cores ({} threads), {groups}",
                    cores - fast,
                    t.threads - on_them
                )
            } else {
                format!("{cores} cores ({} threads), {groups}", t.threads)
            }
        };
        let by_hand = if t.user_mask && !hybrid {
            "; process affinity set by hand"
        } else {
            ""
        };
        eprintln!(
            "[aph] CPU: {details}; waits: {}; pause {pause:.1} ns{by_hand}{place}",
            waits.why
        );
    }

    pub fn walker_started() {
        match QUIET.get() {
            Some(Quiet::Cores { walker, .. }) => {
                if !set_thread(&walker.ids) {
                    eprintln!(
                        "[aph] walker could not take its quiet core (error {})",
                        last_error()
                    );
                }
            }
            Some(Quiet::RaiseWalker { .. }) => {
                // SAFETY: a plain call on the calling thread.
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            }
            _ => {}
        }
    }
}

/// Whether waits step aside early (module docs).
#[must_use]
pub fn few_cpus() -> bool {
    host::few_cpus()
}

/// The physical cores this process may use, only the fast ones where they differ; 0 when it
/// can't be told which are fast.
#[must_use]
pub fn fast_cores() -> usize {
    host::fast_cores()
}

pub mod ffi {
    //! The names the C runtime, the engine and the game glue call.
    use std::ffi::c_int;

    /// `int aph_few_cpus(void)`: the sleeping style.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_few_cpus() -> c_int {
        c_int::from(super::few_cpus())
    }

    /// `int aph_short_spins(void)`: the SPU idle wait's short form (`spu::lost`), for a
    /// hybrid CPU or by setting; a small one-class CPU keeps the long one there.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_short_spins() -> c_int {
        c_int::from(super::host::short_spins())
    }

    /// `unsigned aph_spin_count(unsigned legacy, unsigned ns)`: a spin limit as a count of this
    /// CPU's pauses. A pause lasts far longer on recent Intel cores than on the CPU the counts
    /// were tuned on, so a limit is its time there. `APH_SPIN_TIMED=0` restores the counts.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_spin_count(legacy: u32, ns: u32) -> u32 {
        super::host::spin_count(legacy, ns)
    }

    /// `void aph_cpu_setup(int allow_placement)`: at start, before the game's threads: reads the
    /// CPU, places the threads (not while preparing shaders, which want every core) and logs it.
    #[cfg(windows)]
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_cpu_setup(allow_placement: c_int) {
        super::host::setup(allow_placement != 0);
    }

    /// `void aph_cpu_role(int role)`: from a thread with a role; 0 is the FIFO walker.
    #[cfg(windows)]
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_cpu_role(role: c_int) {
        if role == 0 {
            super::host::walker_started();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::plan::{CpuSet, Quiet, Topology, quiet, spin_count, waits};

    /// `cores` cores of `smt` threads each in L3 groups of `per_llc`, then `small` one-thread
    /// efficiency cores.
    fn cpu(cores: u8, smt: u8, per_llc: u8, small: u8) -> Topology {
        let class = u8::from(small > 0);
        let mut sets = Vec::new();
        for core in 0..cores {
            for _ in 0..smt {
                let id = 256 + u32::try_from(sets.len()).unwrap();
                sets.push(CpuSet {
                    id,
                    core: core * smt,
                    llc: core / per_llc,
                    class,
                });
            }
        }
        for core in 0..small {
            let id = 256 + u32::try_from(sets.len()).unwrap();
            sets.push(CpuSet {
                id,
                core: cores * smt + core,
                llc: 0,
                class: 0,
            });
        }
        Topology {
            threads: sets.len(),
            sets,
            user_mask: false,
        }
    }

    #[test]
    fn small_and_hybrid_cpus_sleep_and_the_setting_wins() {
        let (six, sixteen, hybrid) = (cpu(6, 2, 6, 0), cpu(8, 2, 8, 0), cpu(8, 2, 8, 16));
        assert_eq!(
            (hybrid.classes(), hybrid.cores(), hybrid.fast_cores()),
            (2, 24, 8)
        );
        assert_eq!((hybrid.fast().count(), hybrid.caches()), (16, 1));
        assert_eq!(cpu(8, 2, 4, 0).caches(), 2);
        let w = |s, t| {
            let w = waits(s, t);
            (w.sleep, w.short_spins)
        };
        assert_eq!(w(None, &six), (true, false));
        assert_eq!(w(None, &sixteen), (false, false));
        assert_eq!(w(None, &hybrid), (true, true));
        assert_eq!(w(Some("spin"), &hybrid), (false, false));
        assert_eq!(w(Some("sleep"), &sixteen), (true, true));
        assert_eq!(w(Some("other"), &sixteen), (false, false));
        assert_eq!(w(None, &Topology::default()), (false, false), "unknown");
    }

    #[test]
    fn spin_limits_are_times_within_bounds() {
        assert_eq!(spin_count(4096, 49_000, 11.9), 4118);
        assert_eq!(spin_count(4096, 49_000, 40.0), 1225);
        assert_eq!(spin_count(4096, 49_000, 400.0), 512, "an eighth at least");
        assert_eq!(spin_count(4096, 49_000, 1.0), 8192, "twice at most");
        assert_eq!(spin_count(16, 1, 50.0), 8);
    }

    #[test]
    fn the_walker_and_main_thread_get_the_last_cores_of_the_biggest_cache_group() {
        // 8 cores in L3 groups of 6 and 2.
        let t = cpu(8, 2, 6, 0);
        let Quiet::Cores { walker, main, rest } = quiet(&t, false, false) else {
            panic!("no quiet cores");
        };
        assert_eq!((walker.core, main.unwrap().core), (10, 8));
        assert_eq!(walker.ids, [266, 267]);
        assert_eq!(rest.len(), 12);
        assert!(!rest.contains(&264) && !rest.contains(&267));
    }

    #[test]
    fn who_gets_quiet_cores() {
        assert_eq!(
            quiet(&cpu(8, 1, 8, 0), false, false),
            Quiet::RaiseWalker { cores: 8 }
        );
        assert_eq!(quiet(&cpu(4, 2, 4, 0), false, false), Quiet::Nothing);
        let Quiet::Cores { main, rest, .. } = quiet(&cpu(4, 2, 4, 0), false, true) else {
            panic!("forced on 4 cores");
        };
        assert_eq!((main, rest.len()), (None, 6));
        let mut by_hand = cpu(8, 2, 8, 0);
        by_hand.user_mask = true;
        assert_eq!(quiet(&by_hand, false, false), Quiet::Nothing);
        assert_ne!(quiet(&by_hand, false, true), Quiet::Nothing);
        // Among the fast cores only.
        let Quiet::Cores { walker, rest, .. } = quiet(&cpu(8, 2, 8, 16), true, false) else {
            panic!("hybrid");
        };
        assert_eq!((walker.core, rest.len()), (14, 12));
    }
}
