use super::state::{Clamp, Shape};
use super::*;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

const TRIANGLES: usize = 3;
const VS: &CStr = c"vs";
const PS: &CStr = c"ps";

/// What the fake driver was asked for.
#[derive(Default)]
struct Seen {
    /// Programs translated before.
    known: Vec<CString>,
    /// Programs glslang refuses.
    refused: Vec<CString>,
    ahead: Option<Ahead>,
    /// Pipelines fail.
    broken: bool,
    /// The main cache lacks everything.
    cold: bool,
    next: u64,
    translated: Vec<(CString, Stage)>,
    built: Vec<(Variant, [u64; 2], Cache)>,
    shaders: Vec<u64>,
    pipelines: Vec<u64>,
    retired: Vec<u64>,
    listed: usize,
}

/// Its threads wait for `gate`.
#[derive(Default)]
struct Fake {
    seen: Mutex<Seen>,
    gate: Mutex<()>,
}

impl Fake {
    fn seen(&self) -> MutexGuard<'_, Seen> {
        self.seen.lock().unwrap()
    }

    fn pass_gate(&self) {
        if std::thread::current()
            .name()
            .is_some_and(|n| n.starts_with("pipeline build"))
        {
            drop(self.gate.lock());
        }
    }
}

impl Maker for Fake {
    fn is_cached(&self, hlsl: &CStr, _: Stage, _: &mut [u32]) -> bool {
        self.seen().known.iter().any(|k| **k == *hlsl)
    }

    fn shader(&self, hlsl: &CStr, stage: Stage, _: &mut [u32]) -> Result<(u64, Id), String> {
        self.pass_gate();
        let mut s = self.seen();
        if s.refused.iter().any(|k| **k == *hlsl) {
            return Err("no".to_owned());
        }
        s.translated.push((hlsl.to_owned(), stage));
        s.next += 1;
        let module = s.next;
        s.shaders.push(module);
        Ok((module, Id::new(module * 100, 5)))
    }

    fn pipeline(&self, v: &Variant, modules: [u64; 2], cache: Cache) -> Result<u64, vk::Result> {
        self.pass_gate();
        let mut s = self.seen();
        assert!(
            modules.iter().all(|m| s.shaders.contains(m)),
            "modules live"
        );
        if cache == Cache::MainAlone && s.cold {
            return Err(vk::Result::PIPELINE_COMPILE_REQUIRED);
        }
        s.built.push((*v, modules, cache));
        if s.broken {
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        s.next += 1;
        let pipeline = s.next;
        s.pipelines.push(pipeline);
        Ok(pipeline)
    }

    fn ahead(&self, _: &Variant) -> Ahead {
        self.seen().ahead.unwrap_or(Ahead::None)
    }

    fn made(&self, _: &Variant, _: bool) {
        self.seen().listed += 1;
    }

    fn destroy_shader(&self, module: u64) {
        let mut s = self.seen();
        let at = s.shaders.iter().position(|&m| m == module).expect("once");
        s.shaders.remove(at);
    }

    fn destroy_pipeline(&self, pipeline: u64) {
        let mut s = self.seen();
        let at = s
            .pipelines
            .iter()
            .position(|&p| p == pipeline)
            .expect("once");
        s.pipelines.remove(at);
    }

    fn retire(&self, pipeline: u64) {
        self.seen().retired.push(pipeline);
        self.destroy_pipeline(pipeline);
    }

    fn frame(&self, more: bool) -> bool {
        more
    }
}

fn programs(mode: Mode) -> (Arc<Fake>, Programs) {
    let fake = Arc::new(Fake::default());
    let settings = Settings {
        mode,
        all: true,
        asks_cache: false,
        clamp: Clamp::Asked,
        special: true,
        tell_slow: false,
    };
    let builders = builders::Settings {
        threads: if mode == Mode::Here { 0 } else { 1 },
        delay: Duration::ZERO,
    };
    let builders = Builders::new(builders, Arc::default());
    let maker: Arc<dyn Maker> = Arc::<Fake>::clone(&fake);
    let p = Programs::new(maker, settings, builders, Hold::new(30));
    (fake, p)
}

fn solid() -> RenderState {
    RenderState {
        depth_test: 1,
        depth_write: 1,
        depth_func: 0x0201,
        color_mask: 0x0101_0101,
        ..RenderState::default()
    }
}

fn shape() -> Shape {
    Shape {
        state: solid(),
        slots: 3,
        stride: 48,
        targets: 1,
        floats: false,
    }
}

fn ask<'a>(vertex: &'a CStr, fragment: &'a CStr) -> Ask<'a> {
    Ask {
        vertex,
        fragment,
        shape: shape(),
        can: Can::default(),
    }
}

/// Until the builders have nothing left.
fn settle(p: &Programs) {
    for _ in 0..5000 {
        if !p.builders.load.is_active() {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("the builders never finished");
}

fn closed(fake: &Fake, p: Programs) {
    p.close();
    let s = fake.seen();
    assert!(s.shaders.is_empty(), "shaders left: {:?}", s.shaders);
    assert!(s.pipelines.is_empty(), "pipelines left: {:?}", s.pipelines);
}

#[test]
fn a_draw_is_left_out_until_its_pipeline_is_there() {
    let (fake, mut p) = programs(Mode::Skip);
    let gate = fake.gate.lock().unwrap();
    let h = p.create(&ask(VS, PS));
    assert_eq!(h, 1);
    let program = Arc::clone(p.program(h).unwrap());
    assert_eq!(p.pipeline(h, TRIANGLES, false), NONE); // translating
    assert_eq!(p.pipeline(h, TRIANGLES, false), NONE);
    assert_eq!(p.hold.skipped(), 2);
    assert_eq!(program.fragment.load(Relaxed), 0);
    drop(gate);
    settle(&p);

    assert_eq!(p.pipeline(h, TRIANGLES, false), NONE); // building
    assert_eq!(program.fragment.load(Relaxed), 200);
    settle(&p);
    let Step::Done(made) = p.pipeline(h, TRIANGLES, false) else {
        panic!("waits");
    };
    assert_ne!(made, 0);
    assert_eq!(program.pipelines[TRIANGLES].load(Relaxed), made);
    assert_eq!(p.pipeline(h, TRIANGLES, false), Step::Done(made));
    assert_eq!(p.hold.skipped(), 3);
    {
        let s = fake.seen();
        assert_eq!((s.built.len(), s.listed), (1, 1));
        assert_eq!(s.built[0].2, Cache::Worker(0));
    }
    let spent = p.spent();
    assert_eq!((spent.translated, spent.built), (0, 0));
    assert_eq!((spent.translated_behind, spent.built_behind), (1, 1));
    closed(&fake, p);
    assert_eq!(fake.seen().retired, [made]);
}

#[test]
fn programs_translated_before_are_ready_at_once() {
    let (fake, mut p) = programs(Mode::Skip);
    fake.seen().known = vec![VS.to_owned(), PS.to_owned()];
    let h = p.create(&ask(VS, PS));
    assert!(matches!(p.entry(h).unwrap().code, Code::Made(_)));
    assert_eq!(p.program(h).unwrap().vertex.load(Relaxed), 100);
    closed(&fake, p);
}

#[test]
fn a_draw_that_waits_is_never_left_out() {
    let (fake, mut p) = programs(Mode::Wait);
    let h = p.create(&ask(VS, PS)); // translated here
    p.settings.asks_cache = true;
    fake.seen().cold = true;
    let gate = fake.gate.lock().unwrap();
    assert_eq!(p.pipeline(h, TRIANGLES, false), Step::Wait);
    assert_eq!(p.pipeline(h, TRIANGLES, false), Step::Wait);
    drop(gate);
    settle(&p);
    assert!(matches!(p.pipeline(h, TRIANGLES, false), Step::Done(1..)));
    assert_eq!(p.hold.skipped(), 0);
    closed(&fake, p);
}

#[test]
fn a_cached_pipeline_is_made_at_once_when_the_cache_is_asked() {
    let (fake, mut p) = programs(Mode::Wait);
    p.settings.asks_cache = true;
    let h = p.create(&ask(VS, PS));
    assert!(matches!(p.pipeline(h, TRIANGLES, false), Step::Done(1..)));
    assert_eq!(fake.seen().built[0].2, Cache::MainAlone);
    closed(&fake, p);
}

#[test]
fn without_builders_everything_is_made_here() {
    let (fake, mut p) = programs(Mode::Here);
    let h = p.create(&ask(VS, PS));
    assert!(matches!(p.pipeline(h, TRIANGLES, false), Step::Done(1..)));
    assert_eq!(fake.seen().built[0].2, Cache::Main);
    let spent = p.spent();
    assert_eq!((spent.translated, spent.built), (2, 1));
    assert_eq!(p.spent().built, 0);
    closed(&fake, p);
}

#[test]
fn a_pair_can_go_while_a_thread_works_on_it() {
    let (fake, mut p) = programs(Mode::Skip);
    let gate = fake.gate.lock().unwrap();
    let translating = p.create(&ask(VS, PS));
    fake.seen().known = vec![VS.to_owned(), PS.to_owned()];
    let building = p.create(&ask(VS, PS));
    assert_eq!(p.pipeline(building, TRIANGLES, false), NONE);
    p.release(translating);
    p.release(building);
    assert!(p.program(building).is_none());
    drop(gate);
    settle(&p);
    assert_eq!(p.create(&ask(VS, PS)), building, "handles are used again");
    closed(&fake, p);
    assert!(fake.seen().retired.is_empty());
}

#[test]
fn a_program_that_cannot_be_translated_holds_no_frame() {
    let (fake, mut p) = programs(Mode::Skip);
    fake.seen().refused = vec![PS.to_owned()];
    let h = p.create(&ask(VS, PS));
    settle(&p);
    assert_eq!(p.pipeline(h, TRIANGLES, false), NONE);
    assert_eq!(p.hold.skipped(), 0);
    closed(&fake, p);

    let (fake, mut p) = programs(Mode::Here);
    fake.seen().refused = vec![PS.to_owned()];
    assert_eq!(p.create(&ask(VS, PS)), 0);
    closed(&fake, p);
}

#[test]
fn a_pipeline_the_driver_refuses_is_tried_a_few_times() {
    let (fake, mut p) = programs(Mode::Here);
    fake.seen().broken = true;
    let h = p.create(&ask(VS, PS));
    for _ in 0..10 {
        assert_eq!(p.pipeline(h, TRIANGLES, false), NONE);
    }
    assert_eq!(fake.seen().built.len(), usize::from(TRIES));
    closed(&fake, p);
}

#[test]
fn one_built_ahead_is_taken() {
    let (fake, mut p) = programs(Mode::Skip);
    fake.seen().known = vec![VS.to_owned(), PS.to_owned()];
    let h = p.create(&ask(VS, PS));
    fake.seen().ahead = Some(Ahead::Building);
    assert_eq!(p.pipeline(h, TRIANGLES, false), NONE);
    assert_eq!(p.hold.skipped(), 1);
    for (topology, listed) in [(TRIANGLES, true), (4, false)] {
        fake.seen().pipelines.push(77);
        fake.seen().ahead = Some(Ahead::Ready {
            pipeline: 77,
            listed,
        });
        assert_eq!(p.pipeline(h, topology, false), Step::Done(77));
    }
    assert_eq!(fake.seen().listed, 1);
    assert!(fake.seen().built.is_empty());
    closed(&fake, p);
}

#[test]
fn a_pair_that_files_rays_gets_its_request_pass() {
    let (fake, mut p) = programs(Mode::Here);
    let mut a = ask(VS, c"ph_rt_req");
    a.can.trace = true;
    let h = p.create(&a);
    let program = Arc::clone(p.program(h).unwrap());
    assert_eq!(
        (program.traces, program.captures, program.exchanges),
        (1, 0, 0)
    );
    let request = program.request.load(Relaxed);
    let quiet = Arc::clone(p.program(request).unwrap());
    assert_eq!((quiet.state.color_mask, quiet.state.depth_write), (0, 0));
    assert_eq!(quiet.state.depth_test, 1);
    assert_eq!(program.plain.load(Relaxed), 0);
    p.release(h);
    assert!(p.program(request).is_none(), "released with it");
    closed(&fake, p);
}

const MODES: &str = "float4 rsx_texmode(float4 c, uint u) {\n    float4 tp = fp_texp[u];\n    \
                     if (tp.z == 0.0 && tp.w == 0.0) return c;\n    return c;\n}\n\
                     float4 main(PSInput input) : SV_TARGET {\n    \
                     return rsx_texmode(rsx_tex[2].Sample(rsx_samp[2], input.tc0.xy), 2u);\n}\n";

#[test]
fn a_draws_texture_modes_get_a_specialisation() {
    let (fake, mut p) = programs(Mode::Skip);
    let ps = CString::new(MODES).unwrap();
    fake.seen().known = vec![VS.to_owned(), ps.clone()];
    let h = p.create(&ask(VS, &ps));
    assert_eq!(p.program(h).unwrap().units, 1 << 2);
    let modes = [0.0; 64];
    let mut other = modes;
    other[2 * 4 + 3] = 2.0; // no class
    assert_eq!(p.special(h, TRIANGLES, &other, 0), None);
    assert_eq!(p.spent.special, 0);

    assert_eq!(p.special(h, TRIANGLES, &modes, 0), None); // translating
    settle(&p);
    assert_eq!(p.special(h, TRIANGLES, &modes, 0), None); // building
    settle(&p);
    let (pipeline, name) = p.special(h, TRIANGLES, &modes, 0).unwrap();
    assert_ne!(pipeline, 0);
    assert_eq!(p.hold.skipped(), 0, "the draw had another");
    assert_eq!(p.spent.special, 1);
    {
        let s = fake.seen();
        assert_eq!(s.translated.len(), 3, "it shares the vertex program");
        let (_, modules, _) = &s.built[0];
        assert_eq!(*modules, [1, 3]);
        assert_eq!(name, 300);
    }
    p.release(h);
    assert_eq!(p.spent.special, 0);
    assert!(p.pairs.iter().all(Option::is_none));
    closed(&fake, p);
}

#[test]
fn a_pair_keeps_a_few_specialisations() {
    let (fake, mut p) = programs(Mode::Here);
    let ps = CString::new(MODES).unwrap();
    let h = p.create(&ask(VS, &ps));
    let special = |p: &mut Programs, mask: u8| {
        let mut modes = [0.0; 64];
        modes[2 * 4 + 2] = f32::from(mask);
        p.special(h, TRIANGLES, &modes, 0)
    };
    let made: Vec<_> = (0..SPECIAL as u8)
        .map(|m| special(&mut p, m).unwrap())
        .collect();
    assert_eq!(special(&mut p, 9), None);
    assert_eq!(special(&mut p, 1), Some(made[1]));
    assert!(p.entry(h).unwrap().source.is_none());
    closed(&fake, p);
}

#[test]
fn held_frames_make_draws_wait_in_the_end() {
    let mut hold = Hold::new(2);
    assert!(!hold.present(false, false)); // complete
    hold.skip();
    assert!(hold.present(false, false));
    assert!(!hold.waits());
    hold.skip();
    assert!(hold.present(false, false));
    assert!(hold.waits());
    assert!(!hold.present(false, false));
    assert!(!hold.waits());
}

#[test]
fn state_becomes_vulkans() {
    let ids = [Id::new(1, 5), Id::new(2, 5)];
    let of = |state: RenderState, clamp| {
        let v = Shape { state, ..shape() }.variant(ids, TRIANGLES, clamp);
        assert!(v.is_valid(true));
        v
    };
    let v = of(solid(), Clamp::Asked);
    assert_eq!((v.topology, v.slots, v.stride, v.targets), (3, 3, 48, 1));
    assert_eq!((v.cull, v.front_face), (0, 1));
    assert_eq!((v.depth_test, v.depth_write, v.depth_compare), (1, 1, 1));
    assert_eq!(v.write_mask, 0xF);

    let v = of(
        RenderState {
            depth_test: 0,
            depth_clamp: 1,
            cull_enable: 1,
            cull_face: 0x0405,
            front_face: 0x0901,
            color_mask: 0x0001_0000,
            blend_enable: 1,
            sf_rgb: 0x0302,
            df_rgb: 0x8003,
            eq_rgb: 0x800B,
            sf_a: 1,
            df_a: 0,
            eq_a: 0x8006,
            ..solid()
        },
        Clamp::Asked,
    );
    assert_eq!((v.cull, v.front_face), (2, 0));
    assert_eq!(
        (v.depth_write, v.depth_clamp),
        (0, 1),
        "no write without the test"
    );
    assert_eq!(v.write_mask, 1, "red");
    assert_eq!(v.blend_factors, [6, 12, 2, 1, 0, 0]);
    assert_eq!(of(solid(), Clamp::Always).depth_clamp, 1);
    let clamped = RenderState {
        depth_clamp: 1,
        ..solid()
    };
    assert_eq!(of(clamped, Clamp::Never).depth_clamp, 0);
}

#[test]
fn each_stencil_face_has_its_own_state() {
    let one = RenderState {
        stencil_enable: 1,
        s_func: 0x0202,
        s_func_mask: 0x1FF,
        s_write_mask: 0x0F,
        s_fail: 0,
        s_zfail: 0x8507,
        s_zpass: 0x1E01,
        bs_func: 0x0207,
        bs_fail: 0x1E00,
        bs_zfail: 0x150A,
        bs_zpass: 0x8508,
        ..solid()
    };
    let faces = |state| {
        let ids = [Id::new(1, 5), Id::new(2, 5)];
        Shape { state, ..shape() }
            .variant(ids, 0, Clamp::Never)
            .stencil
    };
    let front = [1, 2, 6, 2, 0xFF, 0x0F];
    assert_eq!(faces(one), [front, front]);
    let two = RenderState {
        stencil_two_sided: 1,
        ..one
    };
    assert_eq!(faces(two), [front, [0, 7, 5, 7, 0xFF, 0x0F]]);
}

#[test]
fn only_some_factors_need_the_blend_constant() {
    let blend = |on, factor| RenderState {
        blend_enable: on,
        df_a: factor,
        ..solid()
    };
    assert!(state::blends_with_constant(&blend(1, 0x8003)));
    assert!(!state::blends_with_constant(&blend(0, 0x8003)));
    assert!(!state::blends_with_constant(&blend(1, 0x0303)));
}
