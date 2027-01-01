//! The image a finished frame is composed in, and what ends a frame: the surface the game shows goes into that
//! image, the touch controls over it, and the screen shows it. Used by the thread that draws and presents.

use super::copies::{Rect, blit};
use super::objects::{Axes, Kind};
use super::open::{First, here, settle};
use super::samplers::Quality;
use super::state::Table;
use super::targets::COLOUR;
use super::{Engine, batches, rays, table};
use crate::host_options::MOST_SCALE;
use crate::rsx::draw::engine::scale::{
    PICTURE, SHOWN, g_rsx_res_scale, g_rsx_res_scale_x, g_rsx_res_scale_y,
};
use crate::rsx::ffi::rsx_gpu_time_frame;
use crate::rsx::outside;
use crate::rsx::reshape::{self, Tick, scaled};
use crate::rsx::vulkan::memory::{Desc, Image, memory};
use crate::rsx::vulkan::present::Shown;
use crate::rsx::vulkan::{geometry, gpu, layout, overlay, pipelines, programs, screen};
use crate::{clock, env, host_ui, rsx::present as views};
use ash::vk::{self, ImageAspectFlags as Aspects};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// How large things are drawn.
///
/// Every colour and depth target, and the copies made of them to sample, is larger than the guest asked for, and
/// viewports, scissors, blits and copies into them follow; the guest sees its own sizes everywhere. Textures read
/// with normalised coordinates need nothing, and guest shaders have WPOS divided back.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sizes {
    /// The size the game renders for.
    guest: [u32; 2],
    /// The display image's.
    pub size: [u32; 2],
    /// Pixels to a guest pixel, `APH_RES_SCALE`: 2 draws A Crack in Time's 960x704 at 1920x1408, and 0.5 to 0.75
    /// is for weak GPUs. Shadow maps go by it.
    pub scale: f32,
    /// The same each way for the rest. A game drawing a wider (or taller) view than its frame for the aspect
    /// setting gets targets that much wider (or taller), so that the picture isn't stretched out of the 16:9
    /// frame's pixels.
    axes: [f32; 2],
    /// Times those for what has the picture's own size, `APH_OUT_SCALE` over `scale`: the scene's last pass and the
    /// HUD over it. 1 or more.
    shown: f32,
}

impl Sizes {
    fn new(guest: [u32; 2], scale: f32, axes: [f32; 2], shown: f32) -> Self {
        let mut s = Self {
            guest,
            size: [0; 2],
            scale,
            axes,
            shown,
        };
        let by = s.of_targets().shown;
        s.size = [0, 1].map(|i| scaled(guest[i], by[i]));
        s
    }

    /// These where the display image has to stay within `room`, and the scale within `most`: smaller for both when
    /// they don't fit.
    fn within(self, room: [u32; 2], most: f32) -> Self {
        let whole = self.scale * self.shown;
        let shape = self.axes.map(|a| a / self.scale);
        let fits = |i: usize| room[i] as f32 / (self.guest[i] as f32 * shape[i]);
        let total = whole.min(most).min(fits(0)).min(fits(1));
        if total >= whole {
            return self;
        }
        let scale = self.scale.min(total);
        Self::new(self.guest, scale, shape.map(|k| k * scale), total / scale)
    }

    fn of_targets(&self) -> Axes {
        Axes {
            scene: self.axes,
            shown: self.axes.map(|a| a * self.shown),
            picture: self.guest,
        }
    }

    /// The memory budgets count our bytes, not the guest's.
    fn publish(&self) {
        let [x, y] = self.axes;
        for (at, v) in [
            (&g_rsx_res_scale, self.scale),
            (&g_rsx_res_scale_x, x),
            (&g_rsx_res_scale_y, y),
        ] {
            at.store(v.to_bits(), Relaxed);
        }
        SHOWN.store(self.shown.to_bits(), Relaxed);
        for (at, v) in PICTURE.iter().zip(self.guest) {
            at.store(v, Relaxed);
        }
    }
}

/// `APH_RES_SCALE`'s value.
fn wanted_scale(text: Option<&str>) -> f32 {
    let v = text.and_then(|t| t.trim().parse::<f32>().ok());
    v.filter(|v| *v >= 0.25).map_or(1.0, |v| v.min(MOST_SCALE))
}

/// `APH_OUT_SCALE`'s value over the scene's `scale`: the picture is never less sharp than the scene.
fn wanted_shown(text: Option<&str>, scale: f32) -> f32 {
    text.map_or(1.0, |t| (wanted_scale(Some(t)) / scale).max(1.0))
}

/// How much wider and taller than the guest's frame a game that widens its view for the aspect setting wants its
/// targets in a window of `window` pixels, 0 for none. `APH_ASPECT_TARGETS=0` keeps the frame's shape, and
/// stretches the picture from it.
fn wanted_axes(guest: [u32; 2], window: [u32; 2]) -> [f32; 2] {
    if !super::is_on("APH_ASPECT_TARGETS") {
        return [1.0; 2];
    }
    let choice = host_ui::options().aspect.max(0) as usize;
    let (x, y) = views::target_axes(choice, window.into(), guest.into());
    [x as f32, y as f32]
}

#[derive(Default)]
struct Display {
    sizes: Sizes,
    image: Image,
    /// The made picture before it, as large ([`super::between`]), and whether it is this frame's.
    between: Image,
    made: bool,
    /// Of the texture options last taken.
    options: Option<u32>,
    /// The largest picture the device can draw to, 0 while it isn't known.
    room: [u32; 2],
}

static DISPLAY: LazyLock<Mutex<Display>> = LazyLock::new(Mutex::default);

/// Only the thread that presents takes it, for a moment at a time.
fn display() -> MutexGuard<'static, Display> {
    DISPLAY.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn sizes() -> Sizes {
    display().sizes
}

/// How many pixels of a target a guest pixel is.
pub fn axes() -> Axes {
    display().sizes.of_targets()
}

fn image(size: [u32; 2]) -> Option<Image> {
    Engine::image(&Desc::flat(FORMAT, size, COLOUR))
}

/// Makes the image opaque black: what is shown before the first frame.
///
/// # Safety
/// `cmd` is being recorded, outside a pass, and `image` live.
unsafe fn blacken(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image) {
    let black = vk::ClearColorValue {
        float32: [0.0, 0.0, 0.0, 1.0],
    };
    let all = vk::ImageSubresourceRange {
        aspect_mask: Aspects::COLOR,
        level_count: 1,
        layer_count: 1,
        ..Default::default()
    };
    // SAFETY: the caller's contract.
    unsafe {
        settle(device, cmd, image, Aspects::COLOR);
        device.cmd_clear_color_image(cmd, image, vk::ImageLayout::GENERAL, &black, &[all]);
    }
}

impl Engine {
    /// The surface becomes the frame: colour target `n`, scaled to the display image.
    fn compose(&mut self, n: u32) {
        let Some(from) = self.get(n, Kind::Colour) else {
            return;
        };
        self.objects.at_mut(n).unread = 0;
        let (to, size) = {
            let d = display();
            (d.image.image, d.sizes.size)
        };
        if to == vk::Image::null() {
            return;
        }
        let Some(now) = self.operation(First::Of(n), here()) else {
            return;
        };
        let filter = if from.size == size {
            vk::Filter::NEAREST
        } else {
            vk::Filter::LINEAR
        };
        let info = blit(Aspects::COLOR, Rect::whole(from.size), Rect::whole(size));
        // SAFETY: live images, in a batch outside a pass, and the rectangles are all of them.
        unsafe { self.blit_image(now.cmd, from.image.image, to, &info, filter) };
    }

    /// The scene's targets and the display image, `axes` as large as the guest's from now on. What was made from
    /// the old images goes; the frame drawn next fills the new ones, as every frame does.
    fn reshape(&mut self, axes: [f32; 2]) {
        let was = display().sizes;
        let to = Sizes::new(was.guest, was.scale, axes, was.shown);
        let Some([targets, mut failed]) = self.rescale(to.of_targets()) else {
            return;
        };
        to.publish();
        // The GPU has nothing left (`rescale`).
        if let Some(g) = &mut *gpu() {
            // SAFETY: the device is live and no longer uses the image.
            unsafe { g.overlay.forget(&g.device) };
        }
        let old = {
            let mut d = display();
            d.made = false;
            [std::mem::take(&mut d.image), std::mem::take(&mut d.between)]
        };
        if let Some(m) = memory() {
            for image in old {
                m.destroy_image(image);
            }
        }
        let made = image(to.size);
        {
            let mut d = display();
            (d.sizes, d.image) = (to, made.unwrap_or_default());
        }
        let now = made.and_then(|_| self.operation(First::All, here()));
        if let (Some(made), Some(now)) = (made, now) {
            // SAFETY: it was just made, and the batch is outside a pass.
            unsafe { blacken(&self.device, now.cmd, made.image) };
        } else {
            failed += 1;
        }
        let ([ox, oy], [x, y], [w, h]) = (was.axes, axes, to.size);
        let but = if failed > 0 {
            ", some images could not be made"
        } else {
            ""
        };
        eprintln!(
            "[RSX vulkan] aspect: targets x{ox:.3} x{oy:.3} -> x{x:.3} x{y:.3} ({targets} targets, display image \
             {w}x{h}){but}"
        );
    }
}

/// When the setting or the window's shape changes, the picture keeps its pixels in the old shape until the targets
/// follow: at a present, once the wanted shape has held for half a second, so that a window being dragged settles
/// first ([`reshape`]). Shadow maps keep their own scale.
fn follow(e: &mut Engine) {
    let s = display().sizes;
    let axes = match reshape::tick(views::widens()) {
        Tick::Skip => return,
        Tick::Look => wanted_axes(s.guest, screen::window_size()),
        Tick::Test(axes) => axes,
    };
    let to = Sizes::new(s.guest, s.scale, axes, s.shown);
    let room = display().room;
    if (0..2).any(|i| to.size[i] > room[i]) {
        // Too large for the GPU: the picture keeps its pixels in the old shape.
        return;
    }
    // By the scene's sizes: the picture's follow them.
    let size = [0, 1].map(|i| scaled(s.guest[i], s.axes[i]));
    if let Some(axes) = reshape::decide(axes, s.scale, s.guest.into(), size.into()) {
        e.reshape(axes);
    }
}

/// The player's texture options, which the settings menu changes live.
fn look(t: &mut Table) {
    let o = host_ui::options();
    let generation = Some(o.sampler_gen);
    if std::mem::replace(&mut display().options, generation) == generation {
        return;
    }
    let most = t.engine().with.anisotropy;
    let wants = o.aniso >= 2 && most >= 2.0;
    t.filtering(Quality {
        anisotropy: if wants { most.min(o.aniso as f32) } else { 0.0 },
        trilinear: o.trilinear != 0,
    });
}

/// The on-screen touch controls, over the frame just before it is shown. A button with a picture is the host UI's
/// when the last composed frame drew it; a frame dump reads the frame before that, so it keeps the shapes.
fn touch(t: &mut Table) {
    let Some(controls) = crate::touch::active() else {
        return;
    };
    let (sizes, view) = {
        let d = display();
        (d.sizes, d.image.view)
    };
    let f = overlay::Frame {
        size: sizes.size,
        window: screen::NOW.size(),
        guest: sizes.guest,
        aspect: host_ui::options().aspect,
        icons: screen::NOW.icons().into(),
    };
    if !gpu()
        .as_mut()
        .is_some_and(|g| g.overlay.build(&f, controls))
    {
        return;
    }
    let Some(now) = t.engine().operation(First::All, here()) else {
        return;
    };
    let drawn = gpu().as_mut().is_some_and(|g| {
        // SAFETY: the batch is outside a pass, and the image live and in the general layout.
        unsafe { g.overlay.draw(&g.device, now, view, sizes.size) }
    });
    if drawn {
        t.bound_elsewhere();
    }
}

/// Makes the picture between the last frame and this one, when it is wanted and can be shown.
fn make_between(e: &mut Engine, hold: bool) {
    display().made = false;
    if hold || !outside::makes_frames() || !(outside::shows_made() || screen::has_room()) {
        return;
    }
    #[cfg(target_os = "macos")]
    {
        let (whole, mut into, size) = {
            let d = display();
            (d.image, d.between, d.sizes.size)
        };
        if into.image == vk::Image::null() {
            let usage = COLOUR | vk::ImageUsageFlags::STORAGE;
            let Some(made) = Engine::image(&Desc::flat(FORMAT, size, usage)) else {
                return;
            };
            if let Some(now) = e.operation(First::All, here()) {
                // SAFETY: it was just made, and the batch is outside a pass.
                unsafe { blacken(&e.device, now.cmd, made.image) };
            }
            display().between = made;
            into = made;
        }
        let made = e.made_between(&whole, &into, size);
        display().made = made;
    }
    #[cfg(not(target_os = "macos"))]
    let _ = e;
}

/// There is a made picture to show before this frame.
pub fn has_made() -> bool {
    display().made
}

/// The guest shows colour target `surface`.
///
/// # Safety
/// As the table's entries.
pub unsafe fn present(surface: u32) {
    // SAFETY: the caller's contract; whatever is called between two of these, C and the screen, takes it for itself.
    let now = || unsafe { table::current().as_mut() };
    let Some(t) = now() else { return };
    let e = t.engine();
    e.frame_drawn();
    geometry::next_frame();
    let start = clock::us();
    if let Some(m) = memory() {
        m.frame(start, e.shadows);
    }
    rays::presented(e);
    let Some(t) = now() else { return };
    t.engine().compose(surface);

    let composed = clock::us();
    let saving = pipelines::ffi::is_saving();
    if t.engine().timed {
        rsx_gpu_time_frame();
        t.engine().trace.next_frame();
    }
    let ui = clock::us();
    host_ui::on_present();
    look(t);
    touch(t);
    let hold = programs::ffi::hold();
    make_between(t.engine(), hold);
    let ui = clock::us() - ui;
    screen::present(hold);
    let Some(t) = now() else { return };
    t.engine().highlights_shown();
    // After the frame went: nothing recorded refers to the old images.
    follow(t.engine());
    let shown = clock::us();
    programs::ffi::next_frame();
    let end = clock::us();
    if end - start >= 30_000 {
        say_slow([composed - start, ui, end - shown, end - start], saving);
    }
}

/// Where a present of 30 ms or more went (`RSX_HITCH`'s "present"), in microseconds.
fn say_slow([compose, ui, save, all]: [u64; 4], saving: bool) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let ms = |us: u64| us as f64 / 1000.0;
    let [acquire, submit, queue] = screen::spent();
    let saving = if saving {
        " -- pipeline-cache save was running"
    } else {
        ""
    };
    eprintln!(
        "[RSX vulkan] [present-slow] {:.1} ms: blit {:.1}, ui {:.1}, acquire {:.1}, compose+submit {:.1}, \
         queue-present {:.1}, cache save {:.1}{saving}",
        ms(all),
        ms(compose),
        ms(ui),
        ms(acquire),
        ms(submit),
        ms(queue),
        ms(save)
    );
}

/// Opens a batch outside a pass, after everything so far, for the screen: the frame. None when it can't. There may
/// be no engine any more: the last frame stays up for a moment at the end. `made`: the made picture before it instead.
pub fn shown(made: bool) -> Option<Shown> {
    // SAFETY: the screen shows it on the thread that draws, between two of the engine's calls.
    let highlights = if let Some(t) = unsafe { table::current().as_mut() } {
        t.engine().operation(First::All, here())?;
        t.bound_elsewhere();
        t.engine().fresh_highlights()
    } else {
        table::alone()?;
        vk::ImageView::null()
    };
    // Transparent black, for a frame without highlights.
    let nothing = layout::current()?.nothing.map;
    let d = display();
    Some(Shown::new(
        if made || (d.made && outside::shows_made()) {
            &d.between
        } else {
            &d.image
        },
        [highlights, nothing],
        d.sizes.size,
        d.sizes.guest,
    ))
}

/// Gives the open batch to the GPU: [`Engine::submit`], or without an engine the batch alone.
///
/// # Safety
/// As [`Engine::submit`]'s.
pub unsafe fn submit(wait: bool, after: vk::Semaphore, then: vk::Semaphore) -> bool {
    // SAFETY: as for `shown`, and the caller's contract.
    unsafe {
        match table::current().as_mut() {
            Some(t) => t.engine().submit(wait, after, then),
            None => batches::submit(wait, after, then),
        }
    }
}

/// The player's texture options, for an engine just opened.
///
/// # Safety
/// On the thread that draws, with nothing of the engine in use.
pub unsafe fn texture_options() {
    display().options = None;
    // SAFETY: the caller's contract.
    if let Some(t) = unsafe { table::current().as_mut() } {
        look(t);
    }
}

/// How large things are for a game that renders for `guest`, in a window of so many pixels, 0 for none. A later
/// change of the aspect setting or of the window reshapes them. Before the device.
pub fn plan(guest: [u32; 2], window: [u32; 2]) -> Sizes {
    let asked = |name: &[u8]| env::value(name).and_then(|v| std::str::from_utf8(v).ok());
    let scale = wanted_scale(asked(b"APH_RES_SCALE"));
    let shown = wanted_shown(asked(b"APH_OUT_SCALE"), scale);
    let k = wanted_axes(guest, window);
    let sizes = Sizes::new(guest, scale, k.map(|k| scale * k), shown);
    sizes.publish();
    if sizes.axes != [1.0; 2] || shown > 1.0 {
        let ([x, y], [w, h]) = (k, sizes.size);
        eprintln!(
            "[RSX vulkan] internal resolution x{scale:.2}, x{x:.3} wide and x{y:.3} tall for the aspect setting, \
             the picture x{shown:.3} the scene (display image {w}x{h})"
        );
    }
    let mut d = display();
    (d.sizes, d.options) = (sizes, None);
    sizes
}

/// The widest target of a game's that is sure to fit at a scale past [`SAFE_SCALE`]: a surface can be wider than
/// the picture.
const WIDE: f32 = 2048.0;
/// A device takes this whatever its limits, when the picture fits: it was the most before there was more.
const SAFE_SCALE: f32 = 4.0;

/// The sizes on a device with these limits, smaller when it can't draw the planned ones. A setting may come from a
/// better GPU, and the menu that lowers it needs a running game.
pub fn fit(limits: &vk::PhysicalDeviceLimits) -> Sizes {
    let side = limits.max_image_dimension2_d;
    let room = [limits.max_framebuffer_width, limits.max_framebuffer_height].map(|v| v.min(side));
    display().room = room;
    lower(room, (side as f32 / WIDE).max(SAFE_SCALE), "for this GPU")
}

/// Takes [`Sizes::within`]'s in place of the planned ones, and says so.
fn lower(room: [u32; 2], most: f32, why: &str) -> Sizes {
    let was = display().sizes;
    let now = was.within(room, most);
    if now != was {
        let ([ow, oh], [w, h]) = (was.size, now.size);
        eprintln!(
            "[RSX vulkan] a picture of {ow}x{oh} is too large {why}: internal resolution x{:.2} -> x{:.2}, {w}x{h}",
            was.scale, now.scale
        );
        now.publish();
        display().sizes = now;
    }
    now
}

/// Makes the image, black once the open batch has run: whether it did. Without the memory for it the sizes halve,
/// down to the game's own. After the layout.
pub fn open() -> bool {
    let made = loop {
        let was = display().sizes;
        if let Some(made) = image(was.size) {
            break made;
        }
        let whole = was.scale * was.shown;
        if whole <= 1.0 {
            return false;
        }
        lower(
            [u32::MAX; 2],
            (whole / 2.0).max(1.0),
            "for the free video memory",
        );
    };
    display().image = made;
    let Some((m, cmd)) = table::alone() else {
        return false;
    };
    // SAFETY: the batch has no pass, and the image was just made.
    unsafe { blacken(m.device(), cmd, made.image) };
    true
}

/// Before the device is detached, with nothing running.
pub fn close() {
    let old = {
        let mut d = display();
        [std::mem::take(&mut d.image), std::mem::take(&mut d.between)]
    };
    if let Some(m) = memory() {
        for image in old {
            m.destroy_image(image);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scale_has_bounds() {
        let is = |text, v: f32| assert_eq!(wanted_scale(text).to_bits(), v.to_bits(), "{text:?}");
        is(None, 1.0);
        is(Some("2"), 2.0);
        is(Some(" 0.75 "), 0.75);
        is(Some("9"), 9.0);
        is(Some("12"), 10.0);
        for bad in ["", "0", "0.1", "-2", "nan", "large"] {
            is(Some(bad), 1.0);
        }
    }

    #[test]
    fn a_gpu_gets_no_more_than_it_can_draw() {
        let ten = Sizes::new([960, 704], 10.0, [10.0; 2], 1.0);
        assert_eq!(ten.size, [9600, 7040]);
        assert_eq!(ten.within([32768; 2], 16.0), ten, "room for it");
        assert_eq!(
            ten.within([16384; 2], 8.0).size,
            [7680, 5632],
            "wide surfaces"
        );
        let small = ten.within([4096; 2], 4.0);
        assert_eq!(small.size, [3840, 2816]);
        // The shape stays, and a picture sharper than the scene gives that up first.
        let wide = Sizes::new([1280, 720], 2.0, [3.0, 2.0], 2.0).within([4096; 2], 4.0);
        assert_eq!(wide.size[0], 4096);
        assert!((wide.scale - 2.0).abs() < 1e-6 && (wide.shown - 4096.0 / 3840.0).abs() < 1e-5);
        assert_eq!(wide.axes, [3.0, 2.0]);
        let less = Sizes::new([1280, 720], 4.0, [6.0, 4.0], 1.0).within([4096; 2], 4.0);
        assert_eq!((less.size[0], less.shown.to_bits()), (4096, 1f32.to_bits()));
        assert!(less.size[1].abs_diff(4096 * 720 / 1920) <= 1);
    }

    #[test]
    fn the_display_image_follows_both_axes() {
        let s = Sizes::new([1280, 720], 2.0, [2.0 * 1.3125, 2.0], 1.0);
        assert_eq!(s.size, [3360, 1440]);
        assert_eq!(
            Sizes::new([1280, 704], 1.0, [1.0; 2], 1.0).size,
            [1280, 704]
        );
    }

    #[test]
    fn the_picture_may_be_sharper_than_the_scene_and_never_less() {
        let is = |text, scale, v: f32| assert_eq!(wanted_shown(text, scale).to_bits(), v.to_bits());
        is(None, 2.0, 1.0);
        is(Some("2"), 1.0, 2.0);
        is(Some("3"), 2.0, 1.5);
        is(Some("1"), 2.0, 1.0);
        let s = Sizes::new([1280, 720], 1.0, [1.5, 1.0], 2.0);
        assert_eq!(s.size, [3840, 1440]);
        let axes = s.of_targets();
        assert_eq!(axes.of([960, 704]), [1.5, 1.0]);
        assert_eq!(axes.of([1280, 720]), [3.0, 2.0]);
    }
}
