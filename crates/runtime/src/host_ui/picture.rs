//! Pictures of the menu without a game or a GPU, for looking at a layout at any screen size:
//! the triangles the renderer would draw, rasterised here over a frame or a flat colour.
//!
//! `APH_UI_PICTURES=<folder> cargo test -p perihelion-runtime --lib host_ui::picture -- --ignored`
//! writes one PNG per page. `APH_UI_ROWS=<file>` gives it a game's rows (see [`read_rows`]),
//! `APH_UI_PICTURE_SIZES=1280x720,1080x2340t@150` the sizes (`t` a touch screen, `@` the text
//! size in percent), and `APH_UI_PICTURE_UNDER=<png>` puts a frame under them.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use super::items::{self, Act, Item, Page, Sub};
use super::{OPEN, draw, layout, menu, text};
use crate::host_draw::{Draw, Vtx};
use crate::host_font::Font;

/// An RGB picture.
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

impl Picture {
    pub fn flat(w: usize, h: usize, c: [u8; 3]) -> Self {
        Self {
            w,
            h,
            rgb: c.iter().copied().cycle().take(w * h * 3).collect(),
        }
    }

    /// `path` scaled to `w` x `h`, cut to its shape (nearest pixel).
    fn under(path: &Path, w: usize, h: usize) -> Self {
        let file = std::io::BufReader::new(std::fs::File::open(path).expect("the frame under it"));
        let mut dec = png::Decoder::new(file);
        dec.set_transformations(png::Transformations::normalize_to_color8());
        let mut r = dec.read_info().expect("a PNG");
        let mut buf = vec![0; r.output_buffer_size().expect("its size")];
        let i = r.next_frame(&mut buf).expect("its pixels");
        let (iw, ih, n) = (i.width as usize, i.height as usize, i.color_type.samples());
        let (cw, ch) = if iw * h > ih * w {
            (ih * w / h, ih)
        } else {
            (iw, iw * h / w)
        };
        let (ox, oy) = ((iw - cw) / 2, (ih - ch) / 2);
        let mut p = Self::flat(w, h, [0; 3]);
        for y in 0..h {
            for x in 0..w {
                let s = ((oy + y * ch / h) * iw + ox + x * cw / w) * n;
                for k in 0..3 {
                    p.rgb[(y * w + x) * 3 + k] = buf[s + if n < 3 { 0 } else { k }];
                }
            }
        }
        p
    }

    pub fn save(&self, path: &Path) {
        let f = std::io::BufWriter::new(std::fs::File::create(path).expect("the picture's file"));
        #[allow(clippy::cast_possible_truncation, reason = "a screen's size")]
        let mut e = png::Encoder::new(f, self.w as u32, self.h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()
            .and_then(|mut w| w.write_image_data(&self.rgb))
            .expect("a PNG");
    }

    /// Triangles over the picture, as the overlay pipeline blends them: the vertex colour, its
    /// alpha times the atlas' coverage (bilinear).
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names,
        reason = "a small rasteriser"
    )]
    fn draw(&mut self, v: &[Vtx], atlas: &[u8], aw: usize, ah: usize) {
        // In bands, one a thread: a big screen takes a debug build long enough as it is.
        let (w, h) = (self.w, self.h);
        let band = h.div_ceil(8);
        std::thread::scope(|s| {
            for (i, rgb) in self.rgb.chunks_mut(band * w * 3).enumerate() {
                let y0 = i * band;
                s.spawn(move || {
                    Self::draw_band(rgb, w, (y0, (y0 + band).min(h)), v, atlas, aw, ah)
                });
            }
        });
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::many_single_char_names,
        reason = "a small rasteriser"
    )]
    fn draw_band(
        rgb: &mut [u8],
        w: usize,
        (y0, y1): (usize, usize),
        v: &[Vtx],
        atlas: &[u8],
        aw: usize,
        ah: usize,
    ) {
        let edge = |a: &Vtx, b: &Vtx, x: f32, y: f32| {
            (b.x - a.x).mul_add(y - a.y, -((b.y - a.y) * (x - a.x)))
        };
        let texel = |x: i64, y: i64| {
            let x = x.clamp(0, aw as i64 - 1) as usize;
            let y = y.clamp(0, ah as i64 - 1) as usize;
            f32::from(atlas.get(y * aw + x).copied().unwrap_or(0))
        };
        for t in v.as_chunks::<3>().0 {
            let [a, b, c] = t;
            let area = edge(a, b, c.x, c.y);
            if area.abs() < 1e-6 {
                continue;
            }
            let lo = |f: fn(&Vtx) -> f32| f(a).min(f(b)).min(f(c)).floor().max(0.0) as usize;
            let hi = |f: fn(&Vtx) -> f32| f(a).max(f(b)).max(f(c)).ceil().max(0.0) as usize;
            // A shape, not a letter: the solid block all over.
            let solid = a.u == b.u && b.u == c.u && a.v == b.v && b.v == c.v;
            for y in lo(|p| p.y).max(y0)..hi(|p| p.y).min(y1) {
                for x in lo(|p| p.x)..hi(|p| p.x).min(w) {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let k = [
                        edge(b, c, px, py) / area,
                        edge(c, a, px, py) / area,
                        edge(a, b, px, py) / area,
                    ];
                    // Shared edges belong to one side, so nothing is blended twice.
                    if k[0] < 0.0 || k[1] < 0.0 || k[2] <= 0.0 && area > 0.0 || k[2] < 0.0 {
                        continue;
                    }
                    let mix = |f: &dyn Fn(&Vtx) -> f32| {
                        k[0].mul_add(f(a), k[1].mul_add(f(b), k[2] * f(c)))
                    };
                    let cover = if solid {
                        1.0
                    } else {
                        let (u, t) = (
                            mix(&|p| p.u).mul_add(aw as f32, -0.5),
                            mix(&|p| p.v).mul_add(ah as f32, -0.5),
                        );
                        let (fu, ft) = (u - u.floor(), t - t.floor());
                        let (iu, it) = (u.floor() as i64, t.floor() as i64);
                        let top = texel(iu, it).mul_add(1.0 - fu, texel(iu + 1, it) * fu);
                        let low = texel(iu, it + 1).mul_add(1.0 - fu, texel(iu + 1, it + 1) * fu);
                        top.mul_add(1.0 - ft, low * ft) / 255.0
                    };
                    let ch = |s: u32| mix(&|p| ((p.rgba >> s) & 255) as f32);
                    let alpha = ch(24) / 255.0 * cover;
                    for (i, s) in [0, 8, 16].into_iter().enumerate() {
                        let d = &mut rgb[((y - y0) * w + x) * 3 + i];
                        *d = f32::from(*d).mul_add(1.0 - alpha, ch(s) * alpha).round() as u8;
                    }
                }
            }
        }
    }
}

/// An empty font, its letters made at `px`.
pub fn font(px: i32) -> Font {
    let mut f = Font::default();
    f.fit(px);
    // Tests make many: no two alike.
    static GEN: AtomicU32 = AtomicU32::new(1);
    f.gen_ = GEN.fetch_add(1000, Ordering::Relaxed);
    f
}

/// The menu as it is now, over `under`, its letters in `f`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "a screen's size"
)]
pub fn overlay(under: &mut Picture, f: &mut Font, touch: bool) {
    let screen = (under.w as f32, under.h as f32);
    text::install(f, draw::letter_size(screen, touch));
    paint(under, f, |d| draw::menu(d, screen, touch));
}

/// What `build` draws, over `under`, its letters in `f`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "a screen's size"
)]
pub fn paint(under: &mut Picture, f: &Font, build: impl FnOnce(&mut Draw<'_>)) {
    let (aw, ah) = layout::atlas_size(f);
    let (aw, ah) = (aw as usize, ah as usize);
    let mut v = vec![Vtx::default(); 98_304];
    let n = {
        let mut d = Draw {
            v: &mut v,
            n: 0,
            font: f,
            aw: aw as f32,
            ah: ah as f32,
        };
        build(&mut d);
        d.n
    };
    assert!(n > 0 && n + 3 < v.len(), "{n} vertices: none, or too many");
    // The letters on top of the atlas; the sheet's pictures below them stay empty here.
    let mut atlas = vec![0u8; aw * ah];
    let (fw, fh) = (f.atlas_w as usize, f.atlas_h as usize);
    for y in 0..fh {
        atlas[y * aw..y * aw + fw].copy_from_slice(&f.pixels[y * fw..][..fw]);
    }
    under.draw(&v[..n], &atlas, aw, ah);
}

/// Rows as a game's table writes them down for this tool, one a line, tabs between:
/// page, sub, key, label, help, default, `value=label|...`, flags (`bar`, `restart`,
/// `open:<sub>`, `pick:<setting>=<value>`, `do`, `note`, `game:<value>`), `when` as `key=value`, and
/// `value:key=value,...|...` for a bundle.
fn read_rows(text: &str) -> Vec<Item> {
    fn own(s: &str) -> &'static str {
        Box::leak(s.to_owned().into_boxed_str())
    }
    fn pairs(s: &str, sep: char) -> &'static [items::Choice] {
        let v: Vec<items::Choice> = s
            .split(sep)
            .filter_map(|c| c.split_once('='))
            .map(|(v, l)| (own(v), own(l)))
            .collect();
        Box::leak(v.into_boxed_slice())
    }
    text.lines()
        .filter(|l| !l.is_empty())
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            let c = |i: usize| c.get(i).copied().unwrap_or("");
            let page = Page::named(c(0)).unwrap_or_else(|| panic!("no page {}", c(0)));
            let mut it = Item {
                sub: own(c(1)),
                help: own(c(4)),
                default: own(c(5)),
                choices: pairs(c(6), '|'),
                when: c(8).split_once('=').map(|(k, v)| (own(k), own(v))),
                ..Item::setting(page, own(c(2)), own(c(3)))
            };
            let bundle: Vec<items::Bundle> = c(9)
                .split('|')
                .filter_map(|b| b.split_once(':'))
                .map(|(v, sets)| (own(v), pairs(sets, ',')))
                .collect();
            it.bundle = Box::leak(bundle.into_boxed_slice());
            for f in c(7).split(' ') {
                match f {
                    "bar" => it.bar = true,
                    "restart" => it.restart = true,
                    "do" => it.act = Act::Run(items::Done::default),
                    "note" => it.act = Act::Note,
                    "keys" => it.act = Act::Bind(items::Device::Keys),
                    "buttons" => it.act = Act::Bind(items::Device::Pad),
                    "game" => {
                        it.act = Act::Game {
                            get: |k| {
                                items::all()
                                    .iter()
                                    .find(|i| i.key == k)
                                    .map(|i| i.default.into())
                            },
                            set: |_, _| {},
                        };
                    }
                    _ => {
                        if let Some((of, value)) =
                            f.strip_prefix("pick:").and_then(|p| p.split_once('='))
                        {
                            it.act = Act::Pick {
                                of: own(of),
                                value: own(value),
                                ask: sample,
                            };
                        }
                        if let Some(s) = f.strip_prefix("open:") {
                            it.act = Act::Open(match s {
                                "trophies" => Sub::Trophies,
                                "sync" => Sub::Sync,
                                "cheats" => Sub::Cheats,
                                s => Sub::Rows(own(&s.replace('_', " "))),
                            });
                        }
                    }
                }
            }
            it
        })
        .collect()
}

/// `APH_UI_ASK="title|text|button|button"`: what a `pick` asks.
fn sample() -> Option<items::Ask> {
    let text = std::env::var("APH_UI_ASK").ok()?;
    let mut parts = text.split('|').map(String::from);
    Some(items::Ask {
        title: parts.next()?,
        text: parts.next()?,
        answers: parts
            .map(|label| items::Answer {
                label,
                run: || items::Next::Leave,
            })
            .collect(),
    })
}

#[test]
#[ignore = "writes pictures for a person to look at"]
fn pages() {
    let _t = items::tests::turn();
    let dir = PathBuf::from(std::env::var_os("APH_UI_PICTURES").expect("APH_UI_PICTURES"));
    std::fs::create_dir_all(&dir).expect("the pictures' folder");
    let rows = std::env::var_os("APH_UI_ROWS").expect("APH_UI_ROWS");
    let rows = read_rows(&std::fs::read_to_string(rows).expect("the rows"));
    let sizes = std::env::var("APH_UI_PICTURE_SIZES").unwrap_or_else(|_| "1920x1080".into());
    let only = std::env::var("APH_UI_PICTURE_PAGES").unwrap_or_default();
    let under = std::env::var_os("APH_UI_PICTURE_UNDER");
    // "KEY=value ...": the settings as someone has them.
    let set = std::env::var("APH_UI_PICTURE_SET").unwrap_or_default();
    // Someone who saved 12 minutes ago, and the controller in their hands.
    let saved = std::time::SystemTime::now() - std::time::Duration::from_secs(12 * 60 + 5);
    *menu::tests::LAST_SAVE.lock().expect("the save's time") = Some(saved);
    *draw::HANDS.lock().expect("the controller") =
        match std::env::var("APH_UI_PICTURE_PAD").as_deref() {
            Ok("ps") => Some(crate::pad::Names::PlayStation),
            Ok("xbox") => Some(crate::pad::Names::Xbox),
            Ok("switch") => Some(crate::pad::Names::Switch),
            _ => None,
        };
    // A game's movie with its menu letters, and what they are called: "file;title font;font".
    if let Ok(l) = std::env::var("APH_UI_LETTERS") {
        let v: Vec<&str> = l.split(';').collect();
        let m = std::fs::read(v[0]).expect("the movie");
        let read = |n: &str| super::swf_font::SwfFont::read(&m, n).expect("its font");
        text::use_game(read(v[1]), read(v[2]));
    }
    OPEN.store(true, Ordering::Release);
    let mut f = font(24);
    for size in sizes.split(',') {
        let (dims, scale) = size.split_once('@').unwrap_or((size, "100"));
        let (dims, touch) = dims.strip_suffix('t').map_or((dims, false), |d| (d, true));
        let (w, h) = dims.split_once('x').expect("WxH");
        let (w, h): (usize, usize) = (w.parse().expect("W"), h.parse().expect("H"));
        items::register_with(rows.clone(), None, |k| {
            (k == draw::TEXT_SIZE).then(|| scale.to_owned())
        });
        for (k, v) in set.split(' ').filter_map(|s| s.split_once('=')) {
            items::set(&super::Own, k, v);
        }
        for page in Page::ALL {
            if !only.is_empty() && !only.split(',').any(|o| o == page.name()) {
                continue;
            }
            menu::open_at(Some(page));
            // "2": the page behind the page's third row; "2,1": the second row there, too.
            let open = std::env::var("APH_UI_PICTURE_OPEN").unwrap_or_default();
            for n in open.split(',').filter(|n| !n.is_empty()) {
                menu::pick(&super::Own, n.parse().expect("a row"), 1);
            }
            if let Ok(n) = std::env::var("APH_UI_PICTURE_ROW") {
                menu::hover(n.parse().expect("a row"));
            }
            let mut pic = under.as_ref().map_or_else(
                || Picture::flat(w, h, [60, 80, 84]),
                |u| Picture::under(Path::new(u), w, h),
            );
            overlay(&mut pic, &mut f, touch);
            pic.save(&dir.join(format!("{size}-{}.png", page.name().to_lowercase())));
        }
    }
    OPEN.store(false, Ordering::Release);
}
