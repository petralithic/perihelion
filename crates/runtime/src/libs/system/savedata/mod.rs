//! cellSaveData: a title's saves, through its own callbacks.
//!
//! The title starts a save or a load, and the firmware asks it, one callback at a time, which
//! save it means (from a list the player may see, or one the title picks from itself), what to
//! say about it, and then for one file operation after another. Each callback is handed three
//! structures in guest memory: a result, what the firmware knows, and what the title wants.

#![allow(non_snake_case, reason = "the firmware's names")]

mod flags;
mod pfd;
mod pick;
mod store;

use crate::hle::{CELL_OK, Ctx, err, guest};
use crate::ppu::image::structures;
use pick::{AUTO, Offer, Pick};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use store::{Info, SaveDir, SaveFile, Store, Times, is_plain_name};

/// `CELL_CANCEL`: the player closed the list.
const CLOSED: i32 = 1;
const ERROR_CBRESULT: i32 = err(0x8002_B401);
const ERROR_ACCESS: i32 = err(0x8002_B402);
const ERROR_INTERNAL: i32 = err(0x8002_B403);
const ERROR_PARAM: i32 = err(0x8002_B404);
const ERROR_NODATA: i32 = err(0x8002_B40B);

mod user;

/// `CELL_SAVEDATA_CBRESULT_*`: go on, or stop here with nothing wrong.
const NEXT: i32 = 0;
const LAST: i32 = 1;
const LAST_NOCONFIRM: i32 = 2;
const NODATA: i32 = -4;

/// Most entries a title may ask to see of a list.
const LIST_MAX: u32 = 2048;
const DIRECTORY_SIZE: u32 = 32;
const FILE_NAME_SIZE: u32 = 13;
/// `CellSaveDataDirList`: a folder name, then list parameters we leave empty.
const DIR_ENTRY: u32 = 48;
/// `CellSaveDataFileStat`.
const FILE_ENTRY: u32 = 56;

// ---- Guest memory for the callbacks ----

/// Guest memory for the callbacks' structures, moved by [`structures`]. One callback's structures are in use at a time, by whoever holds
/// [`ARENA`].
const ARENA_START: u32 = 0x024E_0000;
const ARENA_END: u32 = 0x0250_0000;
static ARENA: Mutex<()> = Mutex::new(());

/// Hands out zeroed guest memory from the start of the arena.
struct Arena {
    next: u32,
    end: u32,
}

impl Arena {
    fn new() -> Self {
        let next = structures(ARENA_START);
        Self {
            next,
            end: next + (ARENA_END - ARENA_START),
        }
    }

    fn take(&mut self, size: u32) -> Result<u32, i32> {
        let at = self.next;
        let end = u64::from(at) + u64::from(size.next_multiple_of(16));
        if end > u64::from(self.end) {
            return Err(ERROR_INTERNAL);
        }
        self.next = end as u32;
        guest::zero(at, size);
        Ok(at)
    }
}

/// `CellSaveDataCBResult`: `result`, `progressBarInc`, `errNeedSizeKB`, `invalidMsg`,
/// `userdata`.
struct CbResult(u32);

impl CbResult {
    const SIZE: u32 = 20;

    fn new(arena: &mut Arena, userdata: u32) -> Result<Self, i32> {
        let at = arena.take(Self::SIZE)?;
        guest::w32(at + 16, userdata);
        Ok(Self(at))
    }

    fn call(&self, callback: u32, get: u32, set: u32) -> i32 {
        guest::call(callback, &[self.0, get, set].map(u64::from));
        guest::r32(self.0).cast_signed()
    }

    /// A callback may leave another pointer for the next one to find.
    fn userdata(&self) -> u32 {
        guest::r32(self.0 + 16)
    }
}

/// Writes `text` into a field of `size` bytes, leaving it a NUL.
fn put_text(at: u32, text: &[u8], size: u32) {
    guest::write(at, &text[..text.len().min(size as usize - 1)]);
}

fn put_i64(at: u32, v: i64) {
    guest::write(at, &v.to_be_bytes());
}

fn put_times(at: u32, t: &Times) {
    put_i64(at, t.accessed);
    put_i64(at + 8, t.modified);
    put_i64(at + 16, t.changed);
}

fn text(at: u32, max: u32) -> String {
    String::from_utf8_lossy(&guest::cstr(at, max)).into_owned()
}

/// The string `pointer` points at, when it isn't null.
fn text_at(pointer: u32, max: u32) -> Option<String> {
    let at = guest::r32(pointer);
    (at != 0).then(|| text(at, max))
}

/// `CellSaveDataSystemFileParam`: where its fields are.
mod param {
    pub const TITLE: (u32, u32) = (0, 128);
    pub const SUBTITLE: (u32, u32) = (128, 128);
    pub const DETAIL: (u32, u32) = (256, 1024);
    pub const ATTRIBUTE: u32 = 1280;
    pub const LIST_PARAM: (u32, u32) = (1288, 8);
}

fn put_info(at: u32, i: &Info) {
    for ((field, size), text) in [
        (param::TITLE, &i.title),
        (param::SUBTITLE, &i.subtitle),
        (param::DETAIL, &i.detail),
        (param::LIST_PARAM, &i.list_param),
    ] {
        put_text(at + field, text, size);
    }
    guest::w32(at + param::ATTRIBUTE, i.attribute);
}

fn get_info(at: u32) -> Info {
    let text = |(field, size)| guest::cstr(at + field, size - 1);
    Info {
        title: text(param::TITLE),
        subtitle: text(param::SUBTITLE),
        detail: text(param::DETAIL),
        attribute: guest::r32(at + param::ATTRIBUTE),
        list_param: text(param::LIST_PARAM),
    }
}

// ---- Quitting ----

/// Saves and loads under way.
static BUSY: AtomicI32 = AtomicI32::new(0);
/// The game is quitting: none may start.
static CLOSED_FOR_QUIT: AtomicBool = AtomicBool::new(false);

/// A save or load under way, until dropped. The quit waits for it, so that it never cuts one
/// short.
struct UnderWay;

impl UnderWay {
    /// Never returns once the game is quitting: the process ends before a file is touched.
    fn start() -> Self {
        // Sequentially consistent, with `close`: either this sees the gate shut, or the quit
        // sees this one under way.
        BUSY.fetch_add(1, Ordering::SeqCst);
        let this = Self;
        if CLOSED_FOR_QUIT.load(Ordering::SeqCst) {
            drop(this);
            println!("[cellSaveData] the game is quitting: this one never starts");
            loop {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        this
    }
}

impl Drop for UnderWay {
    fn drop(&mut self) {
        BUSY.fetch_sub(1, Ordering::SeqCst);
    }
}

// ---- One save or load ----

/// The title's callbacks for a save or load, and the pointer they share.
#[derive(Clone, Copy)]
struct Callbacks {
    stat: u32,
    /// Null: no file is touched.
    file: u32,
    userdata: u32,
}

/// `fileType`s with a name of their own.
const CONTENT: [(u32, &str); 4] = [
    (2, "ICON0.PNG"),
    (3, "ICON1.PAM"),
    (4, "PIC1.PNG"),
    (5, "SND0.AT3"),
];
const SECURE: u32 = 0;
const NORMAL: u32 = 1;

fn file_type(f: &SaveFile) -> u32 {
    CONTENT
        .iter()
        .find(|(_, name)| *name == f.name)
        .map_or(if f.secure { SECURE } else { NORMAL }, |(t, _)| *t)
}

/// Stops with what a callback's negative `result` means to the title.
const fn go_on(result: i32) -> Result<i32, i32> {
    match result {
        NODATA => Err(ERROR_NODATA),
        r if r < 0 => Err(ERROR_CBRESULT),
        r => Ok(r),
    }
}

/// Free space told to a title: always enough for a save.
const FREE_KB: u32 = 1024 * 1024;

/// The stat callback: what is there, and what to say about the save.
/// `CellSaveDataStatGet` is 1,704 bytes, `CellSaveDataStatSet` 12.
fn stat(
    save: &SaveDir,
    directory: &str,
    files_max: u32,
    cb: &mut Callbacks,
) -> Result<(i32, Option<Info>), i32> {
    let there = save.exists();
    let files = if there && files_max > 0 {
        save.files()
    } else {
        Vec::new()
    };
    let shown = files.len().min(files_max as usize);

    let mut arena = Arena::new();
    let result = CbResult::new(&mut arena, cb.userdata)?;
    let get = arena.take(1704)?;
    let set = arena.take(12)?;
    let list = if shown > 0 {
        arena.take(shown as u32 * FILE_ENTRY)?
    } else {
        0
    };
    guest::w32(get, FREE_KB);
    guest::w32(get + 4, u32::from(!there));
    put_text(get + 32, directory.as_bytes(), DIRECTORY_SIZE);
    if there {
        put_times(get + 8, &save.times());
        put_info(get + 64, &save.info());
    }
    guest::w32(get + 1628, files.len() as u32);
    guest::w32(get + 1632, shown as u32);
    guest::w32(get + 1636, list);
    for (f, at) in files[..shown]
        .iter()
        .zip((list..).step_by(FILE_ENTRY as usize))
    {
        guest::w32(at, file_type(f));
        guest::write(at + 8, &f.size.to_be_bytes());
        put_times(at + 16, &f.times);
        put_text(at + 40, f.name.as_bytes(), FILE_NAME_SIZE);
    }

    let r = go_on(result.call(cb.stat, get, set))?;
    cb.userdata = result.userdata();
    let wanted = guest::r32(set);
    Ok((r, (wanted != 0).then(|| get_info(wanted))))
}

/// Does what the title asked for in `set` (`CellSaveDataFileSet`): the bytes read or written.
fn operate(save: &SaveDir, set: u32) -> Result<u32, i32> {
    const READ: u32 = 0;
    const WRITE: u32 = 1;
    const DELETE: u32 = 2;
    const WRITE_NOTRUNC: u32 = 3;

    let operation = guest::r32(set);
    let kind = guest::r32(set + 8);
    let [offset, size, room, buffer] = [32, 36, 40, 44].map(|o| guest::r32(set + o));
    let name = match CONTENT.iter().find(|(t, _)| *t == kind) {
        Some((_, name)) => (*name).to_owned(),
        None if kind > NORMAL => return Err(ERROR_PARAM),
        None => text_at(set + 28, FILE_NAME_SIZE).ok_or(ERROR_PARAM)?,
    };
    if !is_plain_name(&name)
        || name.len() >= FILE_NAME_SIZE as usize
        || (operation != DELETE && buffer == 0)
    {
        return Err(ERROR_PARAM);
    }
    let size = size.min(room);
    let done = match operation {
        READ => save.read(&name, offset, size).map(|data| {
            guest::write(buffer, &data);
            flags::note(&data, false);
            data.len() as u32
        }),
        WRITE | WRITE_NOTRUNC => {
            let data = guest::read(buffer, size);
            let truncate = operation == WRITE && offset == 0;
            save.write(&name, offset, &data, truncate, kind == SECURE)
                .map(|()| {
                    if operation == WRITE {
                        flags::note(&data, true);
                    }
                    size
                })
        }
        DELETE => save.remove(&name).map(|()| 0),
        _ => Ok(0),
    };
    println!("[cellSaveData] file op={operation} type={kind} '{name}' at {offset}: {done:?}");
    done.map_err(|_| ERROR_ACCESS)
}

/// The file callback, again and again: each time it is told how much the last operation moved,
/// and asks for the next.
fn files(save: &SaveDir, cb: &mut Callbacks) -> Result<(), i32> {
    let mut moved = 0;
    loop {
        let mut arena = Arena::new();
        let result = CbResult::new(&mut arena, cb.userdata)?;
        let get = arena.take(0x44)?;
        let set = arena.take(0x30)?;
        guest::w32(get, moved);
        if go_on(result.call(cb.file, get, set))? != NEXT {
            return Ok(());
        }
        cb.userdata = result.userdata();
        moved = operate(save, set)?;
    }
}

/// Saves to or loads from `directory`.
fn run(directory: &str, saving: bool, set_buf: u32, mut cb: Callbacks) -> Result<(), i32> {
    let _under_way = UnderWay::start();
    let _arena = ARENA.lock().unwrap_or_else(PoisonError::into_inner);
    let what = if saving { "save" } else { "load" };
    println!("[cellSaveData] {what} '{directory}'");
    let files_max = guest::r32(set_buf + 4);
    if files_max > LIST_MAX {
        return Err(ERROR_PARAM);
    }
    let save = Store::player().save(directory);
    let (result, info) = stat(&save, directory, files_max, &mut cb)?;
    if saving && let Some(info) = info {
        save.write_info(&info).map_err(|e| {
            println!("[cellSaveData] the details of '{directory}' could not be written: {e}");
            ERROR_ACCESS
        })?;
    }
    if cb.file != 0 && result == NEXT {
        files(&save, &mut cb)?;
        if saving {
            note_written();
        }
    }
    println!("[cellSaveData] {what} '{directory}' done");
    Ok(())
}

// ---- Which save ----

/// When the player last saved, in Unix seconds; 0 until asked or saved.
static LAST_WRITTEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// When the player last saved: now or in an earlier session. `None` without a save.
#[cfg(not(test))]
pub fn last_written() -> Option<std::time::SystemTime> {
    use std::sync::atomic::Ordering::Relaxed;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let store = Store::player();
        let newest = store.list("").iter().map(|d| store.save(d).written()).max();
        let newest = newest.and_then(|t| u64::try_from(t).ok()).unwrap_or(0);
        LAST_WRITTEN.fetch_max(newest, Relaxed);
    });
    let at = LAST_WRITTEN.load(Relaxed);
    (at != 0).then(|| std::time::UNIX_EPOCH + std::time::Duration::from_secs(at))
}

/// A save was written.
fn note_written() {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    LAST_WRITTEN.store(
        now.map_or(0, |d| d.as_secs()),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The title's saves whose folder starts with the prefix in `set_list`, in the order it asks for
/// (`CellSaveDataSetList`: `sortType`, `sortOrder`, `dirNamePrefix`).
fn listed(set_list: u32) -> Vec<String> {
    const SUBTITLE: u32 = 1;
    const ASCENDING: u32 = 1;
    let store = Store::player();
    let names = store.list(&text_at(set_list + 8, 256).unwrap_or_default());
    // A title that loads a save by itself takes the first: by name, that was always slot 1.
    let (mut names, ascending) = if guest::r32(set_list) == SUBTITLE {
        (store.by_subtitle(names), true)
    } else {
        (store.newest_first(names), false)
    };
    if ascending != (guest::r32(set_list + 4) == ASCENDING) {
        names.reverse();
    }
    names
}

/// Writes `names` as `CellSaveDataDirList`s.
fn put_names(at: u32, names: &[String]) {
    for (name, at) in names.iter().zip((at..).step_by(DIR_ENTRY as usize)) {
        guest::zero(at, DIR_ENTRY);
        put_text(at, name.as_bytes(), DIRECTORY_SIZE);
    }
}

/// `CellSaveDataListGet` and `CellSaveDataFixedGet`: how many saves there are, how many are
/// shown, and the list.
fn put_list_get(at: u32, count: usize, shown: usize, list: u32) {
    guest::w32(at, count as u32);
    guest::w32(at + 4, shown as u32);
    guest::w32(at + 8, if shown == 0 { 0 } else { list });
}

/// How long a save or load with nothing on screen lasts at least. Here one is over within milliseconds, sooner
/// than a title may have come to wait for it: Into the Nexus sometimes stood still at its start when its load was
/// over before it had opened the first menu file. `APH_SAVE_AUTO_MS` says otherwise.
#[cfg(not(test))]
fn least_time() -> Duration {
    static LEAST: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *LEAST.get_or_init(|| {
        let ms = std::env::var("APH_SAVE_AUTO_MS").ok();
        Duration::from_millis(ms.and_then(|v| v.parse().ok()).unwrap_or(1000))
    })
}

#[cfg(test)]
const fn least_time() -> Duration {
    Duration::ZERO
}

/// What is left to wait of `least`. A call that was refused, or came as the game quits, is over at once.
fn left_of(least: Duration, lasted: Duration, r: Result<(), i32>) -> Duration {
    if matches!(r, Err(ERROR_PARAM | CLOSED)) {
        Duration::ZERO
    } else {
        least.saturating_sub(lasted)
    }
}

/// The title picks the save itself, with nothing on screen.
fn automatic(saving: bool, a: [u32; 9]) -> Result<(), i32> {
    let begun = std::time::Instant::now();
    let r = automatic_now(saving, a);
    std::thread::sleep(left_of(least_time(), begun.elapsed(), r));
    r
}

fn automatic_now(saving: bool, a: [u32; 9]) -> Result<(), i32> {
    let [
        _version,
        dialog,
        set_list,
        set_buf,
        choose,
        stat,
        file,
        _container,
        userdata,
    ] = a;
    if dialog > 2 || set_list == 0 || set_buf == 0 || choose == 0 {
        return Err(ERROR_PARAM);
    }
    let max = guest::r32(set_buf);
    if max > LIST_MAX {
        return Err(ERROR_PARAM);
    }
    let names = listed(set_list);
    let shown = names.len().min(max as usize);
    let (directory, userdata) = {
        let _arena = ARENA.lock().unwrap_or_else(PoisonError::into_inner);
        let mut arena = Arena::new();
        let result = CbResult::new(&mut arena, userdata)?;
        let get = arena.take(0x4C)?;
        let set = arena.take(12)?; // dirName, newIcon, option
        let list = arena.take(shown as u32 * DIR_ENTRY)?;
        put_names(list, &names[..shown]);
        put_list_get(get, names.len(), shown, list);
        match result.call(choose, get, set) {
            NEXT => {}
            LAST | LAST_NOCONFIRM => return Ok(()),
            r => {
                println!("[cellSaveData] the title picked no save ({r}; {shown} shown)");
                return Err(ERROR_CBRESULT);
            }
        }
        if stat == 0 || guest::r32(set + 8) > 1 {
            return Err(ERROR_PARAM);
        }
        // The name may be in the memory the next callback gets.
        let name = text_at(set, DIRECTORY_SIZE).ok_or(ERROR_PARAM)?;
        (name, result.userdata())
    };
    if !is_directory(&directory) {
        return Err(ERROR_PARAM);
    }
    let cb = Callbacks {
        stat,
        file,
        userdata,
    };
    run(&directory, saving, set_buf, cb)
}

fn is_directory(name: &str) -> bool {
    is_plain_name(name) && name.len() < DIRECTORY_SIZE as usize
}

/// The player picks from the saves the title offers.
fn from_list(saving: bool, a: [u32; 8]) -> Result<(), i32> {
    let [
        _version,
        set_list,
        set_buf,
        choose,
        stat,
        file,
        _container,
        userdata,
    ] = a;
    if set_list == 0 || set_buf == 0 || choose == 0 || stat == 0 {
        return Err(ERROR_PARAM);
    }
    let max = match guest::r32(set_buf) {
        0 => LIST_MAX,
        n => n,
    };
    let mut names = listed(set_list);
    names.truncate(max as usize);
    let (offer, userdata) = {
        let _arena = ARENA.lock().unwrap_or_else(PoisonError::into_inner);
        let mut arena = Arena::new();
        let result = CbResult::new(&mut arena, userdata)?;
        let get = arena.take(0x4C)?;
        let set = arena.take(24)?;
        // This list goes into the title's own buffer: `bufSize` and `buf` of the
        // `CellSaveDataSetBuf`.
        let buffer = guest::r32(set_buf + 36);
        let room = (guest::r32(set_buf + 32) / DIR_ENTRY).min(guest::r32(set_buf));
        let shown = if buffer == 0 {
            0
        } else {
            names.len().min(room as usize)
        };
        put_names(buffer, &names[..shown]);
        put_list_get(get, names.len(), shown, buffer);
        match result.call(choose, get, set) {
            NEXT => {}
            LAST | LAST_NOCONFIRM => return Ok(()),
            _ => return Err(ERROR_CBRESULT),
        }
        (read_offer(set), result.userdata())
    };
    println!("[cellSaveData] the title offers {offer:?}");
    let person = crate::libs::input::pad::player_active();
    let directory = match pick::from_list(Store::player(), &AUTO, person, saving, &offer) {
        Pick::Save(name) => name,
        Pick::Closed => return Err(CLOSED),
        // Never a save the title didn't offer: writing would be the end of it.
        Pick::Nothing if saving => return Err(ERROR_NODATA),
        Pick::Nothing => names.into_iter().next().ok_or(ERROR_NODATA)?,
    };
    if !is_directory(&directory) {
        return Err(ERROR_PARAM);
    }
    let cb = Callbacks {
        stat,
        file,
        userdata,
    };
    run(&directory, saving, set_buf, cb)
}

/// `CellSaveDataListSet`: `focusPosition`, `focusDirName`, `fixedListNum`, `fixedList`,
/// `newData` (whose second word is the folder's name).
fn read_offer(set: u32) -> Offer {
    /// As many as the save screen has room for.
    const SAVES_MAX: u32 = 64;
    let (count, saves, new) = (
        guest::r32(set + 8),
        guest::r32(set + 12),
        guest::r32(set + 16),
    );
    Offer {
        saves: (0..if saves == 0 { 0 } else { count.min(SAVES_MAX) })
            .map(|i| text(saves + i * DIR_ENTRY, DIRECTORY_SIZE))
            .collect(),
        new: (new != 0)
            .then(|| text_at(new + 4, DIRECTORY_SIZE))
            .flatten(),
        focus: guest::r32(set),
        focus_name: text_at(set + 4, DIRECTORY_SIZE),
    }
}

fn rc(r: Result<(), i32>) -> i32 {
    r.err().unwrap_or(CELL_OK)
}

/// The console's save list takes its time. A Crack in Time's front end looks once a frame for
/// the save thread's busy flag, and never moved on after a save, or a load with nothing to load,
/// that was over before it looked.
fn take_console_time() {
    #[cfg(not(test))]
    {
        let ms = std::env::var("APH_SAVE_UI_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000);
        std::thread::sleep(Duration::from_millis(ms));
    }
}

#[allow(clippy::too_many_arguments, reason = "the firmware's signature")]
pub fn cellSaveDataListSave2(
    version: u32,
    list: u32,
    buf: u32,
    choose: u32,
    stat: u32,
    file: u32,
    container: u32,
    userdata: u32,
) -> i32 {
    let r = from_list(
        true,
        [version, list, buf, choose, stat, file, container, userdata],
    );
    if r != Err(CLOSED) {
        take_console_time();
    }
    rc(r)
}

#[allow(clippy::too_many_arguments, reason = "the firmware's signature")]
pub fn cellSaveDataListLoad2(
    version: u32,
    list: u32,
    buf: u32,
    choose: u32,
    stat: u32,
    file: u32,
    container: u32,
    userdata: u32,
) -> i32 {
    let r = from_list(
        false,
        [version, list, buf, choose, stat, file, container, userdata],
    );
    // With no save and no screen to say so it is over at once, and the front end stays dimmed.
    if r == Err(ERROR_NODATA) {
        take_console_time();
    }
    rc(r)
}

pub fn cellSaveDataDelete2(_container: u32) -> i32 {
    pick::delete_list(Store::player());
    CELL_OK
}

/// Nine arguments: r3 to r10, and the last in the caller's parameter save area, which has a
/// doubleword for each from 48 bytes above the stack pointer.
fn nine(ctx: &Ctx) -> [u32; 9] {
    std::array::from_fn(|i| {
        if i < 8 {
            ctx.gpr[3 + i] as u32
        } else {
            guest::r64((ctx.gpr[1] as u32).wrapping_add(48 + 8 * 8)) as u32
        }
    })
}

fn list_auto_save(ctx: &mut Ctx) {
    ctx.gpr[3] = i64::from(rc(automatic(true, nine(ctx)))).cast_unsigned();
}

fn list_auto_load(ctx: &mut Ctx) {
    ctx.gpr[3] = i64::from(rc(automatic(false, nine(ctx)))).cast_unsigned();
}

/// The calls with an argument on the stack.
pub static STACK_ARG_EXPORTS: &[crate::hle::Export] = &[
    crate::hle::Export {
        name: c"cellSaveDataListAutoSave",
        handler: list_auto_save,
    },
    crate::hle::Export {
        name: c"cellSaveDataListAutoLoad",
        handler: list_auto_load,
    },
    crate::hle::Export {
        name: c"cellSaveDataUserListSave",
        handler: user::list_save,
    },
    crate::hle::Export {
        name: c"cellSaveDataUserListLoad",
        handler: user::list_load,
    },
    crate::hle::Export {
        name: c"cellSaveDataUserListAutoSave",
        handler: user::list_auto_save,
    },
    crate::hle::Export {
        name: c"cellSaveDataUserListAutoLoad",
        handler: user::list_auto_load,
    },
];

pub mod ffi {
    //! For the game: quitting, and Continue at start. Nothing here panics.
    use super::{AUTO, BUSY, CLOSED_FOR_QUIT, Store};
    use std::ffi::{CStr, c_char, c_int};
    use std::sync::atomic::Ordering;

    /// `int ps3_savedata_busy(void)`: saves and loads under way.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_savedata_busy() -> c_int {
        BUSY.load(Ordering::SeqCst)
    }

    /// `int ps3_savedata_close(void)`: the game is quitting. No save or load starts from now
    /// on; answers how many are still under way, for the quit to wait for.
    #[unsafe(no_mangle)]
    pub extern "C" fn ps3_savedata_close() -> c_int {
        CLOSED_FOR_QUIT.store(true, Ordering::SeqCst);
        ps3_savedata_busy()
    }

    /// `void aph_save_autopick_once(void)`: the next load list picks the newest save itself.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_save_autopick_once() {
        AUTO.arm();
    }

    /// `void aph_save_autopick_cancel(void)`.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_save_autopick_cancel() {
        AUTO.cancel();
    }

    /// `int aph_save_autopick_pending(void)`: 1 until a load list has used it up.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_save_autopick_pending() -> c_int {
        AUTO.is_armed().into()
    }

    /// `int aph_save_autopick_taken(void)`: how many have been used up.
    #[unsafe(no_mangle)]
    pub extern "C" fn aph_save_autopick_taken() -> c_int {
        AUTO.taken()
    }

    /// `int aph_save_any(const char* prefix)`: 1 when a save whose folder starts with `prefix`
    /// could be loaded.
    ///
    /// # Safety
    /// `prefix` is null or a NUL-terminated string.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn aph_save_any(prefix: *const c_char) -> c_int {
        let prefix = if prefix.is_null() {
            c""
        } else {
            // SAFETY: the caller's contract.
            unsafe { CStr::from_ptr(prefix) }
        };
        let store = Store::player();
        let any = store
            .list(&prefix.to_string_lossy())
            .iter()
            .any(|n| store.save(n).is_loadable());
        any.into()
    }
}

#[cfg(test)]
mod tests;
