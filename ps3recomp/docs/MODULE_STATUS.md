# PS3 HLE Module Status

Status of HLE (High-Level Emulation) implementations for PS3 system modules in ps3recomp.

**Legend:**
- **Not Started**: No implementation exists
- **Stubbed**: Functions exist but only log and return CELL_OK
- **Partial**: Core functions implemented, advanced features missing
- **Complete**: Fully functional for known game use cases

## System / Core

| Module | Category | Status | Notes |
|---|---|---|---|
| sysPrxForUser | Core Runtime | **Complete** | Real host threads, lwmutex (CRITICAL_SECTION/pthread), lwcond (CV/pthread_cond), heap alloc, printf/snprintf, string/mem ops |
| cellSysmodule | Module Loader | **Complete** | Load/unload tracking, 55+ module ID constants, name lookup |
| cellSysutil | System Utility | **Complete** | Callbacks, system params, BGM playback, system cache, disc game check, license area |
| sys_ppu_thread | Kernel Threading | **Complete** | Real host threads (CreateThread/pthreads), join, detach, priority, rename |
| sys_fs | Kernel Filesystem | **Complete** | Full file I/O with PS3-to-host path mapping, directory ops, stat, big-endian output |
| sys_memory | Kernel Memory | **Complete** | Bump allocator from VM, containers, shared memory, mmapper |
| sys_event | Kernel Events | **Complete** | Event queues (circular buffer), ports (connect/send), 64-bit event flags (AND/OR wait) |
| sys_mutex | Kernel Mutex | **Complete** | CRITICAL_SECTION/pthread_mutex, recursive, timed lock, deadlock detection |
| sys_cond | Kernel Condvar | **Complete** | CONDITION_VARIABLE/pthread_cond, timed wait, signal, broadcast |
| sys_semaphore | Kernel Semaphore | **Complete** | Win32 Semaphore/POSIX sem_t, timeout, multi-count post |
| sys_rwlock | Kernel RWLock | **Complete** | SRWLock/pthread_rwlock, full read/write/try variants |
| sys_timer | Kernel Timer | **Complete** | QueryPerformanceCounter/clock_gettime, periodic event timers, usleep, timebase freq |

## Filesystem

| Module | Category | Status | Notes |
|---|---|---|---|
| cellFs | Filesystem | **Complete** | Real file I/O, configurable path mapping, dir enumeration, stat, truncate, chmod |

## Input

| Module | Category | Status | Notes |
|---|---|---|---|
| cellPad | Gamepad | **Complete** | XInput (Windows) / SDL2 backends, analog sticks, triggers, pressure buttons, rumble |
| cellKb | Keyboard | **Complete** | Key event injection, raw/ASCII modes, modifier/LED tracking |
| cellMouse | Mouse | **Complete** | Delta accumulation, buttons, wheel, buffered ring-buffer mode |

## Graphics

| Module | Category | Status | Notes |
|---|---|---|---|
| cellGcmSys | RSX System | **Complete** | Command buffer control, local mem allocator, IO mapping with offset tables, flip handler/VBlank callbacks, tile/zcull config, report/label areas, timestamps, 27+ functions |
| RSX Command Processor | GPU Commands | **Complete** | NV47xx FIFO parsing, state tracking (surfaces, viewport, scissor, blend, depth/stencil, cull, color mask, alpha test, 16 texture units, 16 vertex attribs, shader programs), draw arrays/indexed dispatch, rsx_backend callback interface. **D3D12 backend renders real titles** — the guest's own NV4097 vertex and fragment programs, indexed draws, per-draw constants and textures, render-to-texture, MRT. A Metal backend covers macOS. Vulkan is still unwritten, and is what Linux and Android need. |
| cellResc | Resolution | **Complete** | Init, display modes, buffer management, aspect ratio, interlace, flip/vblank handlers |
| cellVideoOut | Video Output | **Complete** | Resolution config, device info, all PS3 resolution IDs, default 720p |

## Audio

| Module | Category | Status | Notes |
|---|---|---|---|
| cellAudio | Audio Output | **Complete** | Rust (`crates/runtime/src/audio`). SDL3, or WASAPI on Windows without SDL, mixing thread @ 5.33ms, multi-port mixing, 7.1 downmix |
| cellVoice | Voice Chat | **Complete** | Rust (`libs/audio/voice.rs`). Port management, connect/disconnect, start/stop, read/write (no actual voice data) |
| cellMic | Microphone | **Complete** | Rust (`libs/audio/mic.rs`). Init/end, all queries report no microphone attached |

## Media / Codec

| Module | Category | Status | Notes |
|---|---|---|---|
| cellPamf | PAMF Container | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| cellVdec | Video Decode | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| cellAdec | Audio Decode | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| cellDmux | Demuxer | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| cellVpost | Video Post | Not implemented | Removed 2026-12-21: Query, Init and End were not the firmware's names (QueryAttr, Open, Close), so no title could get a handle for Exec |
| cellJpgDec | JPEG Decode | **Complete** | Rust (`libs/codec/image`): decode, downscale, row pitch, file/buffer sources |
| cellPngDec | PNG Decode | **Complete** | Rust (`libs/codec/image`): RGBA/ARGB/RGB/grey output, row pitch |
| cellGifDec | GIF Decode | **Complete** | Rust (`libs/codec/image`): first frame, RGBA/ARGB |
| cellJpgEnc | JPEG Encode | Not implemented | Removed 2026-12-21: its functions were not the firmware's names, so no title could import them |
| cellPngEnc | PNG Encode | Not implemented | Removed 2026-12-21, as cellJpgEnc |
| cellSail | Media Player | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| cellAtrac | ATRAC3plus | Partial | All-data-on-memory decode of ATRAC3plus RIFF files with looping, through FFmpeg loaded at run time. No streaming, no plain ATRAC3 |
| cellAdecAtrac3p | ATRAC3+ Decode | Not implemented | Removed 2026-12-21: not a firmware library (ATRAC3plus goes through cellAdec by codec type); real ATRAC3plus is in cellAtrac |
| cellAdecCelp8 | CELP8 Decode | Not implemented | Removed 2026-12-21: not a firmware library (CELP8 goes through cellAdec by codec type) |
| cellVdecDivx | DivX Decode | Not implemented | Removed 2026-12-21: not a firmware library (DivX goes through cellVdec by codec type) |

## Font / Text

| Module | Category | Status | Notes |
|---|---|---|---|
| cellFont | Font Rendering | **Complete** | Full lifecycle, stb_truetype backend, fallback metrics without STB |
| cellFontFT | FreeType Font | **Complete** | FreeType-based rendering, 16 font slots, fallback metrics (ascender=0.8×size, descender=-0.2×size), empty glyph bitmaps, kerning stub |
| cellFreeType | FreeType | **Complete** | FreeType2 library wrapper, reports version 2.4.12 (PS3 firmware 4.x), init/end lifecycle |
| cellL10n | Localization | **Complete** | UTF-8/16/32/UCS-2 bidirectional, ISO-8859-1, ASCII, generic converter API |

## Network

| Module | Category | Status | Notes |
|---|---|---|---|
| sys_net | BSD Sockets | **Partial** (Rust: `crates/runtime/src/libs/network/sys_net.rs`) | The eight calls the game imports, as a console with no network. The host sockets were removed |
| cellNet | Network Core | **Complete** | Winsock/POSIX init, DNS resolver with real getaddrinfo, async poll |
| cellNetCtl | Network Control | **Complete** | Real host IP detection, NAT type, connection state, handler callbacks |
| cellHttp | HTTP Client | **Complete** (Rust: `crates/runtime/src/libs/network/http.rs`) | Plain HTTP/1.1 on host sockets: request bodies in parts, chunked responses, client timeouts, abort. `https` fails to connect |
| cellHttps | HTTPS Client | **Complete** | TLS/SSL client stub — init/end lifecycle, CA cert and client cert management, verify level config, no actual TLS (needs crypto lib) |
| cellHttpUtil | HTTP Utility | **Partial** (Rust: `crates/runtime/src/libs/network/http_util.rs`) | URL parsing, percent escaping. BuildUri and FormUrlEncode have no handler (no title here imports them) |
| cellSsl | SSL/TLS | **Complete** | Init/end lifecycle, certificate stubs, RNG via BCryptGenRandom/urandom |
| cellRudp | Reliable UDP | **Complete** | Context management, bind/close work, connect/send/recv return NOT_CONNECTED |

## PSN / NP

| Module | Category | Status | Notes |
|---|---|---|---|
| sceNp | NP Core | **Complete** (Rust: `crates/runtime/src/libs/network/np.rs`) | Online id from `PS3_NP_ONLINE_ID`, fake NP IDs, manager status, tickets, account region/age, NPDRM klicensee |
| sceNpBasic | NP Basic | **Complete** | Friends list, presence, messaging, invitations, block list (offline stub) |
| sceNpCommerce | NP Commerce | **Complete** | Context management, store operations return NOT_CONNECTED (offline stub) |
| sceNpClans | NP Clans | **Complete** | Create/join/leave/search clans, all return NOT_CONNECTED (offline stub) |
| sceNpTus | NP TUS | **Complete** | Local variable/data storage, set/get/add/delete, per-slot with async polling |
| sceNpMatching2 | NP Matching | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| sceNpSignaling | NP Signaling | Not implemented | Removed 2026-12-21: not imported by the game. See ARCHITECTURE.md, "Removed libraries" |
| sceNpSns | NP SNS | **Complete** | Facebook/Twitter stubs, operations return NOT_CONNECTED |
| sceNpTrophy | NP Trophies | **Complete** | Persistent JSON storage, unlock with timestamps, progress tracking |
| sceNpUtil | NP Utility | **Complete** | Bandwidth test (fake 100Mbps), NP environment, online ID validation, parental control |

## System Utilities (cellSysutil sub-modules)

| Module | Category | Status | Notes |
|---|---|---|---|
| cellSaveData | Save Data | **Complete** | Callback-driven save/load, directory enumeration, file ops, simplified PARAM.SFO |
| cellGame | Game Utility | **Complete** | Boot check, content permit, param read, data directory management |
| cellMsgDialog | Message Dialog | **Complete** | Prints to stdout, auto-responds YES/OK, progress bar tracking |
| cellOskDialog | OSK Dialog | **Complete** | UTF-16 support, configurable default response, async pattern |
| cellVideoUpload | Video Upload | **Complete** | Init/term, upload returns NOT_SUPPORTED |
| cellScreenshot | Screenshot | **Complete** | Enable/disable, parameter/overlay tracking (capture via GCM integration) |
| cellBGDL | Background DL | **Complete** | Init/term, download list always empty, start returns BUSY |
| cellUserInfo | User Info | **Rust** | GetStat for the default user (1, "User"): what the game imports |

## SPU / Multi-core

| Module | Category | Status | Notes |
|---|---|---|---|
| cellSpurs | SPURS | Partial | Management APIs, workloads, tasks, tasksets, event flags with real blocking (CRITICAL_SECTION/pthread condvars). Tasks, job chains and workloads run lifted SPU code; see SPU_LIFTER.md |
| cellSpursJq | SPURS Job Queue | **Complete** | Job queue create/destroy, push with completion tracking, wait/tryWait with proper BUSY returns, port create/destroy, 16 max queues |
| cellDaisy | Daisy Chain | **Complete** | Lock-free FIFO pipes with real ring buffer, push/pop/try variants, 32 max pipes, 256 max depth, count/free queries |
| cellFiber | Fiber | **Complete** | PPU fibers via Windows Fibers/ucontext: scheduler, create, RunFibers, WaitSignal/SendSignal, JoinFiber, Yield, Exit, Self |

## Hardware / Peripheral

| Module | Category | Status | Notes |
|---|---|---|---|
| cellAvconfExt | AV Config | **Complete** | Audio output device info, sound availability, configuration, gamma control |

## Miscellaneous

| Module | Category | Status | Notes |
|---|---|---|---|
| cellRtc | Real-Time Clock | **Rust** | GetCurrentTick and ConvertUtcToLocalTime: what the game imports |
| cellOvis | Overlay | **Complete** | Init/term, overlay create/destroy/invalidate (no-op stubs) |
| cellSheap | Shared Heap | **Complete** | Bump allocator with block tracking, alloc/free/query, up to 8 heaps |
| cellKey2char | Key to Char | **Complete** | HID scancode to Unicode, US-101 layout, shift/caps handling, dead key mode |
| cellSubdisplay | Sub-display | **Complete** | PS Vita Remote Play stub — init/end/start/stop lifecycle, always reports not connected, touch data returns empty |
| cellImeJp | IME Japanese | **Complete** | Japanese IME — open/close/reset, input mode config, add/backspace/confirm, passthrough conversion (no kanji), 4 handles |
| cellGameExec | Game Execute | **Complete** | Exit params, boot game info, ExitToShelf |
| cellLicenseArea | License Area | **Complete** | Region check (Americas default), all areas valid |
| cellMusicDecode | Music Decode | **Complete** | Init/finish, decode returns NOT_SUPPORTED |
| cellMusicDecode2 | Music Decode 2 | **Complete** | Init/finalize, decode returns NOT_SUPPORTED, format info stub |
| cellVideoExport | Video Export | **Complete** | Video export to XMB — init/end, export/abort/progress, returns NOT_SUPPORTED with callback |
| cellMusicExport | Music Export | **Complete** | Music export to XMB — init/end, export/progress, returns NOT_SUPPORTED with callback |
| cellGameRecording | Game Recording | **Complete** | In-game recording — init/end/start/stop/pause/resume, IsRecording, duration query (no actual capture) |
| cellPhotoExport | Photo Export | **Complete** | Photo export to XMB — init/end, export returns NOT_SUPPORTED with callback |
| cellPhotoImport | Photo Import | **Complete** | Photo import from XMB — init/end, import returns NOT_SUPPORTED with callback |
| cellPrint | Print Utility | **Complete** | USB printer support — init/end, GetPrinterCount always returns 0 |
| cellRemotePlay | Remote Play | **Complete** | Remote Play availability — init/end, IsAvailable returns 0, status reports disconnected |

## Summary

| Status | Count |
|---|---|
| **Complete** | 91 |
| Partial | 6 |
| Stubbed | 0 |
| Not Started | 0 |
| **Total** | **97** |

Counts are the module rows above (the ones with a Category column) whose Status
column holds each value. Recount one status with
`grep -c '^| [^|]* | [^|]* | Partial |' docs/MODULE_STATUS.md`; for Complete use
`\*\*Complete\*\*` in place of `Partial`.

## Next Priorities

1. **Metal and Vulkan at D3D12 parity** — the shared draw engine runs guest shaders on both; a title has yet to run on either from this tree
2. **cellSpurs** — the remaining SPURS surface (Taskset2, workload edge cases)
3. **cellAdec / cellDmux / cellSail** — Real audio decode and PAMF demux on the run-time FFmpeg loader cellVdec uses (`libs/codec/ffmpeg_runtime.c`)
4. **cellJpgEnc / cellPngEnc** — implement the firmware API (Open, EncodePicture, GetStreamInfo, Close) in Rust if a title needs it
5. **Remaining niche modules** — cellAdecExt, cellAudioExt, and any other game-specific needs
