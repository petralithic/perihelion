cmake_minimum_required(VERSION 3.20)
# Keep in step with the changelog in README.md. This sat at 0.3.0 until August
# 2026 while the project shipped 0.6.x through 0.8.0, so every build printed
# "ps3recomp runtime v0.3.0" and was believed. v0.9.0 is the first TAGGED one.
project(ps3recomp_runtime
    VERSION 0.19.0
    LANGUAGES C CXX
    DESCRIPTION "ps3recomp - Static recompilation runtime for PS3 games"
)

# ---------------------------------------------------------------------------
# Standards
# ---------------------------------------------------------------------------
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(PS3RECOMP_BUILD_TESTS "Build unit tests" OFF)

# ---------------------------------------------------------------------------
# Collect source files
# ---------------------------------------------------------------------------

# HLE library sources
file(GLOB_RECURSE HLE_SOURCES
    "libs/system/*.c"
    "libs/filesystem/*.c"
    "libs/input/*.c"
    "libs/audio/*.c"
    "libs/video/*.c"
    "libs/spurs/*.c"
)
# Exclude test harnesses (e.g. libs/video/tests/*): they define their own main().
list(FILTER HLE_SOURCES EXCLUDE REGEX "/tests/")

# The Vulkan RSX backend is opt-in while it grows (stage V0: clear + present).
# It loads libvulkan at run time, so building needs only the Vulkan headers --
# no target-architecture libvulkan, which keeps cross-compiling simple.
option(PS3RECOMP_RSX_VULKAN "Build the Vulkan RSX backend" OFF)
# The GPU replay bench (Perihelion crates/gpu-replay): rsx-gpu-replay, the walker, draw
# engine and Vulkan backend fed from a capture with no game. Needs PS3RECOMP_RSX_VULKAN; its
# Rust static library stands in for crates/ffi (it carries the same runtime functions).
option(PS3RECOMP_GPU_REPLAY "Build rsx-gpu-replay (needs PS3RECOMP_RSX_VULKAN)" OFF)
list(FILTER HLE_SOURCES EXCLUDE REGEX "rsx_vulkan_backend\\.c$")
if(PS3RECOMP_RSX_VULKAN)
    find_path(PS3RECOMP_VULKAN_INCLUDE_DIR vulkan/vulkan.h)
    if(NOT PS3RECOMP_VULKAN_INCLUDE_DIR)
        message(FATAL_ERROR "Vulkan headers not found. Debian/Ubuntu: "
            "libvulkan-dev, Fedora: vulkan-headers -- or pass "
            "-DPS3RECOMP_VULKAN_INCLUDE_DIR=<dir containing vulkan/vulkan.h>")
    endif()
    list(APPEND HLE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/libs/video/rsx_vulkan_backend.c")
    # HLSL -> SPIR-V for guest programs: a stub unless glslang is found below.
    list(APPEND HLE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/libs/video/rsx_shader_spirv.cpp")
endif()

# cellAtrac decodes with FFmpeg's ATRAC3plus decoder as extracted by PPSSPP
# (LGPL-2.1, kept separate in third_party/at3_standalone -- see its README).
# PS3RECOMP_ATRAC_LGPL=OFF swaps the decoder for a stub that fails every open, which keeps the library and any
# binary linked from it free of LGPL code (third_party/at3_stub); the title then sees an ATRAC error.
option(PS3RECOMP_ATRAC_LGPL "Link the LGPL-2.1 ATRAC3plus decoder (cellAtrac)" ON)
if(PS3RECOMP_ATRAC_LGPL)
    file(GLOB AT3_SOURCES "third_party/at3_standalone/*.cpp")
    set_source_files_properties(${AT3_SOURCES} PROPERTIES COMPILE_OPTIONS "-w")  # upstream code
    list(APPEND HLE_SOURCES ${AT3_SOURCES})
else()
    list(APPEND HLE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/at3_stub/at3_stub.c")
endif()

# Runtime core (syscalls, PPU, SPU, memory)
file(GLOB_RECURSE RUNTIME_SOURCES
    "runtime/*.c"
    "runtime/*.cpp"
)
# Exclude:
#  - test harnesses (runtime/*/tests/*): they have their own main() and #include
#    per-game generated headers (spu_recomp.h) that a plain library build lacks.
#  - the PPU boot scaffold (runtime/ppu/, runtime/host/): these are compiled
#    per-game against the lifter-generated ppu_recomp.h (and the game's RSX/D3D12
#    backend), not as part of the game-agnostic runtime library. See
#    docs/PPU_RECOMP.md.
list(FILTER RUNTIME_SOURCES EXCLUDE REGEX "/tests/|/runtime/ppu/|/runtime/host/")

# ---------------------------------------------------------------------------
# Static library
# ---------------------------------------------------------------------------
add_library(ps3recomp_runtime STATIC
    ${HLE_SOURCES}
    ${RUNTIME_SOURCES}
)

target_include_directories(ps3recomp_runtime PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
# Every runtime source reads the environment through Rust (crates/runtime/src/env.rs): looked
# up once per name, then from a lock-free table, never a walk of an environment another thread
# is changing. include/ps3_env.h turns getenv into ps3_getenv.
if(MSVC)
    target_compile_options(ps3recomp_runtime PRIVATE "/FI${CMAKE_CURRENT_SOURCE_DIR}/include/ps3_env.h")
else()
    target_compile_options(ps3recomp_runtime PRIVATE "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/include/ps3_env.h\"")
endif()

# HLE modules include their own headers
target_include_directories(ps3recomp_runtime PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/libs/system"
    "${CMAKE_CURRENT_SOURCE_DIR}/libs/filesystem"
    "${CMAKE_CURRENT_SOURCE_DIR}/libs/input"
    "${CMAKE_CURRENT_SOURCE_DIR}/libs/audio"
    "${CMAKE_CURRENT_SOURCE_DIR}/libs/video"
    "${CMAKE_CURRENT_SOURCE_DIR}/libs/spurs"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/spu"
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# ---------------------------------------------------------------------------
# Perihelion's Rust side of the runtime: C functions that have moved to Rust
# keep their C names in perihelion-runtime's ffi modules, so the callers here
# don't change. One copy of Rust's std per binary: a project that links its
# own Rust static library depending on perihelion-runtime (Aphelion's engine)
# sets PS3RECOMP_RUST_LIB to that library's CMake target or path before
# add_subdirectory, and the runtime links it. Otherwise (ps3recomp built
# alone, its tests) cargo builds crates/ffi here, which carries the same
# functions, for the target CMake builds for.
# ---------------------------------------------------------------------------
# A parent's plain set() of it before add_subdirectory must win on the first configure
# too: under the OLD behaviour (minimum 3.20 here) creating the cache entry drops it.
if(POLICY CMP0126)
    cmake_policy(SET CMP0126 NEW)
endif()
set(PS3RECOMP_RUST_LIB "" CACHE STRING
    "CMake target or path of a Rust static library that depends on perihelion-runtime; empty builds crates/ffi here")
if(PS3RECOMP_RUST_LIB)
    target_link_libraries(ps3recomp_runtime PUBLIC "${PS3RECOMP_RUST_LIB}")
    message(STATUS "  Rust runtime: ${PS3RECOMP_RUST_LIB}")
else()
    get_filename_component(_phf_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    if(NOT EXISTS "${_phf_root}/crates/ffi/Cargo.toml")
        message(FATAL_ERROR "ps3recomp needs Perihelion's crates/ffi beside it (${_phf_root}), or -DPS3RECOMP_RUST_LIB")
    endif()
    find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin" "$ENV{USERPROFILE}/.cargo/bin")
    if(NOT CARGO_EXECUTABLE)
        message(FATAL_ERROR "ps3recomp's runtime needs Rust's cargo (https://rustup.rs)")
    endif()
    # The target triple: Android by ABI, Windows by toolchain, Apple by
    # CMAKE_OSX_ARCHITECTURES, else whatever cargo builds natively.
    set(_phf_proc "${CMAKE_SYSTEM_PROCESSOR}")
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        list(LENGTH CMAKE_OSX_ARCHITECTURES _phf_narch)
        if(_phf_narch GREATER 1)
            message(FATAL_ERROR "One architecture per build: crates/ffi has no universal build yet")
        endif()
        set(_phf_proc "${CMAKE_OSX_ARCHITECTURES}")
    elseif(WIN32 AND CMAKE_VS_PLATFORM_NAME)
        set(_phf_proc "${CMAKE_VS_PLATFORM_NAME}")
    elseif(WIN32 AND CMAKE_C_COMPILER_ARCHITECTURE_ID)
        set(_phf_proc "${CMAKE_C_COMPILER_ARCHITECTURE_ID}")
    endif()
    string(TOLOWER "${_phf_proc}" _phf_proc)
    set(_phf_arch "")
    if(_phf_proc MATCHES "^(arm64|aarch64)$")
        set(_phf_arch aarch64)
    elseif(_phf_proc MATCHES "^(amd64|x86_64|x64)$")
        set(_phf_arch x86_64)
    endif()
    # An iOS build picks its Rust target (device or Simulator) once, at configure time, so the
    # SDK must stay fixed: Xcode's generator can switch it per build.
    if(CMAKE_SYSTEM_NAME STREQUAL "iOS" AND CMAKE_GENERATOR STREQUAL "Xcode")
        message(FATAL_ERROR "iOS builds need a single-SDK generator such as Ninja, with "
            "CMAKE_OSX_SYSROOT naming iphoneos or iphonesimulator: the Rust target is chosen "
            "at configure time and Xcode can switch the SDK later")
    endif()
    set(_phf_triple "")
    if(ANDROID)
        if(ANDROID_ABI STREQUAL "arm64-v8a")
            set(_phf_triple aarch64-linux-android)
        elseif(ANDROID_ABI STREQUAL "x86_64")
            set(_phf_triple x86_64-linux-android)
        else()
            message(FATAL_ERROR "No Rust target for Android ABI ${ANDROID_ABI}")
        endif()
    elseif(WIN32 AND _phf_arch)
        if(MSVC)
            set(_phf_triple ${_phf_arch}-pc-windows-msvc)
        elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
            set(_phf_triple ${_phf_arch}-pc-windows-gnullvm)   # LLVM MinGW (zig)
        else()
            set(_phf_triple ${_phf_arch}-pc-windows-gnu)       # GCC MinGW: libgcc, no libunwind
        endif()
    elseif(APPLE AND _phf_arch AND CMAKE_SYSTEM_NAME STREQUAL "iOS")
        # iPhone and iPad, or the iOS Simulator when the sysroot is the simulator SDK. The triple
        # is chosen once, here (an Xcode generator is refused above).
        if(CMAKE_OSX_SYSROOT MATCHES "[Ss]imulator")
            # Rust's x86_64-apple-ios is the Intel Simulator; only arm64 has a separate -sim.
            if(_phf_arch STREQUAL "x86_64")
                set(_phf_triple x86_64-apple-ios)
            else()
                set(_phf_triple ${_phf_arch}-apple-ios-sim)
            endif()
        else()
            set(_phf_triple ${_phf_arch}-apple-ios)
        endif()
    elseif(APPLE AND _phf_arch AND (CMAKE_CROSSCOMPILING OR CMAKE_OSX_ARCHITECTURES))
        set(_phf_triple ${_phf_arch}-apple-darwin)
    elseif(CMAKE_CROSSCOMPILING AND _phf_arch AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_phf_triple ${_phf_arch}-unknown-linux-gnu)
    endif()
    set(_phf_dir "${CMAKE_CURRENT_BINARY_DIR}/perihelion-ffi")
    set(_phf_pkg perihelion-ffi)
    if(PS3RECOMP_GPU_REPLAY)
        set(_phf_pkg perihelion-gpu-replay)
    endif()
    string(REPLACE "-" "_" _phf_stem "${_phf_pkg}")
    set(_phf_args build --release --locked --quiet -p ${_phf_pkg}
        --manifest-path "${_phf_root}/Cargo.toml" --target-dir "${_phf_dir}")
    set(_phf_out "${_phf_dir}/release")
    if(_phf_triple)
        list(APPEND _phf_args --target ${_phf_triple})
        set(_phf_out "${_phf_dir}/${_phf_triple}/release")
    endif()
    if(_phf_triple MATCHES "-msvc$" OR (MSVC AND NOT _phf_triple))
        set(_phf_lib "${_phf_out}/${_phf_stem}.lib")
    else()
        set(_phf_lib "${_phf_out}/lib${_phf_stem}.a")
    endif()
    set(_phf_env "")
    if(APPLE AND CMAKE_OSX_DEPLOYMENT_TARGET AND CMAKE_SYSTEM_NAME STREQUAL "iOS")
        list(APPEND _phf_env "IPHONEOS_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    elseif(APPLE AND CMAKE_OSX_DEPLOYMENT_TARGET)
        list(APPEND _phf_env "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()
    # Cargo decides what is out of date, so it runs on every build (a no-op
    # when nothing changed).
    add_custom_target(perihelion_ffi_build ALL
        COMMAND ${CMAKE_COMMAND} -E env ${_phf_env} "${CARGO_EXECUTABLE}" ${_phf_args}
        BYPRODUCTS "${_phf_lib}"
        WORKING_DIRECTORY "${_phf_root}"
        COMMENT "Building Perihelion's Rust runtime (${_phf_pkg})"
        VERBATIM)
    add_library(perihelion_ffi STATIC IMPORTED GLOBAL)
    set_target_properties(perihelion_ffi PROPERTIES IMPORTED_LOCATION "${_phf_lib}")
    add_dependencies(perihelion_ffi perihelion_ffi_build)
    # What Rust's std needs from the system in a static library
    # (`--print native-static-libs`, Rust 1.100).
    if(WIN32)
        set(_phf_sys kernel32 ntdll userenv ws2_32 dbghelp synchronization)
        if(NOT MSVC AND CMAKE_C_COMPILER_ID MATCHES "Clang")
            list(APPEND _phf_sys unwind)
        endif()
        set_property(TARGET perihelion_ffi PROPERTY INTERFACE_LINK_LIBRARIES ${_phf_sys})
    elseif(ANDROID)
        set_property(TARGET perihelion_ffi PROPERTY INTERFACE_LINK_LIBRARIES dl log unwind m)
    elseif(UNIX AND NOT APPLE)
        set_property(TARGET perihelion_ffi PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m rt util gcc_s)
    endif()
    target_link_libraries(ps3recomp_runtime PUBLIC perihelion_ffi)
    add_dependencies(ps3recomp_runtime perihelion_ffi)
endif()
# What a test target links for the runtime's Rust functions.
if(PS3RECOMP_RUST_LIB)
    set(PS3RECOMP_RUST "${PS3RECOMP_RUST_LIB}")
else()
    set(PS3RECOMP_RUST perihelion_ffi)
endif()

# Platform-specific link libraries
if(WIN32)
    target_link_libraries(ps3recomp_runtime PRIVATE
        ws2_32      # Winsock for network modules
        ole32       # COM for WASAPI audio
        bcrypt      # BCryptGenRandom for SSL RNG
    )
    # aph: a Windows build that shares Android's SDL2 input/audio/window
    # layer (touch overlay, controller mapping, one Vulkan surface path).
    option(PS3RECOMP_WIN_USE_SDL2 "Windows: SDL2 for pad, audio and the Vulkan window" OFF)
    if(NOT PS3RECOMP_WIN_USE_SDL2)
        target_link_libraries(ps3recomp_runtime PRIVATE xinput)   # XInput pad backend
    endif()
    if(PS3RECOMP_WIN_USE_SDL2)
        if(NOT TARGET SDL2::SDL2)
            find_package(SDL2 REQUIRED CONFIG)
        endif()
        target_link_libraries(ps3recomp_runtime PUBLIC SDL2::SDL2)
        target_compile_definitions(ps3recomp_runtime PUBLIC
            PS3RECOMP_PAD_USE_SDL2 PS3RECOMP_AUDIO_USE_SDL2)
        message(STATUS "  SDL2:         Windows pad/audio/window via SDL2")
    endif()
else()
    # cellPad and cellAudio select their SDL2 backends unconditionally off
    # Windows (see PAD_BACKEND_SDL2 / AUDIO_BACKEND_SDL2), so SDL2 is required
    # here -- docs/BUILDING.md already lists it as the Linux/macOS dependency.
    # A parent project (the Android build) may already have added SDL2 from
    # source; its target is then the SDL2 to use, and there is no package.
    if(TARGET SDL2::SDL2)
        set(SDL2_FOUND TRUE)
    else()
        find_package(SDL2 QUIET)
    endif()
    if(SDL2_FOUND)
        if(TARGET SDL2::SDL2)
            target_link_libraries(ps3recomp_runtime PRIVATE SDL2::SDL2)
        else()
            target_include_directories(ps3recomp_runtime PRIVATE ${SDL2_INCLUDE_DIRS})
            target_link_libraries(ps3recomp_runtime PRIVATE ${SDL2_LIBRARIES})
        endif()
        message(STATUS "  SDL2:         found (input + audio backends enabled)")
    else()
        message(FATAL_ERROR
            "SDL2 not found. It provides the cellPad and cellAudio backends on "
            "non-Windows hosts.\n"
            "  macOS:  brew install sdl2\n"
            "  Debian: apt install libsdl2-dev\n"
            "If SDL2 is installed in a non-standard prefix, pass "
            "-DCMAKE_PREFIX_PATH=<prefix>.")
    endif()

    find_package(Threads REQUIRED)
    target_link_libraries(ps3recomp_runtime PRIVATE Threads::Threads)
    if(ANDROID)
        target_link_libraries(ps3recomp_runtime PRIVATE log android dl)
    endif()
endif()

if(APPLE)
    target_link_libraries(ps3recomp_runtime PUBLIC
        "-framework Metal"
        "-framework QuartzCore"
        "-framework Foundation"
    )
    # The window toolkit: UIKit on iPhone and iPad, AppKit (and ApplicationServices) on the Mac.
    if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
        target_link_libraries(ps3recomp_runtime PUBLIC "-framework UIKit")
    else()
        target_link_libraries(ps3recomp_runtime PUBLIC "-framework AppKit" "-framework ApplicationServices")
    endif()
endif()

if(PS3RECOMP_RSX_VULKAN)
    target_include_directories(ps3recomp_runtime PRIVATE "${PS3RECOMP_VULKAN_INCLUDE_DIR}")
    if(APPLE)
        find_library(PS3RECOMP_VULKAN_LOADER NAMES vulkan vulkan.1
            HINTS "$ENV{VULKAN_SDK}" PATH_SUFFIXES lib)
        if(PS3RECOMP_VULKAN_LOADER)
            target_compile_definitions(ps3recomp_runtime PRIVATE
                PS3RECOMP_VULKAN_LOADER_PATH="${PS3RECOMP_VULKAN_LOADER}")
        endif()
    endif()
    target_compile_definitions(ps3recomp_runtime PUBLIC PS3RECOMP_RSX_VULKAN)
    target_link_libraries(ps3recomp_runtime PUBLIC ${CMAKE_DL_LIBS})
    message(STATUS "  Vulkan:       RSX backend enabled (rsx_vulkan_backend.c, headers in ${PS3RECOMP_VULKAN_INCLUDE_DIR})")
endif()

# ---------------------------------------------------------------------------
# Guest shaders: HLSL -> SPIR-V, with glslang
#   macOS: brew install glslang    Debian: apt install glslang-dev glslang-tools
# ---------------------------------------------------------------------------
# Without glslang
# libs/video/rsx_shader_spirv.cpp is a stub and the Vulkan backend stays on
# its fixed-function path.
if(PS3RECOMP_RSX_VULKAN)
    # A parent that built glslang from source (Android, Windows) provides the
    # targets; only look for an installed package otherwise.
    if(TARGET glslang::glslang AND TARGET glslang::SPIRV)
        set(glslang_FOUND TRUE)
    elseif(UNIX)
        find_package(glslang CONFIG QUIET)
    endif()
    if(glslang_FOUND AND TARGET glslang::glslang AND TARGET glslang::SPIRV)
        # Keep unchanged translations cached across builds. The per-file
        # cache header records the glslang version separately.
        set(_spirv_sources libs/video/rsx_shader_spirv.cpp libs/video/rsx_shader_spirv.h)
        set(_spirv_text "")
        foreach(f IN LISTS _spirv_sources)
            file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${f}" _h)
            string(APPEND _spirv_text "${_h}")
        endforeach()
        string(SHA256 _spirv_id "${_spirv_text}")
        string(SUBSTRING "${_spirv_id}" 0 23 _spirv_id)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_spirv_sources})
        set_source_files_properties(
            "${CMAKE_CURRENT_SOURCE_DIR}/libs/video/rsx_shader_spirv.cpp"
            PROPERTIES COMPILE_DEFINITIONS
                "PS3RECOMP_HAVE_SPIRV_TRANSLATION=1;PS3RECOMP_SPIRV_TRANSLATOR_ID=\"${_spirv_id}\"")
        target_link_libraries(ps3recomp_runtime PRIVATE glslang::glslang glslang::SPIRV)
        if(TARGET glslang::glslang-default-resource-limits)
            target_link_libraries(ps3recomp_runtime PRIVATE
                glslang::glslang-default-resource-limits)
        endif()
        set(PS3RECOMP_SPIRV_TRANSLATION ON)
        message(STATUS "  Vulkan:       guest programs available (glslang ${glslang_VERSION}); "
                       "opt in with PS3RECOMP_VK_GUEST_PROGRAMS=1")
    else()
        message(STATUS "  Vulkan:       glslang not found; guest programs unavailable")
    endif()
endif()

# ---------------------------------------------------------------------------
# Compiler flags
# ---------------------------------------------------------------------------
if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(ps3recomp_runtime PRIVATE
        -Wall -Wextra -Wno-unused-parameter
        -fno-strict-aliasing
        # No spontaneous fused multiply-add. MSVC never contracts, and x86-64
        # without -mfma has nothing to contract into, so every validated
        # result came from separate multiplies and adds; arm64 has FMA in
        # the base ISA and Clang fuses by default there. A PPC fmadd is
        # spelt as one where the lifter means one.
        -ffp-contract=off
        # clang outside MSVC mode IGNORES __declspec(thread) (just a warning)
        # and the variable becomes one process-wide global -- per-thread jump
        # buffers and contexts silently shared. Never let that build again.
        $<$<BOOL:${WIN32}>:-Werror=unknown-attributes>
        # Explicit, because the per-config defaults cannot be trusted: this
        # tree's caches carry CMAKE_C_FLAGS_RELEASE="" and CMAKE_CXX_FLAGS_RELEASE="",
        # and clang-cl with no /O flag compiles at /Od -- a "Release" runtime
        # was unoptimised without a word.
        # Every configuration but Debug, including none: a port configured
        # without CMAKE_BUILD_TYPE matched neither name and compiled the whole
        # runtime -- the FIFO walker, the draw engine, the MFC -- at -O0.
        # -O3 as the lifted code (aph): the render thread's per-draw path
        # and the SPU helpers are as hot as anything in it.
        $<$<NOT:$<CONFIG:Debug>>:-O3>
    )
    # SSE4.1 (any x86-64 since ~2008): pshufb/blendv for spu_shufb, the
    # hottest SPU op in lifted audio code. Probed rather than assumed: recent
    # Apple clang rejects the flag outright for arm64 ("unsupported option
    # '-msse4.1'"), which stops the whole runtime from building there.
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-msse4.1 PS3RECOMP_HAS_MSSE41)
    if(PS3RECOMP_HAS_MSSE41)
        # Lifted consumers compile the same static-inline SPU helpers. Export
        # the runtime's existing ISA requirement so their fast path agrees.
        target_compile_options(ps3recomp_runtime PUBLIC -msse4.1)
    endif()
    # PS3RECOMP_AVX2=ON (a game that builds its own lifted code for AVX2 + FMA
    # and checks the CPU at start): the runtime too -- the draw engine's
    # vertex and hash loops, the SPU helpers. Off by default.
    option(PS3RECOMP_AVX2 "Build the runtime for AVX2 + FMA (x86-64-v3)" OFF)
    if(PS3RECOMP_AVX2 AND PS3RECOMP_HAS_MSSE41)
        target_compile_options(ps3recomp_runtime PRIVATE -mavx2 -mfma -mbmi2)
    endif()
elseif(MSVC)
    # Real cl.exe -- clang-cl reports its id as Clang and is handled above.
    #
    # This does not currently build. The runtime and the lifted output use GCC/
    # Clang builtins that cl has no equivalent for, and the failure lands as a
    # wall of errors in whichever file the build happens to reach first rather
    # than as anything that names the cause. Say it here instead.
    message(WARNING
        "Building with cl.exe (MSVC). This is not currently supported.\n"
        "  The runtime uses __atomic_* builtins, __int128 and __builtin_bswap*, "
        "and the lifted output uses __int128 for the PPC 64x64 multiplies. "
        "cl has none of them.\n"
        "  Use clang-cl instead -- it consumes the MSVC headers and libraries, "
        "so nothing else about a Visual Studio build changes:\n"
        "    cmake -S . -B build -G Ninja "
        "-DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl\n"
        "  See docs/BUILDING.md. Porting the intrinsics to cl is a welcome "
        "contribution; nothing else stands in the way.")
    target_compile_options(ps3recomp_runtime PRIVATE
        /W3 /wd4100 /wd4244 /wd4267 /wd4996
        /Zc:__cplusplus
        /experimental:c11atomics   # Enable C11 <stdatomic.h> support
    )
    target_compile_definitions(ps3recomp_runtime PRIVATE
        _CRT_SECURE_NO_WARNINGS
    )
endif()

if(NOT MSVC AND NOT WIN32)
    # glibc hides its GNU extensions (dladdr, pthread_setname_np) from C without this.
    target_compile_definitions(ps3recomp_runtime PRIVATE _GNU_SOURCE)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(PS3RECOMP_BUILD_TESTS)
    include(CTest)
    # Tests that compile runtime sources without the Rust library reference the weak
    # ps3_host_thread_started (thread_name.h). ELF linkers resolve a missing weak symbol to
    # null; Apple's ld64 refuses it unless told it may stay undefined.
    if(APPLE)
        add_link_options("LINKER:-U,_ps3_host_thread_started")
    endif()
    # cellGcm's FIFO walker without a backend: where GET_REPORT writes for
    # each report DMA context. Links the runtime like the POSIX host below.
    if(UNIX)
        add_subdirectory(tests/gcm_reports)
        # The per-call tile and zcull log lines, gated on PS3_VERBOSE.
        add_subdirectory(tests/gcm_tile_log)
        # The same walker's JUMP decode: the old and the new form.
        add_subdirectory(tests/gcm_fifo_jump)
    endif()
    # PS3_LOG_FIRST, the saturating counter behind the "first n times" log lines.
    add_executable(test_log_first tests/test_log_first.c)
    target_include_directories(test_log_first PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    add_test(NAME log_first COMMAND test_log_first)

    if(NOT WIN32)
        # The vector single-precision ops against the exact per-lane references.
        add_executable(test_spu_float_exact
            runtime/spu/tests/test_spu_float_exact.c)
        target_include_directories(test_spu_float_exact PRIVATE include runtime/spu)
        target_compile_options(test_spu_float_exact PRIVATE -UNDEBUG)
        target_link_libraries(test_spu_float_exact PRIVATE m)
        add_test(NAME spu_float_exact COMMAND test_spu_float_exact)
        set_tests_properties(spu_float_exact PROPERTIES TIMEOUT 300)
        # The vector forms against the scalar per-lane forms, directly.
        add_executable(test_spu_float_vector_scalar
            runtime/spu/tests/test_spu_float_vector_scalar.c)
        target_include_directories(test_spu_float_vector_scalar PRIVATE include runtime/spu)
        target_compile_options(test_spu_float_vector_scalar PRIVATE -UNDEBUG)
        target_link_libraries(test_spu_float_vector_scalar PRIVATE m)
        add_test(NAME spu_float_vector_scalar COMMAND test_spu_float_vector_scalar 4)
        set_tests_properties(spu_float_vector_scalar PROPERTIES TIMEOUT 300)
        # On x86 both take the ISA the runtime and lifted code are built for, so the SSE4.1
        # vector form is the one under test; no contraction, as in the runtime.
        if(PS3RECOMP_HAS_MSSE41)
            target_compile_options(test_spu_float_exact PRIVATE -msse4.1 -ffp-contract=off)
            target_compile_options(test_spu_float_vector_scalar PRIVATE -msse4.1 -ffp-contract=off)
        endif()

        # The interpreter's op/immediate decode at the opcode-width and
        # immediate-form boundaries, against ISA-layout encodings.
        add_executable(test_spu_decode
            runtime/spu/tests/test_spu_decode.c)
        target_include_directories(test_spu_decode PRIVATE include runtime/spu)
        target_compile_options(test_spu_decode PRIVATE -UNDEBUG)
        target_link_libraries(test_spu_decode PRIVATE m)
        add_test(NAME spu_decode COMMAND test_spu_decode)
        set_tests_properties(spu_decode PROPERTIES TIMEOUT 30)

        # fi and cflts (NEON on ARM64) against their scalar references, in the
        # default FPCR and under round-toward-zero plus flush-to-zero.
        add_executable(test_spu_fi_cflts_neon
            runtime/spu/tests/test_spu_fi_cflts_neon.c)
        target_include_directories(test_spu_fi_cflts_neon PRIVATE include runtime/spu)
        target_compile_options(test_spu_fi_cflts_neon PRIVATE -UNDEBUG)
        target_link_libraries(test_spu_fi_cflts_neon PRIVATE m)
        add_test(NAME spu_fi_cflts_neon COMMAND test_spu_fi_cflts_neon)
        set_tests_properties(spu_fi_cflts_neon PROPERTIES TIMEOUT 300)

        add_executable(test_spu_lockline_wait
            runtime/spu/tests/test_spu_lockline_wait.c)
        target_include_directories(test_spu_lockline_wait PRIVATE include)
        target_compile_options(test_spu_lockline_wait PRIVATE -UNDEBUG)
        target_link_libraries(test_spu_lockline_wait PRIVATE Threads::Threads)
        add_test(NAME spu_lockline_wait COMMAND test_spu_lockline_wait)
        set_tests_properties(spu_lockline_wait PROPERTIES TIMEOUT 15)

        add_executable(test_spu_lockline_unregister
            runtime/spu/tests/test_spu_lockline_unregister.c)
        target_include_directories(test_spu_lockline_unregister PRIVATE include)
        target_compile_options(test_spu_lockline_unregister PRIVATE -UNDEBUG)
        target_link_libraries(test_spu_lockline_unregister PRIVATE Threads::Threads)
        add_test(NAME spu_lockline_unregister COMMAND test_spu_lockline_unregister)
        set_tests_properties(spu_lockline_unregister PROPERTIES TIMEOUT 60)

    endif()
    # vmx_fmaf (fused multiply-add without a libm call per lane) against fmaf.
    # Without -mfma it takes the double-rounding path; with it, the builtin.
    add_executable(test_vmx_fmaf tests/test_vmx_fmaf.c)
    target_compile_options(test_vmx_fmaf PRIVATE -UNDEBUG)
    if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(test_vmx_fmaf PRIVATE -mno-fma)
    endif()
    if(NOT WIN32)
        target_link_libraries(test_vmx_fmaf PRIVATE m)
    endif()
    add_test(NAME vmx_fmaf COMMAND test_vmx_fmaf)
    set_tests_properties(vmx_fmaf PROPERTIES TIMEOUT 120)


    # The standalone fixtures that need the Rust runtime or a lifter (spinlock word width,
    # SPU FNMS, the loader and memory-domain checks, and the rest of the former tools/test_*.py drivers) are crates/ctests: cargo test -p perihelion-ctests.
endif()

# ---------------------------------------------------------------------------
# Shader translation tests
# ---------------------------------------------------------------------------
if(UNIX AND NOT ANDROID)
    # The HLSL -> SPIR-V translation cache, memory and disk. Needs glslang
    # only, no GPU.
    if(PS3RECOMP_SPIRV_TRANSLATION)
        add_executable(test_shader_spirv
            libs/video/tests/test_shader_spirv.c
            libs/video/rsx_shader_spirv.cpp
        )
        target_include_directories(test_shader_spirv PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/libs/video"
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
        )
        target_link_libraries(test_shader_spirv PRIVATE glslang::glslang glslang::SPIRV)
        if(TARGET glslang::glslang-default-resource-limits)
            target_link_libraries(test_shader_spirv PRIVATE
                glslang::glslang-default-resource-limits)
        endif()
        set_target_properties(test_shader_spirv PROPERTIES LINKER_LANGUAGE CXX)
    endif()
endif()

# ---------------------------------------------------------------------------
# ps3-tools (Perihelion crates/compiler): the generators a build runs. A parent
# may pass a prebuilt one in PS3RECOMP_TOOLS (a player's build kit does);
# otherwise cargo builds it for the host, into the Rust runtime's target dir.
# ps3recomp_gen_hle_nids(OUT) generates the HLE NID -> handler table of every
# C library in libs/ (ppu_hle_register_all), for this tree or a parent's game.
# ---------------------------------------------------------------------------
set(PS3RECOMP_TOOLS "" CACHE FILEPATH
    "Prebuilt ps3-tools executable; empty builds it from crates/compiler with cargo")
set(PS3RECOMP_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE INTERNAL "")
if(PS3RECOMP_TOOLS)
    set(PS3RECOMP_TOOLS_EXE "${PS3RECOMP_TOOLS}" CACHE INTERNAL "")
    add_custom_target(ps3recomp_tools)
else()
    find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin" "$ENV{USERPROFILE}/.cargo/bin")
    get_filename_component(_pt_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
    if(CARGO_EXECUTABLE AND EXISTS "${_pt_root}/crates/compiler/Cargo.toml")
        set(_pt_dir "${CMAKE_CURRENT_BINARY_DIR}/perihelion-ffi")
        set(PS3RECOMP_TOOLS_EXE "${_pt_dir}/release/ps3-tools${CMAKE_HOST_EXECUTABLE_SUFFIX}"
            CACHE INTERNAL "")
        # Cargo decides what is out of date (a no-op when nothing changed).
        add_custom_target(ps3recomp_tools
            COMMAND "${CARGO_EXECUTABLE}" build --release --locked --quiet
                    -p perihelion-compiler --bin ps3-tools
                    --manifest-path "${_pt_root}/Cargo.toml" --target-dir "${_pt_dir}"
            BYPRODUCTS "${PS3RECOMP_TOOLS_EXE}"
            WORKING_DIRECTORY "${_pt_root}"
            COMMENT "Building ps3-tools"
            VERBATIM)
    else()
        set(PS3RECOMP_TOOLS_EXE "" CACHE INTERNAL "")
        message(STATUS "  ps3-tools:    no cargo and no PS3RECOMP_TOOLS; generated sources unavailable")
    endif()
endif()

function(ps3recomp_gen_hle_nids out)
    if(NOT PS3RECOMP_TOOLS_EXE)
        message(FATAL_ERROR "ps3recomp_gen_hle_nids needs ps3-tools: install cargo or set PS3RECOMP_TOOLS")
    endif()
    file(GLOB_RECURSE _nid_srcs CONFIGURE_DEPENDS "${PS3RECOMP_SOURCE_DIR}/libs/*.c")
    add_custom_command(
        OUTPUT "${out}"
        COMMAND "${PS3RECOMP_TOOLS_EXE}" gen-hle-nids --root "${PS3RECOMP_SOURCE_DIR}"
                --all --out "${out}"
        DEPENDS ps3recomp_tools "${PS3RECOMP_TOOLS_EXE}" ${_nid_srcs}
        COMMENT "Generating the HLE NID -> handler table"
        VERBATIM)
endfunction()

# ---------------------------------------------------------------------------
# rsx-gpu-replay: the GPU replay bench (Perihelion crates/gpu-replay). Its Rust static
# library brings main() and vm_base and stands in for crates/ffi; host_stubs.c covers the
# PPU loader symbols the HLE modules reference.
# ---------------------------------------------------------------------------
if(PS3RECOMP_GPU_REPLAY)
    if(NOT PS3RECOMP_RSX_VULKAN OR PS3RECOMP_RUST_LIB)
        message(FATAL_ERROR "PS3RECOMP_GPU_REPLAY needs PS3RECOMP_RSX_VULKAN and the built-in Rust runtime")
    endif()
    add_executable(rsx-gpu-replay runtime/host/host_stubs.c)
    # zlib: the runtime's archive readers, which a game binary otherwise links.
    target_link_libraries(rsx-gpu-replay PRIVATE ps3recomp_runtime z)
    set_target_properties(rsx-gpu-replay PROPERTIES LINKER_LANGUAGE CXX)
endif()

# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------
install(TARGETS ps3recomp_runtime
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
)

install(DIRECTORY include/ps3emu
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
message(STATUS "")
message(STATUS "ps3recomp runtime v${PROJECT_VERSION}")
message(STATUS "  C compiler:   ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}")
message(STATUS "  C++ compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  Build type:   ${CMAKE_BUILD_TYPE}")
message(STATUS "")
