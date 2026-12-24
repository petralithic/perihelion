/* Standalone cache publication regression tests; no Vulkan device required.
 * Compile with SDL2 and run with a disposable cache path as argv[1].
 * Inject open/write/flush/close/replace failures around real stdio files.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

static int fail_open, fail_write, fail_flush, fail_close, fail_replace;
static int close_calls, failures;

static FILE* test_open(const char* path, const char* mode)
{
    return fail_open ? NULL : fopen(path, mode);
}

static size_t test_write(const void* data, size_t size, size_t count, FILE* f)
{
    return fwrite(data, size, fail_write && count ? count - 1 : count, f);
}

static int test_flush(FILE* f)
{
    const int result = fflush(f);
    return fail_flush ? EOF : result;
}

static int test_close(FILE* f)
{
    const int result = fclose(f);
    close_calls++;
    return fail_close ? EOF : result;
}

#ifdef _WIN32
static BOOL test_replace(const char* tmp, const char* path, DWORD flags)
{
    return fail_replace ? FALSE : MoveFileExA(tmp, path, flags);
}
#define MoveFileExA test_replace
#else
static int test_replace(const char* tmp, const char* path)
{
    return fail_replace ? -1 : rename(tmp, path);
}
#define rename test_replace
#endif
#define fopen test_open
#define fflush test_flush
#define fclose test_close
#include "rsx_vk_cache_file.h"
#undef fopen
#undef fflush
#undef fclose
#ifdef _WIN32
#undef MoveFileExA
#else
#undef rename
#endif

#define CHECK(condition) do { if (!(condition)) { \
    fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); failures++; \
} } while (0)

static void expect_contents(const char* path, const char* expected)
{
    char contents[32] = {0};
    FILE* f = fopen(path, "rb");
    CHECK(f != NULL);
    if (!f) return;
    const size_t n = fread(contents, 1, sizeof contents, f);
    CHECK(n == strlen(expected));
    CHECK(n == strlen(expected) && memcmp(contents, expected, n) == 0);
    CHECK(fclose(f) == 0);
}

static void expect_absent(const char* path)
{
    FILE* f = fopen(path, "rb");
    CHECK(f == NULL);
    if (f) fclose(f);
}

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    const char* path = argv[1];
    FILE* initial = fopen(path, "wb");
    if (!initial) return 2;
    CHECK(fwrite("old", 1, 3, initial) == 3);
    CHECK(fclose(initial) == 0);

    char tmp[1100];
    fail_open = 1;
    CHECK(vk_open_cache_tmp(path, tmp, sizeof tmp) == NULL);
    fail_open = 0;
    expect_contents(path, "old");
    expect_absent(tmp);
    /* Truncation must not open a different (truncated) pathname. */
    CHECK(vk_open_cache_tmp(path, tmp, 1) == NULL);
    expect_contents(path, "old");

    for (int stage = 0; stage < 4; stage++) {
        FILE* f = vk_open_cache_tmp(path, tmp, sizeof tmp);
        CHECK(f != NULL);
        if (!f) break;
        fail_write = stage == 0;
        fail_flush = stage == 1;
        fail_close = stage == 2;
        fail_replace = stage == 3;
        close_calls = 0;
        const int written = test_write("new", 1, 3, f) == 3;
        CHECK(vk_finish_cache_write(f, written, tmp, path) == -1);
        CHECK(close_calls == 1);  /* even after a short write or flush error */
        fail_write = fail_flush = fail_close = fail_replace = 0;
        expect_contents(path, "old");
        expect_absent(tmp);
    }

    /* Two outstanding writes have distinct names; failing one keeps the other. */
    char first[1100], second[1100];
    FILE* a = vk_open_cache_tmp(path, first, sizeof first);
    FILE* b = vk_open_cache_tmp(path, second, sizeof second);
    CHECK(a != NULL && b != NULL);
    if (a && b) {
        CHECK(strcmp(first, second) != 0);
        CHECK(fwrite("bad", 1, 3, a) == 3);
        CHECK(fwrite("new", 1, 3, b) == 3);
        CHECK(vk_finish_cache_write(a, 0, first, path) == -1);
        expect_absent(first);
        CHECK(vk_finish_cache_write(b, 1, second, path) == 0);
        expect_absent(second);
        expect_contents(path, "new");
    } else {
        if (a) vk_finish_cache_write(a, 0, first, path);
        if (b) vk_finish_cache_write(b, 0, second, path);
    }
    CHECK(remove(path) == 0);
    return failures ? 1 : 0;
}
