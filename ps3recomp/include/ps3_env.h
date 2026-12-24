/*
 * The environment as the runtime reads it (crates/runtime/src/env.rs): each variable looked up
 * in the OS once, then answered from a lock-free table. Force-included into every runtime
 * source (CMakeLists.txt), so `getenv` there is `ps3_getenv`.
 *
 * Change a variable after start with ps3_setenv / ps3_unsetenv: they change what the runtime
 * reads and leave the OS environment alone, so no thread walks an environment being rewritten.
 * A plain setenv still works before the runtime first reads that name (startup, before the
 * game's threads), and `(setenv)(...)` is how to reach the C library's on purpose (a variable
 * another library reads, such as MoltenVK's).
 */
#ifndef PS3_ENV_H
#define PS3_ENV_H

/* C: no system header here, so a source's own feature macros (_XOPEN_SOURCE, _GNU_SOURCE) still
 * come first; a later <stdlib.h> declares `char* getenv(const char*)`, which the macro makes a
 * second, identical declaration of ps3_getenv. C++: <cstdlib> first, so its `using ::getenv;`
 * and noexcept declaration are left alone. */
#ifdef __cplusplus
#include <cstdlib>
extern "C" {
#endif

char* ps3_getenv(const char* name);
int   ps3_setenv(const char* name, const char* value, int overwrite);
int   ps3_unsetenv(const char* name);

#ifdef __cplusplus
}
#endif

#ifndef PS3_ENV_NO_MACRO
#define getenv(name) ps3_getenv(name)
#endif

#endif /* PS3_ENV_H */
