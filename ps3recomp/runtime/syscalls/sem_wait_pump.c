/* The GCM pump a semaphore wait joins on Windows (crates/runtime src/lv2/semaphore.rs).
 *
 * libs/video/cellGcmSys.c defines ppu_gcm_wait_pump: an event that fires when a
 * flip or user event is pending, and the pump that delivers it. A build without
 * GCM (the sync tests) resolves the name to the absent version below instead.
 * Kept in C for /alternatename, which has no Rust equivalent. */
#ifdef _WIN32
void* ppu_gcm_wait_pump(void (**pump)(void));
void* ppu_gcm_wait_pump_absent(void (**pump)(void)) { *pump = 0; return 0; }
#pragma comment(linker, "/alternatename:ppu_gcm_wait_pump=ppu_gcm_wait_pump_absent")

void* ph_sem_wait_pump(void (**pump)(void)) { return ppu_gcm_wait_pump(pump); }
#endif
