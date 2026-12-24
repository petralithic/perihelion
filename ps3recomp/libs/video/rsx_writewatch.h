/*
 * rsx_writewatch -- which pages of guest memory were written, and when.
 *
 * The draw engine keeps converted geometry and decoded textures and has to
 * notice when the guest rewrites them. Hashing every cached byte on every use
 * was the largest single cost of a draw (Zolar Forest: ~20 MB of textures a
 * frame plus every draw's vertices). On Windows the guest's address space is
 * reserved with MEM_WRITE_WATCH, so the OS tracks every write to it -- by the
 * PPU, SPU DMA, file reads, anything -- and this hands that out as epochs:
 *
 *   rsx_ww_poll()   once per FIFO pass, after `put` is read: every page written
 *                   since the last poll gets the new epoch. The guest writes
 *                   a draw's data before it moves put, so a draw's data is
 *                   always stamped before the draw is processed.
 *   rsx_ww_poll_heap()
 *                   the same for the title's heap range only (0x20000000), at
 *                   a FIFO semaphore ACQUIRE: SPU jobs fill vertex data there
 *                   after the commands are queued and release the label, with
 *                   no move of put. A third of the cost of a full poll.
 *   rsx_ww_written_since(p, n, e)
 *                   was any page of [p, p+n) stamped after epoch e? A reader
 *                   that validated its copy during epoch e asks this; a write
 *                   that raced the validation lands in e+1 and is caught.
 *   rsx_ww_self_begin(p, n) / rsx_ww_self_end(p, n)
 *                   around the engine's own writes into guest memory (a GPU
 *                   target read back into it): they are not the guest's, and
 *                   must not mark the other targets on the same pages as
 *                   rewritten by the game (rsx_ww_guest_written_since).
 *
 * Off Windows the same watch is made from page protection (perihelion-runtime
 * rsx::writewatch): the caches' pages are read-only, a store faults once and is
 * recorded, and the poll closes the page again.
 *
 * Off (rsx_ww_on() == 0) when the reservation has no write watch or with
 * APH_NO_WRITE_WATCH=1 (or RSX_WRITE_WATCH=0): callers then hash. Off
 * Windows and Apple hosts it is also off unless RSX_WRITE_WATCH=1 (see
 * rsx::writewatch for why).
 */
#ifndef PS3RECOMP_RSX_WRITEWATCH_H
#define PS3RECOMP_RSX_WRITEWATCH_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

int          rsx_ww_on(void);
void         rsx_ww_poll(void);
void         rsx_ww_poll_heap(void);
unsigned int rsx_ww_epoch(void);
int          rsx_ww_written_since(const void* host, unsigned int len, unsigned int epoch);
int          rsx_ww_guest_written_since(const void* host, unsigned int len, unsigned int epoch);
int          rsx_ww_watched(const void* host, unsigned int len);
void         rsx_ww_self_begin(const void* host, unsigned int len);
void         rsx_ww_self_end(const void* host, unsigned int len);
/* The watch's granularity: 4 KB on Windows, the host page off it (16 KB on Apple arm64). */
unsigned int rsx_ww_page_size(void);
/* Before the kernel writes into guest memory (a file read into a guest buffer): off Windows
 * the watch's pages are read-only, which a read() fails with EFAULT instead of faulting, so
 * the range is opened (and recorded as written) first. Any thread; nothing when off. */
void         rsx_ww_host_write(const void* host, size_t len);
/* The same for a write that takes time (a read() into the range, a protection change):
 * off Windows the pages stay open from _begin to the matching _end, so the walker cannot
 * make one read-only again halfway (the read then failed with EFAULT). Brackets may overlap. */
void         rsx_ww_host_write_begin(const void* host, size_t len);
void         rsx_ww_host_write_end(const void* host, size_t len);
/* fread into guest memory inside that bracket. */
size_t       rsx_ww_fread(void* buf, size_t size, size_t n, FILE* f);

#ifdef __cplusplus
}
#endif
#endif
