#pragma once
// [mac] Included first in every translation unit of the macOS build (Intel Mac + NVIDIA card through the macuda
// shim, tools/macuda/): the Linux calls QEngine makes, mapped to macOS or made harmless. Like src/compat/win, nothing
// here changes the Linux build.
#ifdef __APPLE__
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>
#include <crt_externs.h>
#include <mach/mach.h>

// fopencookie (qe_log's async sink) through funopen
typedef ssize_t cookie_read_function_t(void*, char*, size_t);
typedef ssize_t cookie_write_function_t(void*, const char*, size_t);
typedef int cookie_seek_function_t(void*, off_t*, int);
typedef int cookie_close_function_t(void*);
typedef struct {
    cookie_read_function_t* read;
    cookie_write_function_t* write;
    cookie_seek_function_t* seek;
    cookie_close_function_t* close;
} cookie_io_functions_t;
typedef struct { void* c; cookie_io_functions_t io; } qe_mac_cookie_t;
static int qe_mac_cookie_rd(void* p, char* b, int n) {
    qe_mac_cookie_t* k = (qe_mac_cookie_t*)p;
    return k->io.read ? (int)k->io.read(k->c, b, (size_t)n) : -1;
}
static int qe_mac_cookie_wr(void* p, const char* b, int n) {
    qe_mac_cookie_t* k = (qe_mac_cookie_t*)p;
    return k->io.write ? (int)k->io.write(k->c, b, (size_t)n) : -1;
}
static int qe_mac_cookie_cl(void* p) {
    qe_mac_cookie_t* k = (qe_mac_cookie_t*)p;
    const int r = k->io.close ? k->io.close(k->c) : 0;
    free(k);
    return r;
}
static inline FILE* fopencookie(void* c, const char* mode, cookie_io_functions_t io) {
    qe_mac_cookie_t* k = (qe_mac_cookie_t*)malloc(sizeof *k);
    if (!k) return NULL;
    k->c = c;
    k->io = io;
    FILE* f = funopen(k, strchr(mode, 'r') ? qe_mac_cookie_rd : NULL, strchr(mode, 'w') || strchr(mode, 'a') ? qe_mac_cookie_wr : NULL,
                      NULL, qe_mac_cookie_cl);
    if (!f) free(k);
    return f;
}

// files: no O_DIRECT (F_NOCACHE would be the macOS way; plain buffered I/O is fine), no fadvise, no transparent
// huge pages, no memfd seals (the shared n-gram table path then falls back to its own copy), no AT_EMPTY_PATH
#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE MADV_NORMAL
#endif
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
static inline int posix_fadvise(int, off_t, off_t, int) { return 0; }
#define F_GET_SEALS (-1034)
#define F_ADD_SEALS (-1033)
#define F_SEAL_SEAL 1
#define F_SEAL_SHRINK 2
#define F_SEAL_GROW 4
#define F_SEAL_WRITE 8
#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif
static inline int fdatasync(int fd) { return fsync(fd); }
#ifdef __cplusplus
static inline int mincore(void* a, size_t n, unsigned char* v) { return ::mincore(a, n, (char*)v); }
#endif

// processes and threads
#define environ (*_NSGetEnviron())
static inline pid_t qe_mac_gettid(void) {
    uint64_t t = 0;
    pthread_threadid_np(NULL, &t);
    return (pid_t)t;
}
#define gettid qe_mac_gettid
static inline int pipe2(int fds[2], int flags) {
    if (pipe(fds) != 0) return -1;
    for (int i = 0; i < 2; i++) {
        if (flags & O_CLOEXEC) fcntl(fds[i], F_SETFD, FD_CLOEXEC);
        if (flags & O_NONBLOCK) fcntl(fds[i], F_SETFL, fcntl(fds[i], F_GETFL) | O_NONBLOCK);
    }
    return 0;
}

// /proc/meminfo's keys (kB), from the Mach VM statistics: MemTotal, MemFree, MemAvailable (free + inactive +
// purgeable + speculative, what macOS can hand out without paging), Cached (file-backed pages), SwapFree
static inline unsigned long long qe_mac_meminfo_kb(const char* key) {
    if (!strcmp(key, "MemTotal")) {
        uint64_t b = 0;
        size_t l = sizeof b;
        return sysctlbyname("hw.memsize", &b, &l, NULL, 0) == 0 ? b >> 10 : 0;
    }
    if (!strcmp(key, "SwapFree")) {
        struct xsw_usage s;
        size_t l = sizeof s;
        return sysctlbyname("vm.swapusage", &s, &l, NULL, 0) == 0 ? s.xsu_avail >> 10 : 0;
    }
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) != KERN_SUCCESS) return 0;
    const unsigned long long pg = (unsigned long long)vm_page_size >> 10;
    if (!strcmp(key, "MemFree")) return (unsigned long long)v.free_count * pg;
    if (!strcmp(key, "MemAvailable"))
        return ((unsigned long long)v.free_count + v.inactive_count + v.purgeable_count + v.speculative_count) * pg;
    if (!strcmp(key, "Cached")) return (unsigned long long)v.external_page_count * pg;
    return 0;
}
#endif  // __APPLE__
