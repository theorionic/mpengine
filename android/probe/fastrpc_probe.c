// Can this process open a FastRPC session on the cDSP (what Hexagon SDK code needs)?
// Declares the few libcdsprpc entry points itself, so no SDK is needed to build it.
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <fcntl.h>
#include <errno.h>
#include <string.h>
#include <unistd.h>

typedef uint64_t remote_handle64;
struct unsigned_module { int domain; int enable; };
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define CDSP_DOMAIN_ID 3

int main(void) {
    int fd = open("/dev/adsprpc-smd", O_RDONLY | O_NONBLOCK);
    printf("open /dev/adsprpc-smd read-only: %s\n", fd >= 0 ? "ok" : strerror(errno));
    if (fd >= 0) close(fd);
    void *h = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!h) { printf("dlopen libcdsprpc.so: %s\n", dlerror()); return 1; }
    int (*ctl)(uint32_t, void *, uint32_t) = dlsym(h, "remote_session_control");
    int (*open64)(const char *, remote_handle64 *) = dlsym(h, "remote_handle64_open");
    printf("symbols: remote_session_control %p, remote_handle64_open %p\n", (void *)ctl, (void *)open64);
    if (ctl) {
        struct unsigned_module u = { CDSP_DOMAIN_ID, 1 };
        printf("request unsigned PD on cDSP: 0x%x\n", ctl(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u));
    }
    if (open64) {
        remote_handle64 rh = 0;
        // a module that does not exist: the error says how far the session got
        int r = open64("file:///libmpe_nonexistent_skel.so?mpe_skel_handle_invoke&_modver=1.0&_dom=cdsp", &rh);
        printf("remote_handle64_open (missing module): 0x%x\n", (unsigned)r);
    }
    return 0;
}
