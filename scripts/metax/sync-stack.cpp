// Build this diagnostic only for the instrumented benchmark process.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <execinfo.h>
#include <mc_runtime_api.h>
#include <unistd.h>

static std::atomic<int> active{0}, calls{0};

extern "C" int metax_probe_region(int enable) {
    if (enable) calls.store(0);
    active.store(enable);
    return calls.load();
}

extern "C" mcError_t mcStreamSynchronize(mcStream_t stream) {
    using Sync = decltype(&mcStreamSynchronize);
    static auto original = reinterpret_cast<Sync>(dlsym(RTLD_NEXT, "mcStreamSynchronize"));
    if (!original) {
        std::fputs("sync-stack: missing MACA runtime symbol\n", stderr);
        std::abort();
    }
    if (active.load()) {
        void *frames[128];
        int n = backtrace(frames, 128);
        std::fprintf(stderr, "SYNC_STACK %d %d\n", ++calls, n);
        backtrace_symbols_fd(frames, n, STDERR_FILENO);
        std::fputs("END_SYNC_STACK\n", stderr);
    }
    return original(stream);
}
