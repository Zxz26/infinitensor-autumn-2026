#include <mcr/mc_runtime.h>
#include "add_image.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(mcError_t status, const char* call) {
    if (status != mcSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, mcGetErrorString(status));
        std::exit(1);
    }
}
#define MC(call) check((call), #call)

static uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
static float widen(uint16_t u) {
    uint32_t bits = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

int main() {
    MC(mcSetDevice(0));
    mcStream_t stream;
    MC(mcStreamCreate(&stream));
    void *x, *y, *out, *global_scratch=nullptr, *profile_scratch=nullptr;
    const size_t bytes = elements * sizeof(uint16_t);
    MC(mcMalloc(&x, bytes));
    MC(mcMalloc(&y, bytes));
    MC(mcMalloc(&out, bytes));
    std::vector<uint16_t> a(elements), b(elements), actual(elements);
    for (int i=0; i<elements; ++i) {
        a[i]=bf16(((i*11)%173-86)*0.0313f);
        b[i]=bf16(((i*19)%107-53)*0.0079f);
    }
    MC(mcMemcpy(x,a.data(),bytes,mcMemcpyHostToDevice));
    MC(mcMemcpy(y,b.data(),bytes,mcMemcpyHostToDevice));
    MC(mcMemset(out,0xff,bytes));
    mcModule_t module;
    mcFunction_t fn;
    MC(mcModuleLoadData(&module,image));
    MC(mcModuleGetFunction(&fn,module,entry));
    void* args[]={&x,&y,&out,&global_scratch,&profile_scratch};
    mcEvent_t begin,end;
    MC(mcEventCreate(&begin));
    MC(mcEventCreate(&end));
    std::vector<double> host_us, gpu_us;
    for (int i=0; i<36; ++i) {
        MC(mcEventRecord(begin,stream));
        auto start=std::chrono::steady_clock::now();
        MC(mcModuleLaunchKernel(fn,(elements+tile-1)/tile,1,1,threads,1,1,
                                shared_bytes,stream,args,nullptr));
        auto stop=std::chrono::steady_clock::now();
        MC(mcEventRecord(end,stream));
        MC(mcEventSynchronize(end));
        float ms;
        MC(mcEventElapsedTime(&ms,begin,end));
        if (i>=5) {
            host_us.push_back(std::chrono::duration<double,std::micro>(stop-start).count());
            gpu_us.push_back(ms*1000);
        }
    }
    MC(mcMemcpy(actual.data(),out,bytes,mcMemcpyDeviceToHost));
    int matches=0;
    for (int i=0; i<elements; ++i)
        matches += actual[i]==bf16(widen(a[i])+widen(b[i]));
    std::sort(host_us.begin(),host_us.end());
    std::sort(gpu_us.begin(),gpu_us.end());
    std::printf("{\"matched\":%d,\"elements\":%d,\"warmup\":5,\"repeats\":31,"
                "\"enqueue_median_us\":%.6f,\"event_median_us\":%.6f}\n",
                matches,elements,host_us[15],gpu_us[15]);
    MC(mcEventDestroy(end));
    MC(mcEventDestroy(begin));
    MC(mcModuleUnload(module));
    MC(mcFree(x)); MC(mcFree(y)); MC(mcFree(out)); MC(mcStreamDestroy(stream));
    return matches==elements ? 0 : 1;
}
