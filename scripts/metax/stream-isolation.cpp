// Check whether draining one InfiniLM Runtime also waits on another worker.
#include "runtime/runtime.hpp"
#include <mcr/mc_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>
#include <thread>

using Clock=std::chrono::steady_clock;
using namespace infinilm::runtime;
static void check(mcError_t status) {
    if (status!=mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}
static void hold(void *ready) {
    static_cast<std::atomic<bool>*>(ready)->store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(180));
}
extern "C" int probe() {
    try {
        std::atomic<bool> active{false};
        auto second=Runtime::create(Device{Device::Type::kMetax,0});
        auto first=std::async(std::launch::async,[&] {
            auto r=Runtime::create(Device{Device::Type::kMetax,0});
            check(mcLaunchHostFunc(static_cast<mcStream_t>(r->stream()),hold,&active));
            r->syncStream();
        });
        auto limit=Clock::now()+std::chrono::seconds(3);
        while (!active.load() && Clock::now()<limit) std::this_thread::yield();
        if (!active.load()) { first.get(); throw std::runtime_error("callback did not run"); }
        auto start=Clock::now();
        second->syncStream();
        auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        first.get();
        std::printf("{\"stream_null\":%s,\"other_worker_hold_ms\":180,\"independent_drain_ms\":%.4f}\n",
            second->stream()==nullptr?"true":"false",ms);
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
}
