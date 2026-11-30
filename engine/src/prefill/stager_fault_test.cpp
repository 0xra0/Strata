// Exercise the production Stager with a deterministic fake CUDA event/stream
// runtime. No model, GPU, pinned-memory allocation or filesystem data is used.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorUnknown = 999;
constexpr unsigned cudaHostAllocDefault = 0, cudaEventDisableTiming = 1, cudaEventBlockingSync = 2;
struct FakeCopy { uint8_t* dst; const uint8_t* src; size_t bytes; uint64_t seq; };
struct FakeStream {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<FakeCopy> copies;
    uint64_t submitted = 0;
    bool hold = false, entered = false;
    int drains = 0;
};
struct FakeEvent {
    FakeStream* stream = nullptr;
    uint64_t through = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool hold_error = false, entered = false, release_error = false;
};
using cudaStream_t = FakeStream*;
using cudaEvent_t = FakeEvent*;
static std::atomic<bool> fail_record{false}, fail_drain{false}, forbid_runtime_free{false};
static bool sleeping = false;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

static void drain_through(FakeStream* s, uint64_t seq) {
    if (!s) return;
    std::lock_guard<std::mutex> lk(s->mu);
    while (!s->copies.empty() && s->copies.front().seq <= seq) {
        auto c = s->copies.front(); s->copies.pop_front();
        std::memcpy(c.dst, c.src, c.bytes);
    }
}
static void enqueue_copy(FakeStream& s, uint8_t* dst, const uint8_t* src, size_t n) {
    std::lock_guard<std::mutex> lk(s.mu);
    s.copies.push_back({dst, src, n, ++s.submitted});
}
static cudaError_t cudaStreamSynchronize(FakeStream* s) {
    {
        std::unique_lock<std::mutex> lk(s->mu);
        ++s->drains; s->entered = true; s->cv.notify_all();
        s->cv.wait(lk, [&] { return !s->hold; });
    }
    if (fail_drain.exchange(false)) return cudaErrorUnknown; // The DMA is still pending.
    drain_through(s, UINT64_MAX);
    return cudaSuccess;
}
static cudaError_t cudaEventRecord(FakeEvent* e, FakeStream* s) {
    if (fail_record.exchange(false)) return cudaErrorUnknown;
    std::lock_guard<std::mutex> lk(s->mu);
    e->stream = s; e->through = s->submitted;
    return cudaSuccess;
}
static cudaError_t cudaEventSynchronize(FakeEvent* e) {
    {
        std::unique_lock<std::mutex> lk(e->mu);
        if (e->hold_error) {
            e->entered = true; e->cv.notify_all();
            e->cv.wait(lk, [&] { return e->release_error; });
            e->hold_error = false;
            return cudaErrorUnknown;
        }
    }
    drain_through(e->stream, e->through);
    return cudaSuccess;
}
static cudaError_t cudaHostAlloc(void** p, size_t n, unsigned) { *p = std::malloc(n); return *p ? 0 : 2; }
static cudaError_t cudaFreeHost(void* p) { if (forbid_runtime_free.load()) std::_Exit(83); std::free(p); return 0; }
static cudaError_t cudaEventCreateWithFlags(FakeEvent** e, unsigned) { *e = new FakeEvent; return 0; }
static cudaError_t cudaEventDestroy(FakeEvent* e) { if (forbid_runtime_free.load()) std::_Exit(84); delete e; return 0; }
static cudaError_t cudaGetLastError() { return 0; }
static const char* cudaGetErrorString(cudaError_t) { return "injected event error"; }
static cudaError_t cudaGetDevice(int* d) { *d = 0; return 0; }
static cudaError_t cudaSetDevice(int) { return 0; }
static bool force_pageable() { return false; }
static bool stager_sleep() { return sleeping; }
namespace strata::platform { static void name_this_thread(const char*) {} }
namespace strata::aux_cpus { static void note_owned_thread() {} static void pin_current_thread() {} }
namespace core {
struct ExpertSource {
    bool copy_blobs(const int32_t*, const int32_t*, uint8_t**, size_t) { return false; }
};
}
#if defined(__cpp_lib_atomic_wait)
#define STRATA_ATOMIC_WAIT 1
#endif
#include "stager.inc"

static void record_failure_reuse(int nthreads, bool empty_between = false) {
    FakeStream stream;
    Stager st;
    CHECK(st.init(32, nthreads));
    std::vector<uint8_t> a(32, 0x19), b(32, 0xe7), out(32, 0);
    st.start({{a.data(), a.size(), nullptr, 7, 11}});
    const auto* staged = st.wait(0);
    CHECK(staged != nullptr);
    enqueue_copy(stream, out.data(), staged, out.size());
    {
        std::lock_guard<std::mutex> lk(stream.mu);
        stream.hold = true;
    }
    fail_record = true;
    bool issue_ok = true;
    std::thread issuer([&] { issue_ok = st.issued_one(0, &stream); });
    {
        std::unique_lock<std::mutex> lk(stream.mu);
        const bool entered = stream.cv.wait_for(lk, std::chrono::seconds(3), [&] { return stream.entered; });
        CHECK(entered);
        // This assertion detects moving wakeup above the stream drain.
        CHECK(st.issued.load(std::memory_order_acquire) == 0);
        CHECK(st.failed.load(std::memory_order_acquire));
        // Metadata is visible as soon as failure is published, before issuer join.
        CHECK(st.fail_cuda_err.load() == cudaErrorUnknown);
        CHECK(st.fail_layer.load() == 7 && st.fail_expert.load() == 11);
        CHECK(!st.publish_failure(0, 99, 101)); // Later errors preserve the first.
        CHECK(st.fail_cuda_err.load() == cudaErrorUnknown);
        CHECK(st.fail_layer.load() == 7 && st.fail_expert.load() == 11);
        CHECK(!stream.copies.empty());
        stream.hold = false;
        stream.cv.notify_all();
    }
    issuer.join();
    CHECK(!issue_ok);
    CHECK(!st.finish_ok());
    CHECK(stream.drains == 1);
    CHECK(out == a);
    CHECK(st.wait(0) == nullptr);
    if (empty_between) {
        CHECK(!st.finish_ok()); // Failure remains sticky within this generation.
        st.start({});
        CHECK(st.jobs.empty());
        CHECK(!st.failed.load(std::memory_order_acquire));
        CHECK(st.fail_cuda_err.load() == 0);
        CHECK(st.fail_layer.load() == -1 && st.fail_expert.load() == -1);
        CHECK(st.finish_ok());
    }
    // The same pinned slot is overwritten on the next generation. A stale
    // pre-failure event cannot let an old DMA consume b instead of a.
    st.start({{b.data(), b.size()}});
    CHECK(st.wait(0) != nullptr);
    CHECK(out == a);
    enqueue_copy(stream, out.data(), st.wait(0), out.size());
    CHECK(st.issued_one(0, &stream));
    CHECK(st.finish_ok());
    CHECK(cudaStreamSynchronize(&stream) == cudaSuccess);
    CHECK(out == b);
}

static void trailing_failure_reuse(int nthreads, bool empty_between = false) {
    FakeStream stream;
    Stager st;
    CHECK(st.init(32, nthreads));
    std::vector<uint8_t> a(32, 0x31), b(32, 0xd2), out(32, 0);
    FakeEvent* trailing = st.dma_done[1];
    trailing->hold_error = true;
    st.start({{a.data(), a.size()}, {b.data(), b.size()}});
    CHECK(st.wait(0) != nullptr);
    enqueue_copy(stream, out.data(), st.wait(0), out.size());
    CHECK(st.issued_one(0, &stream));
    {
        std::unique_lock<std::mutex> lk(trailing->mu);
        CHECK(trailing->cv.wait_for(lk, std::chrono::seconds(3), [&] { return trailing->entered; }));
    }
    st.skip(1); // Already claimed; fails after the final routed job's wait.
    CHECK(!st.failed.load(std::memory_order_acquire));
    bool finished_ok = true;
    std::atomic<bool> finished{false};
    std::thread finisher([&] { finished_ok = st.finish_ok(); finished = true; });
    CHECK(!finished.load());
    {
        std::lock_guard<std::mutex> lk(trailing->mu);
        trailing->release_error = true;
        trailing->cv.notify_all();
    }
    finisher.join();
    CHECK(!finished_ok);
    CHECK(st.failed.load());
    CHECK(st.error_msg().find("DMA fence error") != std::string::npos);
    CHECK(st.synchronize_for_recovery(&stream) == cudaSuccess); // lm_experts failure exit drain
    CHECK(st.poison_cuda_err.load() == 0);
    if (empty_between) {
        CHECK(!st.finish_ok()); // A join itself must not clear the failure.
        st.start({});
        CHECK(st.jobs.empty());
        CHECK(!st.failed.load(std::memory_order_acquire));
        CHECK(st.fail_cuda_err.load() == 0);
        CHECK(st.fail_layer.load() == -1 && st.fail_expert.load() == -1);
        CHECK(st.finish_ok());
    }
    st.start({{b.data(), b.size()}});
    CHECK(st.wait(0) != nullptr);
    CHECK(st.finish_ok());
}

static void failed_drain_poison(int nthreads) {
    FakeStream stream;
    Stager st;
    CHECK(st.init(32, nthreads));
    std::vector<uint8_t> a(32, 0x52), b(32, 0xa9), out(32, 0);
    st.start({{a.data(), a.size(), nullptr, 17, 29}});
    const uint8_t* staged = st.wait(0);
    CHECK(staged != nullptr);
    enqueue_copy(stream, out.data(), staged, out.size());
    fail_record = true;
    fail_drain = true;
    CHECK(!st.issued_one(0, &stream));
    CHECK(!st.finish_ok());
    CHECK(st.poison_cuda_err.load() == cudaErrorUnknown);
    CHECK(stream.drains == 1 && stream.copies.size() == 1);
    CHECK(std::memcmp(staged, a.data(), a.size()) == 0);
    CHECK(std::all_of(out.begin(), out.end(), [](uint8_t x) { return x == 0; }));

    // A larger new request must have valid metadata, without issuing any copy
    // into the ring. Test the last new index, beyond the failed request's size.
    std::vector<Stager::Job> next(7, {b.data(), b.size()});
    st.start(std::move(next));
    CHECK(st.jobs.size() == 7 && st.ready_cap >= 7);
    st.skip(6);
    st.pass(6);
    CHECK(st.wait(6) == nullptr);
    CHECK(!st.finish_ok());
    CHECK(std::memcmp(staged, a.data(), a.size()) == 0);
    CHECK(stream.copies.size() == 1);
    st.start({});
    CHECK(st.jobs.empty());
    CHECK(!st.finish_ok());
    CHECK(st.failed.load(std::memory_order_acquire));
    CHECK(std::memcmp(staged, a.data(), a.size()) == 0);
    CHECK(st.error_msg().find("proven quiescence") != std::string::npos);
    CHECK(st.error_msg().find("runtime context teardown") != std::string::npos);

    // Only an explicit successful stream fence may clear the teardown poison.
    CHECK(st.synchronize_for_release(&stream) == cudaSuccess);
    CHECK(st.poison_cuda_err.load() == 0);
    CHECK(out == a && stream.copies.empty());
    CHECK(!st.finish_ok()); // Request failure is still sticky within its generation.
}

// Leave one real fake-DMA queued, then fail the event wait that protects the
// same slot in the next generation. An event error must not imply completion.
static const uint8_t* pending_copy_then_failed_event_wait(
    Stager& st, FakeStream& stream, const std::vector<uint8_t>& a,
    const std::vector<uint8_t>& b, std::vector<uint8_t>& out) {
    st.start({{a.data(), a.size(), nullptr, 23, 41}});
    const uint8_t* pending_src = st.wait(0);
    CHECK(pending_src != nullptr);
    enqueue_copy(stream, out.data(), pending_src, out.size());
    CHECK(st.issued_one(0, &stream));
    CHECK(st.finish_ok());
    FakeEvent* ev = st.dma_done[0];
    {
        std::lock_guard<std::mutex> lk(ev->mu);
        ev->hold_error = true;
    }
    st.start({{b.data(), b.size(), nullptr, 29, 43}});
    {
        std::unique_lock<std::mutex> lk(ev->mu);
        CHECK(ev->cv.wait_for(lk, std::chrono::seconds(3), [&] { return ev->entered; }));
        ev->release_error = true;
        ev->cv.notify_all();
    }
    CHECK(st.wait(0) == nullptr);
    CHECK(!st.finish_ok());
    CHECK(st.poison_cuda_err.load() == cudaErrorUnknown);
    CHECK(st.fail_cuda_err.load() == cudaErrorUnknown);
    CHECK(st.fail_layer.load() == 29 && st.fail_expert.load() == 43);
    CHECK(stream.copies.size() == 1);
    CHECK(std::memcmp(pending_src, a.data(), a.size()) == 0);
    return pending_src;
}
static void event_wait_failed_drain_recovery(int nthreads) {
    FakeStream stream;
    Stager st;
    CHECK(st.init(32, nthreads));
    std::vector<uint8_t> a(32, 0x4d), b(32, 0xb2), out(32, 0);
    const uint8_t* pending_src = pending_copy_then_failed_event_wait(st, stream, a, b, out);
    fail_drain = true;
    st.finish_with_failure_drain(&stream); // The actual RAII cleanup helper.
    CHECK(st.poison_cuda_err.load() == cudaErrorUnknown);
    CHECK(stream.drains == 1 && stream.copies.size() == 1);
    CHECK(std::all_of(out.begin(), out.end(), [](uint8_t x) { return x == 0; }));
    st.start(std::vector<Stager::Job>(7, {b.data(), b.size()}));
    st.skip(6); st.pass(6);
    CHECK(st.wait(6) == nullptr);
    CHECK(!st.finish_ok());
    st.start({});
    CHECK(!st.finish_ok());
    CHECK(st.poison_cuda_err.load() != 0);
    CHECK(std::memcmp(pending_src, a.data(), a.size()) == 0);
    CHECK(stream.copies.size() == 1);
    // A later successful cleanup fence proves that the original source bytes
    // reached the destination, then permits the next generation to overwrite.
    st.finish_with_failure_drain(&stream);
    CHECK(stream.drains == 2 && stream.copies.empty());
    CHECK(st.poison_cuda_err.load() == 0 && out == a);
    CHECK(!st.finish_ok());
    st.start({{b.data(), b.size()}});
    const uint8_t* recovered = st.wait(0);
    CHECK(recovered != nullptr);
    enqueue_copy(stream, out.data(), recovered, out.size());
    CHECK(st.issued_one(0, &stream));
    CHECK(st.finish_ok());
    st.finish_with_failure_drain(&stream);
    CHECK(stream.drains == 2); // No extra fence in successful request cleanup.
    CHECK(st.synchronize_for_release(&stream) == cudaSuccess);
    CHECK(out == b && stream.copies.empty());
}

static void normal_ring_reuse(int nthreads) {
    FakeStream stream;
    Stager st;
    CHECK(st.init(32, nthreads));
    for (int request = 0; request < 3; ++request) {
        std::vector<std::vector<uint8_t>> src(9, std::vector<uint8_t>(32));
        std::vector<std::vector<uint8_t>> dst(9, std::vector<uint8_t>(32));
        std::vector<Stager::Job> jobs;
        for (int j = 0; j < 9; ++j) {
            std::fill(src[j].begin(), src[j].end(), uint8_t(request * 20 + j));
            jobs.push_back({src[j].data(), src[j].size()});
        }
        st.start(std::move(jobs));
        for (int j = 0; j < 9; ++j) {
            const auto* p = st.wait(j);
            CHECK(p != nullptr);
            enqueue_copy(stream, dst[j].data(), p, dst[j].size());
            CHECK(st.issued_one(j, &stream));
        }
        CHECK(st.finish_ok());
        st.finish_with_failure_drain(&stream);
        CHECK(stream.drains == request); // Ordinary cleanup never adds a stream sync.
        cudaStreamSynchronize(&stream);
        CHECK(src == dst);
    }
}
#if !defined(_WIN32)
static void release_boundary_child(int which) {
    FakeStream stream;
    std::vector<uint8_t> a(32, 0x6b), b(32, 0x94), out(32, 0);
    auto st = std::make_unique<Stager>();
    CHECK(st->init(32, 1));
    if (which == 3) {
        (void) pending_copy_then_failed_event_wait(*st, stream, a, b, out);
        fail_drain = true;
        st->finish_with_failure_drain(&stream);
        CHECK(st->poison_cuda_err.load() != 0 && stream.copies.size() == 1);
    } else {
        st->start({{a.data(), a.size()}});
        const uint8_t* p = st->wait(0);
        CHECK(p != nullptr);
        enqueue_copy(stream, out.data(), p, out.size());
        if (which == 4) {
            CHECK(st->issued_one(0, &stream));
            CHECK(st->finish_ok());
            CHECK(st->poison_cuda_err.load() == 0 && stream.copies.size() == 1);
        } else {
            fail_record = true;
            fail_drain = true;
            CHECK(!st->issued_one(0, &stream));
            CHECK(!st->finish_ok());
            CHECK(st->poison_cuda_err.load() != 0 && stream.copies.size() == 1);
        }
    }
    forbid_runtime_free = true; // Sentinels83/84 detect release before the fatal boundary.
    if (which == 0 || which == 3 || which == 4) {
        fail_drain = true;
        (void) st->synchronize_for_release(&stream);
        std::_Exit(85); // Includes first error observed at the final release fence.
    }
    if (which == 1) {
        st.reset();
        std::_Exit(85); // Must exit1 before a poisoned destructor frees anything.
    }
    CHECK(st->synchronize_for_release(&stream) == cudaSuccess);
    CHECK(st->poison_cuda_err.load() == 0);
    CHECK(out == a && stream.copies.empty());
    forbid_runtime_free = false;
    st.reset(); // Successful retry really permits normal resource teardown.
}
static void subprocess_release_boundary(int which) {
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child < 0) return;
    if (child == 0) {
        failures = 0;
        release_boundary_child(which);
        std::_Exit(failures ? 2 : 0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status));
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == (which == 2 ? 0 : EXIT_FAILURE));
}
#endif

int main() {
#if defined(_WIN32)
    _putenv_s("STRATA_STAGER_RING", "2");
#else
    setenv("STRATA_STAGER_RING", "2", 1);
#endif
    for (bool sleep : {false, true}) {
        sleeping = sleep;
        for (int threads : {1, 2, 4}) {
            record_failure_reuse(threads);
            record_failure_reuse(threads, true);
            trailing_failure_reuse(threads);
            trailing_failure_reuse(threads, true);
            failed_drain_poison(threads);
            event_wait_failed_drain_recovery(threads);
            normal_ring_reuse(threads);
        }
    }
    int child_cases = 0;
#if !defined(_WIN32)
    for (int which = 0; which < 5; ++which) { subprocess_release_boundary(which); ++child_cases; }
#endif
    std::printf("stager_fault_test: %d scenarios, %d failures (record/event-wait drain, failed-drain poison, unconditional final fence, trailing failure, empty-generation recovery, cross-request ring reuse)\n", 42 + child_cases, failures);
    return failures ? 1 : 0;
}
