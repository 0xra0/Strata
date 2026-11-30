// Shared production Stager implementation, included by prefill.cpp and the
// CPU-only fault-injection test. Runtime dependencies are supplied by the caller.
// Step 4 of the prompt-speed plan: the experts the arena could not pin (a third of the streamed ones on IQ3_S) are
// copied into pinned buffers by these threads, ahead of the launches.  Copied in line by the launching thread they
// left the GPU without queued work while each ~2 MB memcpy ran (~15 s of a 32K prompt on IQ3_S).  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    // layer-major prefill: a job the routing turned out not to need (`skip`) is not read once nobody has claimed it
    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    std::atomic<bool> failed{false};
    std::atomic<int> fail_layer{-1}, fail_expert{-1}, fail_cuda_err{0};
    // A failed event wait or fallback drain gives no proof that H2D is done.
    // Sticky across generations until an actual copy-stream fence succeeds.
    std::atomic<int> poison_cuda_err{0};
    std::mutex fail_mu; // Failure path only; publish one complete diagnostic before failed.
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;

    bool init(size_t blob_bytes, int nthreads) {
        if (const char* v = std::getenv("STRATA_STAGER_RING")) kRing = std::clamp(std::atoi(v), 2, 256);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = !force_pageable() && cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], stager_sleep() ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                      : cudaEventDisableTiming) != cudaSuccess) return false;
        }
        cudaGetDevice(&device);
        for (int t = 0; t < nthreads; ++t)
            threads.emplace_back([this] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                strata::platform::name_this_thread("strata-stage");
                static const bool keep = [] { const char* v = std::getenv("STRATA_AUX_STAGER"); return v != nullptr && std::atoi(v) == 0; }();
                if (keep) strata::aux_cpus::note_owned_thread();
                else strata::aux_cpus::pin_current_thread();
                work();
            });
        return true;
    }
    [[noreturn]] static void fatal_unquiesced(const char* where, cudaError_t code) {
        std::fprintf(stderr,
                     "prefill: FATAL unquiesced DMA ring at %s (%s); terminating without releasing pending DMA storage; runtime context teardown required\n",
                     where, cudaGetErrorString(code));
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE); // No core dump or unsafe destructor/resource reuse.
    }
    // The caller has joined every issuer and finished host staging. Only an
    // actual successful stream fence can clear the sticky reuse prohibition.
    // An intermediate request cleanup may fail and leave the ring for a retry.
    cudaError_t synchronize_for_recovery(cudaStream_t copy) {
        const cudaError_t status = cudaStreamSynchronize(copy);
        poison_cuda_err.store(status == cudaSuccess ? 0 : (int) status, std::memory_order_release);
        return status;
    }
    cudaError_t synchronize_for_release(cudaStream_t copy) {
        const cudaError_t status = synchronize_for_recovery(copy);
        // Even the first error observed at release leaves queued DMA unproven.
        // Absence of a prior event error is never evidence of quiescence.
        if (status != cudaSuccess) fatal_unquiesced("copy-stream release fence", status);
        return status;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        const int poisoned = poison_cuda_err.load(std::memory_order_acquire);
        if (poisoned != 0) fatal_unquiesced("Stager destruction without a proven fence", (cudaError_t) poisoned);
        for (int i = 0; i < kRing; ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
            if (buf[i] && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int j = claim(seen, batch, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) {
                    // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here: sleep
                    // (atomic wait, and a blocking-sync event below), not a yield spin - 32 spinners took every core
                    // (Linux; see stager_sleep for Windows).
                    if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
#if defined(STRATA_ATOMIC_WAIT)
                        if (stager_sleep())
                            for (int x; (x = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(x);
                        else
#endif
                            while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                        // ...and its own copy into the buffer is done: `issued` is a watermark, so a job nobody waits for
                        // (the layer-major prefetch reads experts the routing may skip) can be passed while its thread still
                        // writes the buffer this job is about to fill
                        while (!ready[(size_t) (i - kRing)].load(std::memory_order_acquire)) {
                            if (failed.load(std::memory_order_acquire)) break;
                            std::this_thread::yield();
                        }
                        if (failed.load(std::memory_order_acquire)) break;
                    }
                    // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                    // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                    // was a ring entry the routing skipped (an event never recorded returns at once)
                    const cudaError_t se = cudaEventSynchronize(dma_done[i % kRing]);
                    if (se != cudaSuccess) {
                        const Job& jb_err = jobs[(size_t) i];
                        if (publish_failure((int) se, jb_err.l, jb_err.e)) {
                            std::fprintf(stderr,
                                         "prefill: FATAL dma_done event sync failure (%s) at layer %d expert %d (failing request closed)\n",
                                         cudaGetErrorString(se), jb_err.l, jb_err.e);
                        }
                        poison_cuda_err.store((int) se, std::memory_order_release);
                        head.store((uint64_t) seen << 32, std::memory_order_release);
                        break;
                    }
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                if (failed.load(std::memory_order_acquire)) {
                    for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                for (int i = j; i < j + k; ++i) {
                    if (skipped[(size_t) i].load(std::memory_order_acquire)) continue;   // nothing will read it: no copy
                    const Job& jb = jobs[(size_t) i];
                    if (jb.from == nullptr) { std::memcpy(buf[i % kRing], jb.src, jb.bytes); continue; }
                    from = jb.from;
                    rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                }
                if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
                    if (publish_failure(0, rl[0], re[0])) {
                        std::fprintf(stderr,
                                     "prefill: FATAL expert source read failure at layer %d expert %d (failing request closed)\n",
                                     rl[0], re[0]);
                    }
                    head.store((uint64_t) seen << 32, std::memory_order_release);   // stop sibling workers from issuing more I/O
                }
                for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = std::min(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        // Even an all-resident/pinned layer is a new generation. The caller has
        // finished/drained the previous one; retaining its failure here would
        // reject a later empty request before it ever stages an expert.
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
            skipped.reset(new std::atomic<char>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ready[i].store(0, std::memory_order_relaxed);
            skipped[i].store(0, std::memory_order_relaxed);
        }
        issued.store(0);
        ++gen;
        if (poison_cuda_err.load(std::memory_order_acquire) != 0) {
            // New job indices must remain valid for skip()/wait(), but no worker
            // may overwrite a pinned slot still referenced by an unfenced copy.
            failed.store(true, std::memory_order_release);
            head.store((uint64_t) gen << 32, std::memory_order_release);
            cv.notify_all();
            return;
        }
        failed.store(false, std::memory_order_relaxed);
        fail_layer.store(-1, std::memory_order_relaxed);
        fail_expert.store(-1, std::memory_order_relaxed);
        fail_cuda_err.store(0, std::memory_order_relaxed);
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
    /// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
    void skip(int j) { skipped[(size_t) j].store(1, std::memory_order_release); }
    /// Layer-major prefill, before wait(j): the launching thread stages its jobs in increasing order, so a job below j
    /// it has not issued was skipped and never gets a DMA - the watermark moves to j.  A skipped job is never issued,
    /// so without this a routed job after about a ring's depth of skipped ones waits for `issued` forever.
    void pass(int j) {
        if (issued.load(std::memory_order_relaxed) < j) {
            issued.store(j, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
            issued.notify_all();
#endif
        }
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy); nullptr if any stager read failed (fail-closed).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) {
            if (failed.load(std::memory_order_acquire)) return nullptr;
            std::this_thread::yield();
        }
        if (failed.load(std::memory_order_acquire)) return nullptr;
        return buf[j % kRing];
    }
    // Readers acquire failed, so the winning diagnostic must be complete first.
    // Serialize only competing failures; successful staging takes no extra lock.
    bool publish_failure(int code, int layer, int expert) {
        std::lock_guard<std::mutex> lk(fail_mu);
        if (failed.load(std::memory_order_relaxed)) return false;
        fail_cuda_err.store(code, std::memory_order_relaxed);
        fail_layer.store(layer, std::memory_order_relaxed);
        fail_expert.store(expert, std::memory_order_relaxed);
        failed.store(true, std::memory_order_release);
        return true;
    }
    std::string error_msg() const {
        const int pe = poison_cuda_err.load(std::memory_order_acquire);
        if (pe != 0) {
            return std::string("prefill: poisoned host-buffer DMA ring: DMA fence error (") +
                   cudaGetErrorString((cudaError_t) pe) + ") after layer " +
                   std::to_string(fail_layer.load(std::memory_order_relaxed)) + " expert " +
                   std::to_string(fail_expert.load(std::memory_order_relaxed)) +
                   "; recovery requires proven quiescence or runtime context teardown before buffer reuse";
        }
        const int ce = fail_cuda_err.load(std::memory_order_relaxed);
        if (ce != 0) {
            return std::string("prefill: fatal host-buffer DMA fence error (") +
                   cudaGetErrorString((cudaError_t) ce) + ") while staging layer " +
                   std::to_string(fail_layer.load(std::memory_order_relaxed)) + " expert " +
                   std::to_string(fail_expert.load(std::memory_order_relaxed));
        }
        return "prefill: fatal storage read error while staging layer " +
               std::to_string(fail_layer.load(std::memory_order_relaxed)) + " expert " +
               std::to_string(fail_expert.load(std::memory_order_relaxed));
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    /// Fails closed (`failed = true` + halts new claims before waking waiters) if recording `dma_done` fails.
    bool issued_one(int j, cudaStream_t copy) {
        const cudaError_t re = cudaEventRecord(dma_done[j % kRing], copy);
        if (re != cudaSuccess) {
            const bool valid_job = j >= 0 && (size_t) j < jobs.size();
            if (publish_failure((int) re, valid_job ? jobs[(size_t) j].l : -1,
                                valid_job ? jobs[(size_t) j].e : -1)) {
                std::fprintf(stderr,
                             "prefill: FATAL dma_done event record failure (%s) at job %d (failing request closed)\n",
                             cudaGetErrorString(re), j);
            }
            head.store((uint64_t) gen << 32, std::memory_order_release);
            // An older dma_done event does not fence the memcpy already queued before
            // the failed record. Drain before waking workers or reusing this Stager.
            const cudaError_t drained = cudaStreamSynchronize(copy);
            if (drained != cudaSuccess) {
                poison_cuda_err.store((int) drained, std::memory_order_release);
                std::fprintf(stderr,
                             "prefill: FATAL copy-stream drain failed (%s); pinned ring poisoned until proven quiescence or runtime context teardown\n",
                             cudaGetErrorString(drained));
            }
            issued.store(1 << 30, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
            issued.notify_all();
#endif
            return false;
        }
        issued.store(j + 1, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
        return true;
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
    // Request/layer RAII calls this only after its issuer has stopped. Successful
    // staging adds no stream fence; failed event waits get the same recovery proof
    // as failed records, including returns before the final finish_ok() check.
    void finish_with_failure_drain(cudaStream_t copy) {
        finish();
        if (poison_cuda_err.load(std::memory_order_acquire) != 0)
            (void) synchronize_for_recovery(copy);
    }
    // Joining may discover a failure in a prefetched but unrouted trailing job.
    // All successful layer-major exits must sample failed AFTER the join.
    bool finish_ok() {
        finish();
        return !failed.load(std::memory_order_acquire);
    }
};
