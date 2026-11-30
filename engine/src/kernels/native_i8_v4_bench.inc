// V4 synthetic OWN-I8 baseline P5 versus full-tile predicate hoisting (TM15); TM14 retains raw prefetch as a diagnostic.
// Included inside native_i8_parity.cpp's anonymous namespace.
void bench_rdna2_v4(cudaStream_t s, int groups, bool timings) {
    const I8TileEnvRestore restore_tm;
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    set_env("STRATA_I8_N8", "-1");
    set_env("STRATA_I8_TM", "0");
    set_env("STRATA_I8_RDNA2", "0");
    set_env("STRATA_I8_RDNA2_SINGLE", "1");
    set_env("STRATA_I8_RDNA2_P5", "1");
    set_env("STRATA_I8_RDNA2_V4", "0");
    std::mt19937 rng(20261128);
    const std::vector<int> row_counts = timings ? std::vector<int>{128, 129, 320, -1}
                                               : std::vector<int>{0, 1, 32, 127, 128, 129, 255, 256, 320, -1};
    constexpr int warm = 5, iters = 20, rounds = 2, prefix = 3;
    std::printf("V4_I8 P5 vs full-tile hoist: groups=%d rounds=%d calls=%d timings=%d; model-free, relative RMS <=1e-3\n",
                groups, rounds, iters, timings);
    for (int gu : {16, 17, 18, 21, 22}) for (int dt : {20, 42}) for (int rows : row_counts) {
        std::vector<int> sizes(groups, rows);
        if (rows < 0) {
            const int mixed[] = {0, 1, 127, 128, 129, 256, 320};
            for (int g = 0; g < groups; ++g) sizes[g] = mixed[g % 7];
        }
        const int entries = std::accumulate(sizes.begin(), sizes.end(), 0);
        Setup S(gu, dt, 2560, 640, (std::max(groups + 8, prefix + entries) + 7) / 8, 8, groups, rng, s);
        S.plan_sizes(sizes, prefix, rng);
        set_env("STRATA_I8_RDNA2_V4", "0");
        const auto ref = S.result(true, 0, s, groups);
        const auto r_ref = k::native_expert_i8_last_launch();
        set_env("STRATA_I8_RDNA2_V4", "1");
        const auto got = S.result(true, 0x7F, s, groups);
        const auto r_got = k::native_expert_i8_last_launch();
        const auto again = S.result(true, 0x3C, s, groups);
        bool ok = same_bits(got, again);
        double err2 = 0, ref2 = 0, max_abs = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(ref[i])) {
                ok = std::memcmp(&ref[i], &got[i], sizeof(float)) == 0 && ok;
            } else {
                ok = std::isfinite(got[i]) && ok;
                const double d = (double) got[i] - ref[i];
                err2 += d * d;
                ref2 += (double) ref[i] * ref[i];
                max_abs = std::max(max_abs, std::fabs(d));
            }
        }
        const double rel = std::sqrt(err2 / std::max(ref2, 1e-30));
        ok = rel <= 1e-3 && ok;
        const bool eligible = S.cap / groups >= 128;
        // Below the auto floor, explicit TM15 still tests every partial-tile
        // predicate (including zero/one entries and a nonzero list prefix).
        // Keep TM14 parity coverage while it remains a diagnostic selector.
        for (const int tile : {14, 15}) {
            set_env("STRATA_I8_TM", tile == 14 ? "14" : "15");
            const auto explicit_out = S.result(true, 0x55, s, groups);
            const auto r_explicit = k::native_expert_i8_last_launch();
            double explicit_err2 = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (!std::isfinite(ref[i])) ok = std::memcmp(&ref[i], &explicit_out[i], sizeof(float)) == 0 && ok;
                else {
                    ok = std::isfinite(explicit_out[i]) && ok;
                    const double d = (double) explicit_out[i] - ref[i];
                    explicit_err2 += d * d;
                }
            }
            ok = std::sqrt(explicit_err2 / std::max(ref2, 1e-30)) <= 1e-3 &&
                 r_explicit.gu_tile == tile && r_explicit.down_tile == tile && ok;
        }
        set_env("STRATA_I8_TM", "0");
        const bool selected = r_got.gu_tile == 15 && r_got.down_tile == 15;
        ok = selected == eligible && ok;
        ++g_run;
        if (!ok) ++g_fail;
        std::printf("V4_I8 pair=%d/%d groups=%d rows=%d entries=%d avg=%d tile=%d/%d->%d/%d equiv=%s exact=%s max_abs=%.9g rel_rms=%.9g",
                    gu, dt, groups, rows, entries, S.cap / groups, r_ref.gu_tile, r_ref.down_tile,
                    r_got.gu_tile, r_got.down_tile, ok ? "PASS" : "FAIL", same_bits(ref, got) ? "yes" : "no", max_abs, rel);
        if (timings && ok && entries) {
            const auto call = [&] {
                k::native_expert_i8(S.L, S.ptr, S.start, S.n, S.dst, S.tok, groups, S.cap, S.xq8, S.scr, S.out, s);
            };
            cudaEvent_t begin, end;
            ck(cudaEventCreate(&begin), "v4 begin create");
            ck(cudaEventCreate(&end), "v4 end create");
            double total[2] = {};
            for (int rep = 0; rep < rounds; ++rep) for (int arm : {0, 1, 1, 0}) {
                set_env("STRATA_I8_RDNA2_V4", arm ? "1" : "0");
                for (int i = 0; i < warm; ++i) call();
                ck(cudaEventRecord(begin, s), "v4 begin");
                for (int i = 0; i < iters; ++i) call();
                ck(cudaEventRecord(end, s), "v4 end");
                ck(cudaEventSynchronize(end), "v4 wait");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, begin, end), "v4 elapsed");
                total[arm] += ms / iters;
            }
            const double a = total[0] / (2 * rounds), b = total[1] / (2 * rounds);
            std::printf(" p5_ms=%.6f v4_ms=%.6f speedup=%.5f", a, b, a / b);
            ck(cudaEventDestroy(begin), "v4 begin destroy");
            ck(cudaEventDestroy(end), "v4 end destroy");
        }
        std::printf(" gu_regs=%d/%d down_regs=%d/%d gu_private=%zu/%zu down_private=%zu/%zu gu_blocks=%d/%d down_blocks=%d/%d lds=%zu/%zu\n",
                    r_ref.gu_resources.num_regs, r_got.gu_resources.num_regs,
                    r_ref.down_resources.num_regs, r_got.down_resources.num_regs,
                    r_ref.gu_resources.local_bytes, r_got.gu_resources.local_bytes,
                    r_ref.down_resources.local_bytes, r_got.down_resources.local_bytes,
                    r_ref.gu_resources.active_blocks, r_got.gu_resources.active_blocks,
                    r_ref.down_resources.active_blocks, r_got.down_resources.active_blocks,
                    r_ref.gu_bytes, r_got.gu_bytes);
        std::fflush(stdout);
    }
    set_env("STRATA_I8_RDNA2_V4", "0");
}


// Device-bandwidth proxy: real OWN-I8 compute overlaps synthetic pinned H2D.
// This deliberately isolates SDMA/VRAM contention; the copied bytes are NOT
// model weights. Ring values count experts (16 experts per submit batch).
void bench_rdna2_v4_dma(cudaStream_t compute) {
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    set_env("STRATA_I8_N8", "-1");
    set_env("STRATA_I8_TM", "0");
    set_env("STRATA_I8_RDNA2", "0");
    set_env("STRATA_I8_RDNA2_SINGLE", "1");
    set_env("STRATA_I8_RDNA2_P5", "1");
    constexpr int groups = 16, batches = 32, max_slots = 6;
    constexpr size_t batch_bytes = size_t(24) << 20;
    uint8_t* host = nullptr;
    ck(cudaMallocHost(reinterpret_cast<void**>(&host), batch_bytes), "dma pinned");
    std::memset(host, 0x5a, batch_bytes);
    auto* device = dalloc<uint8_t>(max_slots * batch_bytes);
    cudaStream_t copy;
    ck(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "dma copy stream");
    cudaEvent_t copied[max_slots], used[max_slots], begin, end;
    for (int i = 0; i < max_slots; ++i) {
        ck(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming), "dma copied create");
        ck(cudaEventCreateWithFlags(&used[i], cudaEventDisableTiming), "dma used create");
    }
    ck(cudaEventCreate(&begin), "dma begin create");
    ck(cudaEventCreate(&end), "dma end create");
    std::mt19937 rng(20261128);
    for (int rows : {128, 320}) {
        Setup S(18, 42, 2560, 640, (groups * rows + 15) / 8, 8, groups, rng, compute);
        S.plan_sizes(std::vector<int>(groups, rows), 0, rng);
        set_env("STRATA_I8_RDNA2_V4", "0");
        const auto reference = S.result(true, 0, compute, groups);
        const auto call = [&] {
            k::native_expert_i8(S.L, S.ptr, S.start, S.n, S.dst, S.tok, groups, S.cap, S.xq8, S.scr, S.out, compute);
        };
        for (int ring : {0, 96, 64, 48, 32}) {
            double sums[2] = {};
            for (int rep = 0; rep < 2; ++rep) for (int arm : {0, 1, 1, 0}) {
                set_env("STRATA_I8_RDNA2_V4", arm ? "1" : "0");
                for (int i = 0; i < 5; ++i) call();
                ck(cudaStreamSynchronize(compute), "dma warm");
                // Prime the SDMA link for every arm, including the first one.
                if (ring) ck(cudaMemcpyAsync(device, host, batch_bytes, cudaMemcpyHostToDevice, copy), "dma warm h2d");
                ck(cudaStreamSynchronize(copy), "dma copy warm");
                ck(cudaEventRecord(begin, compute), "dma begin");
                ck(cudaStreamWaitEvent(copy, begin, 0), "dma align clocks");
                const int slots = ring / groups;
                for (int b = 0; b < batches; ++b) {
                    if (slots) {
                        const int slot = b % slots;
                        if (b >= slots) ck(cudaStreamWaitEvent(copy, used[slot], 0), "dma bound lookahead");
                        ck(cudaMemcpyAsync(device + size_t(slot)*batch_bytes, host, batch_bytes,
                                           cudaMemcpyHostToDevice, copy), "dma h2d");
                        ck(cudaEventRecord(copied[slot], copy), "dma copied");
                        ck(cudaStreamWaitEvent(compute, copied[slot], 0), "dma consumer");
                        call();
                        ck(cudaEventRecord(used[slot], compute), "dma used");
                    } else call();
                }
                ck(cudaEventRecord(end, compute), "dma end");
                ck(cudaEventSynchronize(end), "dma wait");
                ck(cudaStreamSynchronize(copy), "dma copy drain");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, begin, end), "dma elapsed");
                sums[arm] += ms / batches;
            }
            const auto got = S.result(true, 0x3c, compute, groups);
            double e2=0, r2=0;
            bool finite = true;
            for(size_t i=0;i<reference.size();++i) {
                if(!std::isfinite(reference[i])) {
                    finite = finite && std::memcmp(&reference[i], &got[i], sizeof(float)) == 0;
                } else {
                    finite = finite && std::isfinite(got[i]);
                    const double d=double(got[i])-reference[i]; e2+=d*d; r2+=double(reference[i])*reference[i];
                }
            }
            const double rel=std::sqrt(e2/std::max(r2,1e-30));
            const bool ok=finite && rel<=1e-3;
            ++g_run; if(!ok) ++g_fail;
            const double a=sums[0]/4,b=sums[1]/4;
            std::printf("V4_DMA pair=18/42 rows=%d groups=%d ring=%d bytes_per_batch=%zu p5_ms=%.6f v4_ms=%.6f speedup=%.5f h2d_GBs=%.4f/%.4f rel_rms=%.9g %s proxy=synthetic_bandwidth_only\n",
                        rows, groups, ring, ring ? batch_bytes : 0, a,b,a/b,
                        ring ? batch_bytes/a/1e6 : 0,ring ? batch_bytes/b/1e6 : 0,rel,ok?"PASS":"FAIL");
            std::fflush(stdout);
        }
    }
    ck(cudaStreamDestroy(copy), "dma stream destroy");
    for(int i=0;i<max_slots;++i) {
        ck(cudaEventDestroy(copied[i]), "dma copied destroy");
        ck(cudaEventDestroy(used[i]), "dma used destroy");
    }
    ck(cudaEventDestroy(begin), "dma begin destroy");
    ck(cudaEventDestroy(end), "dma end destroy");
    ck(cudaFreeHost(host), "dma pinned free");
    ck(cudaFree(device), "dma device free");
    set_env("STRATA_I8_RDNA2_V4", "0");
}
