// src/kernels/cpu/pool_dep_q2_parity.cpp - Direct ExpertPool parity & ABBA benchmark for STRATA_POOL_DEP_Q2=1
// (mode 7 one-batch dependency execution vs mode 5/6 two-phase execution on Q2_0 down layers).
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace kc = strata::kernels::cpu;

int main(int argc, char** argv) {
    if (!kc::cpu_avx2_ok()) {
        std::printf("pool_dep_q2_parity: no AVX2, skipped\n");
        return 77;
    }
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    // All 5 routed GU types present in SC117-IQ3_XXS paired with Q2_0 (42) Down:
    // 16=IQ2_XXS, 17=IQ2_XS, 22=IQ2_S, 18=IQ3_XXS, 21=IQ3_S
    const int gu_types[] = {16, 17, 22, 18, 21};
    std::mt19937_64 rng(20261128ull);
    long total_checks = 0;

    for (int gu_t : gu_types) {
        kc::NativeFmt f{};
        std::string err;
        if (!kc::native_fmt(gu_t, 42, kc::H, kc::FF, f, err)) {
            std::fprintf(stderr, "pool_dep_q2_parity: native_fmt(%d, 42) failed: %s\n", gu_t, err.c_str());
            return 1;
        }
        const int n_arena = 104;
        std::vector<uint8_t> arena((size_t) n_arena * f.bytes);
        for (size_t i = 0; i < arena.size(); i += 8) {
            const uint64_t v = rng();
            std::memcpy(&arena[i], &v, std::min<size_t>(8, arena.size() - i));
        }
        auto fix = [&](size_t base, size_t off, size_t bytes, int type) {
            const size_t bs = kc::pq::type_size_of(type);
            for (size_t o = 0; o + bs <= bytes; o += bs) {
                const uint16_t h = kc::pq::fp16_bits(0.004f + 0.001f * (float) (rng() % 16));
                std::memcpy(&arena[base + off + o], &h, 2);
            }
        };
        for (int e = 0; e < n_arena; ++e) {
            const size_t base = (size_t) e * f.bytes;
            fix(base, 0, f.down_off, f.gu_type);
            fix(base, f.down_off, f.bytes - f.down_off, f.d_type);
        }

        std::vector<std::vector<uint8_t>> acts(kc::MAXT, std::vector<uint8_t>(kc::kNativeActBytes));
        std::vector<float> x(kc::H);
        for (int t = 0; t < kc::MAXT; ++t) {
            for (int i = 0; i < kc::H; ++i) x[i] = 0.15f * std::sin((float) (i + 11 * t));
            kc::native_quant_act(f, x.data(), acts[t].data());
        }

        // Reference pool with STRATA_POOL_DEP=0 (guarantees mode 5/6 two-phase path)
        setenv("STRATA_POOL_DEP", "0", 1);
        kc::ExpertPool ref_pool(4, false, true);
        unsetenv("STRATA_POOL_DEP");

        // Candidate pool with STRATA_POOL_DEP=1 (default) + STRATA_POOL_DEP_Q2=1 (set by caller/CTest)
        kc::ExpertPool cand_pool(7, false, true);

        for (int n_batch : {1, 7, 16, kc::ExpertPool::kMaxSplitMulti + 1}) {
            for (int nt : {1, 2, 4, 6, 8}) {
                std::vector<kc::ExpertJobMulti> jobs(n_batch);
                std::vector<float> out_ref((size_t) n_batch * nt * kc::H, std::numeric_limits<float>::quiet_NaN());
                std::vector<float> out_cand((size_t) n_batch * nt * kc::H, std::numeric_limits<float>::quiet_NaN());
                for (int e = 0; e < n_batch; ++e) {
                    jobs[e].blob = arena.data() + (size_t) (e % n_arena) * f.bytes;
                    jobs[e].nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        jobs[e].nact[t] = acts[t].data();
                        jobs[e].out[t] = out_ref.data() + ((size_t) e * nt + t) * kc::H;
                    }
                }
                ref_pool.run_split_multi_native(f, jobs.data(), n_batch);

                for (int e = 0; e < n_batch; ++e)
                    for (int t = 0; t < nt; ++t)
                        jobs[e].out[t] = out_cand.data() + ((size_t) e * nt + t) * kc::H;
                cand_pool.run_split_multi_native(f, jobs.data(), n_batch);

                for (float v : out_ref) {
                    if (!std::isfinite(v)) {
                        std::fprintf(stderr, "FAIL non-finite ref gu=%d n=%d nt=%d\n", gu_t, n_batch, nt);
                        return 1;
                    }
                }
                if (std::memcmp(out_ref.data(), out_cand.data(), out_ref.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL bit mismatch gu=%d n=%d nt=%d\n", gu_t, n_batch, nt);
                    return 1;
                }
                // Verify mode 7 actually engaged when STRATA_POOL_DEP_Q2=1: ms_multi_q and ms_multi_down remain 0 in mode 7
                const char* q2env = std::getenv("STRATA_POOL_DEP_Q2");
                if (q2env && q2env[0] == '1' && q2env[1] == '\0') {
                    if (cand_pool.ms_multi_q != 0.0 || cand_pool.ms_multi_down != 0.0 || cand_pool.ms_multi_gu <= 0.0) {
                        std::fprintf(stderr, "FAIL mode 7 did not engage under STRATA_POOL_DEP_Q2=1 (q=%.3f down=%.3f)\n",
                                     cand_pool.ms_multi_q, cand_pool.ms_multi_down);
                        return 1;
                    }
                }
                ++total_checks;
            }
        }

        if (bench && gu_t == 18) {
            kc::ExpertPool bpool(7, true, true);
            for (int nt : {1, 2, 4, 6}) {
                const int nb = 16, reps = 300;
                std::vector<kc::ExpertJobMulti> jobs(nb);
                std::vector<float> out((size_t) nb * nt * kc::H, 0.f);
                for (int e = 0; e < nb; ++e) {
                    jobs[e].blob = arena.data() + (size_t) e * f.bytes;
                    jobs[e].nt = nt;
                    for (int t = 0; t < nt; ++t) {
                        jobs[e].nact[t] = acts[t].data();
                        jobs[e].out[t] = out.data() + ((size_t) e * nt + t) * kc::H;
                    }
                }
                for (int w = 0; w < 30; ++w) bpool.run_split_multi_native(f, jobs.data(), nb);
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) {
                    for (int e = 0; e < nb; ++e)
                        jobs[e].blob = arena.data() + (size_t) ((r * 7 + e) % n_arena) * f.bytes;
                    bpool.run_split_multi_native(f, jobs.data(), nb);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
                std::printf("BENCH gu=IQ3_XXS dn=Q2_0 workers=7 batch=%d nt=%d: %.2f us/layer (mode7=%d)\n",
                            nb, nt, us, (bpool.ms_multi_q == 0.0 && bpool.ms_multi_down == 0.0) ? 1 : 0);
            }
        }
    }

    std::printf("pool_dep_q2_parity: PASS (%ld bitwise checks across 5 GU types x Q2_0, n=1..97, nt=1..8)\n", total_checks);
    return 0;
}
