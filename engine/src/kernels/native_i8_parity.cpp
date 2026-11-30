// src/kernels/native_i8_parity.cpp - native_expert_i8 (our own int8 dot-product tile kernels, src/kernels/cuda/i8_expert.cuh) against
// native_expert_grouped on the same synthetic blobs and the same q8_1 activations.  GPU, no model.
//
//     build/native_i8_parity              the checks (a ctest)
//     build/native_i8_parity --rdna2-bench  same-buffer exact parity and ABBA timing (no model / SSD reads)
//     build/native_i8_parity --rdna2-tile-bench 64x64 tile ABBA, unpack fixed at 0 and 1 in separate pairs
//     build/native_i8_parity --rdna2-resources same-kernel occupancy at one-stage LDS (query only)
//     build/native_i8_parity --rdna2-single-bench [--groups=128] single-buffer ABBA vs explicit tile 8
//
// Both paths compute the same quantized dot (int8 weights x q8_1 activations, the formats' own scales): they differ only where the grouped
// kernels truncate an integer division inside the dot (IQ2_XS / IQ2_S / IQ2_XXS / IQ3_XXS: `/ 8`, `/ 4`, `/ 2`) and in the order of the float
// sums, so the two outputs agree to a small relative RMS (checked below 5e-3 per call; the error of either against FP32 is about 1.5e-2,
// bench: tests/cuda/prefill_expert_paths_bench.cpp).  Per call: every output row of an active entry is finite and written, rows no entry
// maps to are untouched (the NaN pattern is still there), and three runs of the same call give the same bits (the tile order never changes a sum).
// Every gate/up format of the kernel with both down formats; groups of 0, 1, 31..33, 47..49, 63..65 and 130 entries (zero-entry groups too),
// all ordinary tiles (STRATA_I8_TM = 2, 3, 4, 8) plus diagnostics 9/10 vs explicit 8,
// scattered destinations, random tokens, stale scratch.
// V3 also toggles STRATA_I8_RDNA2 on the same inputs and requires byte-for-byte equal output (including untouched NaN rows).
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0, g_run = 0, g_skipped = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    ck(cudaDeviceSynchronize(), "memset sync");   // (a legacy-stream memset may still be queued when the first kernel of the non-blocking stream runs: it zeroed the activations)
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 42: return "Q2_0";
        case 23: return "IQ4_XS";
        case 19: return "IQ1_S";
        case 29: return "IQ1_M";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 6 || t == 8 || t == 7 ? 32 : t == 42 ? 64 : 256; }

// `rows` rows of `n` values of format t: random bytes (every code is valid for these formats), then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {   // the fp16 scale starts the block: 2^-13 .. 2^-6
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        if (t == 29) {   // IQ1_M: the fp16 scale is spread over the top nibbles of the block's four 16-bit scale words (bytes 48..55)
            for (int i = 0; i < 4; ++i) w[o + 48 + 2 * i + 1] = (uint8_t) ((w[o + 48 + 2 * i + 1] & 0x0F) | (((h >> (4 * i)) & 15) << 4));
            continue;
        }
        if (t == 14) {   // Q6_K: d is the block's last two bytes (offset 208); the ql / qh / int8 scale bytes stay random
            std::memcpy(&w[o + 208], &h, 2);
            continue;
        }
        std::memcpy(&w[o], &h, 2);
        if (t == 12 || t == 13 || t == 7) {   // Q4_K / Q5_K: dmin, Q5_1: m, the second fp16 of the block, either sign
            const uint16_t h2 = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + 2], &h2, 2);
        }
    }
    return w;
}

struct Setup {
    k::NativeExpertLayout L;
    int T, cap, n_blobs;
    size_t slot;
    uint8_t *blobs, *xq, *xq8, *scr;   // xq: the q8_1 image of native_expert_grouped; xq8: native_expert_i8's own image (FP32 scales)
    size_t scr_bytes, out_floats;
    float* out;
    unsigned long long* ptr;
    int32_t *start, *n, *dst, *tok;
    int active_lo = 0, active_hi = 0;
    std::vector<int32_t> dst_h;

    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng, cudaStream_t s) {
        L = k::native_expert_layout(gu, dt, H, FF);
        T = tokens;
        cap = T * k_per_token;
        n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            auto blob = random_rows(gu, 2 * FF, H, rng);
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpyAsync(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice, s), "blob");
            ck(cudaStreamSynchronize(s), "blob sync");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        xq8 = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::native_expert_i8_quantize(dx, T, H, xq8, s);
        ck(cudaStreamSynchronize(s), "quantize");
        (void) cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        (void) cudaFree(blobs); (void) cudaFree(xq); (void) cudaFree(xq8); (void) cudaFree(scr); (void) cudaFree(out);
        (void) cudaFree(ptr); (void) cudaFree(start); (void) cudaFree(n); (void) cudaFree(dst); (void) cudaFree(tok);
    }
    // groups of these sizes from entry `base` on, each its own blob; every other entry row of `out` is a destination nobody uses
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng, cudaStream_t s) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) (p.size() % (size_t) n_blobs)));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        active_lo = base;
        active_hi = st.back();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);   // scattered rows of `out`
        dst_h = ds;
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpyAsync(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice, s), "ptr");
        ck(cudaMemcpyAsync(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice, s), "start");
        ck(cudaMemcpyAsync(n, &ng, 4, cudaMemcpyHostToDevice, s), "n");
        ck(cudaMemcpyAsync(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice, s), "dst");
        ck(cudaMemcpyAsync(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice, s), "tok");
        ck(cudaStreamSynchronize(s), "plan_sizes h2d");
        return ng;
    }
    std::vector<float> result(bool i8, int junk, cudaStream_t s, int cap_groups = -1) {
        ck(cudaMemsetAsync(out, 0xFF, out_floats * 4, s), "memset");   // (on the same stream: a legacy-stream cudaMemset is not ordered against a non-blocking stream)
        ck(cudaMemsetAsync(scr, junk, scr_bytes, s), "memset");
        if (i8) k::native_expert_i8(L, ptr, start, n, dst, tok, cap_groups < 0 ? cap : cap_groups, cap, xq8, scr, out, s);
        else k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, 0);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// Preserve the caller's research tile setting, including the unset state.
struct I8TileEnvRestore {
    bool present = false;
    std::string value;
    I8TileEnvRestore() {
        if (const char* old = std::getenv("STRATA_I8_TM")) { present = true; value = old; }
    }
    ~I8TileEnvRestore() {
        if (present) set_env("STRATA_I8_TM", value.c_str());
        else {
#ifdef _WIN32
            _putenv_s("STRATA_I8_TM", "");
#else
            unsetenv("STRATA_I8_TM");
#endif
        }
    }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

uint64_t hash_bits(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        h = (h ^ u) * 1099511628211ull;
    }
    return h;
}

// The prompt path's call for a layer the CPU share took experts of (include/strata/prefill/share_own_rule.hpp): the GPU's experts sit in the first `rows_local` rows of the layer's
// rows in groups of 16, the CPU's experts' rows are the LAST block [rows_local, cap) of the layer's output and nobody on the GPU writes them.  Each group is one launch exactly as
// i8grp::run makes it: bounds relative to the group's first row r0, the entry-to-place table the identity from there, the rows' tokens src + r0, the scratch at r0 * (2 * FF) floats,
// the output at out + r0 * H.  Checked against native_expert_grouped on the same layout: the GPU rows are finite and agree (relative RMS under 5e-3), the CPU block is untouched
// (the 0xFF pattern) in both, and a second run gives the same bits.
void check_carved(const Setup& S, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng, int tm, int& bad, double& worst, int& calls) {
    const int E = 20;   // experts of the GPU's part (some with no rows)
    std::uniform_int_distribution<int> cnt_d(0, 14), tk(0, S.T - 1);
    std::vector<int> order, cnt(E), off(E);
    int rows_local = 0;
    for (int e = 0; e < E; ++e) {
        cnt[(size_t) e] = cnt_d(rng);
        off[(size_t) e] = rows_local;
        rows_local += cnt[(size_t) e];
        if (cnt[(size_t) e] > 0) order.push_back(e);
    }
    const int rows_cpu = std::min(S.cap - rows_local, 57);   // the CPU's block after them
    if (rows_cpu <= 0 || order.empty()) return;
    const size_t gu_row = (size_t) 2 * FF;
    uint8_t* scr_i8 = dalloc<uint8_t>((size_t) S.cap * gu_row * 4);
    uint8_t* scr_ref = dalloc<uint8_t>(k::native_expert_scratch_bytes(S.cap, FF));
    float* out_i8 = dalloc<float>((size_t) S.cap * (size_t) H);
    float* out_ref = dalloc<float>((size_t) S.cap * (size_t) H);
    std::vector<int32_t> ident((size_t) S.cap), tok_h((size_t) S.cap);
    std::iota(ident.begin(), ident.end(), 0);
    for (auto& t : tok_h) t = tk(rng);
    int32_t* d_ident = dalloc<int32_t>((size_t) S.cap);
    int32_t* d_tok = dalloc<int32_t>((size_t) S.cap);
    ck(cudaMemcpyAsync(d_ident, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice, s), "ident");
    ck(cudaMemcpyAsync(d_tok, tok_h.data(), tok_h.size() * 4, cudaMemcpyHostToDevice, s), "tok");
    ck(cudaStreamSynchronize(s), "carved init h2d");
    std::vector<std::vector<float>> got(2);   // two runs of the i8 side
    std::vector<float> ref_h;
    for (int pass = 0; pass < 3; ++pass) {   // 0, 1: the int8 kernel (twice), 2: the grouped reference
        const bool i8 = pass < 2;
        set_env("STRATA_I8_RDNA2", pass == 1 ? "1" : "0");
        float* out = i8 ? out_i8 : out_ref;
        ck(cudaMemsetAsync(out, 0xFF, (size_t) S.cap * (size_t) H * 4, s), "memset out");
        ck(cudaMemsetAsync(i8 ? scr_i8 : scr_ref, pass == 1 ? 0x7F : 0, i8 ? (size_t) S.cap * gu_row * 4 : k::native_expert_scratch_bytes(S.cap, FF), s), "memset scr");
        ck(cudaStreamSynchronize(s), "memset sync");
        for (size_t a = 0; a < order.size(); a += 16) {
            const size_t b = std::min(order.size(), a + 16);
            const int ne = (int) (b - a);
            const int r0 = off[(size_t) order[a]];
            const int nr = off[(size_t) order[b - 1]] + cnt[(size_t) order[b - 1]] - r0;
            std::vector<unsigned long long> p((size_t) ne);
            std::vector<int32_t> st((size_t) ne + 1);
            for (int i = 0; i < ne; ++i) {
                p[(size_t) i] = (unsigned long long) (S.blobs + S.slot * (size_t) (order[a + (size_t) i] % S.n_blobs));
                st[(size_t) i] = off[(size_t) order[a + (size_t) i]] - r0;
            }
            st[(size_t) ne] = nr;
            ck(cudaMemcpyAsync(S.ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice, s), "ptr");
            ck(cudaMemcpyAsync(S.start, st.data(), st.size() * 4, cudaMemcpyHostToDevice, s), "start");
            ck(cudaMemcpyAsync(S.n, &ne, 4, cudaMemcpyHostToDevice, s), "n");
            ck(cudaStreamSynchronize(s), "carved chunk h2d");
            if (i8) k::native_expert_i8(S.L, S.ptr, S.start, S.n, d_ident, d_tok + r0, ne, nr, S.xq8, scr_i8 + (size_t) r0 * gu_row * 4, out + (size_t) r0 * (size_t) H, s);
            else k::native_expert_grouped(S.L, S.ptr, S.start, S.n, d_ident, d_tok + r0, ne, nr, S.xq, scr_ref, out + (size_t) r0 * (size_t) H, s, 0);
            ck(cudaStreamSynchronize(s), "carved sync");
        }
        std::vector<float> o((size_t) S.cap * (size_t) H);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "carved out");
        if (i8) got[(size_t) pass] = std::move(o); else ref_h = std::move(o);
    }
    ++calls;
    bool fail = false;
    if (!same_bits(got[0], got[1])) { std::printf("  carved tm %d: RDNA2 unpack changed the bits  FAIL\n", tm); fail = true; }
    double e2 = 0, r2 = 0;
    for (int r = 0; r < S.cap && !fail; ++r)
        for (int64_t col = 0; col < H; ++col) {
            const size_t i = (size_t) r * (size_t) H + (size_t) col;
            uint32_t ua, ur;
            std::memcpy(&ua, &got[0][i], 4);
            std::memcpy(&ur, &ref_h[i], 4);
            if (r >= rows_local) {   // the CPU's block: nobody wrote it
                if (ua != 0xFFFFFFFFu || ur != 0xFFFFFFFFu) { std::printf("  carved tm %d: row %d of the CPU's block was written  FAIL\n", tm, r); fail = true; break; }
                continue;
            }
            if (!std::isfinite(got[0][i])) { std::printf("  carved tm %d: row %d col %lld is not finite  FAIL\n", tm, r, (long long) col); fail = true; break; }
            const double d = (double) got[0][i] - (double) ref_h[i];
            e2 += d * d;
            r2 += (double) ref_h[i] * (double) ref_h[i];
        }
    const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    worst = std::max(worst, rel);
    if (!fail && r2 == 0) { std::printf("  carved tm %d: nothing was written  FAIL\n", tm); fail = true; }
    if (!fail && rel > 5e-3) { std::printf("  carved tm %d: relative RMS against grouped %.3e > 5e-3  FAIL\n", tm, rel); fail = true; }
    bad += fail;
    cudaFree(scr_i8); cudaFree(scr_ref); cudaFree(out_i8); cudaFree(out_ref); cudaFree(d_ident); cudaFree(d_tok);
}

void check(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    const int tokens = 40, kpt = 8;   // cap 320 entries
    // A pair the device does not cover (its smallest tile does not fit the shared memory per block, or the layout is out of range) is skipped, not an error;
    // the earlier pass of another pair may have left a pretended limit in the environment, so ask with the device's own.
#ifdef _WIN32
    _putenv_s("STRATA_I8_SMEM_LIMIT", "0");
#else
    setenv("STRATA_I8_SMEM_LIMIT", "0", 1);
#endif
    if (!k::native_expert_i8_supported(k::native_expert_layout(gu, dt, H, FF))) {
        std::printf("%-8s/%-7s %5lld x %4lld  skipped: not covered on this device\n", name_of(gu), name_of(dt), (long long) H, (long long) FF);
        ++g_skipped;
        return;
    }
    ++g_run;
    Setup S(gu, dt, H, FF, tokens, kpt, 12, rng, s);
    const std::vector<std::vector<int>> plans = {
        {},                                                // no groups at all
        {1, 0, 31, 32, 33},                                // zero-entry group in the middle
        {47, 48, 49, 0, 63, 64, 65},
        {130, 5},
        {64, 64, 64, 64, 64},
        {200, 5, 63, 0, 33},                               // a group of two 128-entry tiles (the second one partly empty)
        {128, 129, 17},
    };
    int calls = 0, bad = 0;
    double worst = 0;
    // (tile code, shared-memory limit to pretend: 0 = the device's own).  Tile code 8 is variant B (128 entries); with a 48 KB limit (a Pascal card) the
    // call must fall to a tile that fits, or the format is unsupported there (then the pass is skipped).
    for (const auto& tl : std::vector<std::pair<int, int>>{{2, 0}, {3, 0}, {4, 0}, {8, 0}, {8, 49152}, {4, 49152}}) {
        const int tm = tl.first;
#ifdef _WIN32
        _putenv_s("STRATA_I8_TM", std::to_string(tm).c_str());
        _putenv_s("STRATA_I8_SMEM_LIMIT", std::to_string(tl.second).c_str());
#else
        setenv("STRATA_I8_TM", std::to_string(tm).c_str(), 1);
        setenv("STRATA_I8_SMEM_LIMIT", std::to_string(tl.second).c_str(), 1);
#endif
        if (tl.second && !k::native_expert_i8_supported(S.L)) continue;
        for (const int base : {0, 9}) {
            for (const auto& sizes : plans) {
                int total = 0;
                for (int m : sizes) total += m;
                if (base + total > S.cap) continue;
                S.plan_sizes(sizes, base, rng, s);
                set_env("STRATA_I8_N8", "0");   // the 16-entry slices: the reference of the bit check below, whatever the class default is
                const auto ref = S.result(false, 0x00, s);
                set_env("STRATA_I8_RDNA2", "0");
                const auto a = S.result(true, 0x00, s);
                const auto b = S.result(true, 0x7F, s);
                const auto c = S.result(true, 0x00, s);
                const int base_tile = k::native_expert_i8_last_launch().tile;
                ++calls;
                bool fail = false;
                if (hash_bits(a) != hash_bits(b) || hash_bits(a) != hash_bits(c)) { std::printf("  tm %d base %d: the bits changed between runs  FAIL\n", tm, base); fail = true; }
                set_env("STRATA_I8_RDNA2", "1");
                const auto r2_exact = S.result(true, 0x7F, s);
                set_env("STRATA_I8_RDNA2", "0");
                if (!same_bits(a, r2_exact)) { std::printf("  tm %d base %d: RDNA2 unpack changed the bits  FAIL\n", tm, base); fail = true; }
                // The production flag must preserve every result, and must not
                // change unsupported formats or a prior smaller/fallback tile.
                const bool single_type = (gu == 18 || gu == 21) && (dt == 20 || dt == 42);
                std::vector<float> normal_single[2];
                int normal_tile[2] = {};
                for (const int unpack : {0, 1}) {
                    set_env("STRATA_I8_RDNA2", unpack ? "1" : "0");
                    set_env("STRATA_I8_RDNA2_SINGLE", "1");
                    normal_single[unpack] = S.result(true, 0x7F, s);
                    normal_tile[unpack] = k::native_expert_i8_last_launch().tile;
                    set_env("STRATA_I8_RDNA2_SINGLE", "0");
                    if (!same_bits(a, normal_single[unpack]) ||
                        ((!single_type || base_tile != 8) && normal_tile[unpack] != base_tile)) {
                        std::printf("  tm %d base %d unpack %d: normal single flag changed bits/unsupported tile FAIL\n", tm, base, unpack);
                        fail = true;
                    }
                }
                set_env("STRATA_I8_RDNA2", "0");
                if (tm == 8 && single_type) {
                    // Includes empty groups, 63/64/65 and 128/129 tails, offset
                    // entry ranges, shuffled destinations and stale scratch.
                    for (const int candidate_tm : {9, 10}) {
                        set_env("STRATA_I8_TM", std::to_string(candidate_tm).c_str());
                        for (const int unpack : {0, 1}) {
                            set_env("STRATA_I8_RDNA2", unpack ? "1" : "0");
                            const auto candidate = S.result(true, 0x7F, s);
                            if (candidate_tm == 10 && (!same_bits(normal_single[unpack], candidate) ||
                                normal_tile[unpack] != k::native_expert_i8_last_launch().tile)) {
                                std::printf("  tm %d base %d unpack %d: normal single flag differs from diagnostic 10 FAIL\n", tm, base, unpack);
                                fail = true;
                            }
                            if (!same_bits(a, candidate)) {
                                std::printf("  tm %d vs %d base %d unpack %d: diagnostic tile changed the bits  FAIL\n",
                                            tm, candidate_tm, base, unpack);
                                fail = true;
                            }
                        }
                    }
                    set_env("STRATA_I8_TM", std::to_string(tm).c_str());
                    set_env("STRATA_I8_RDNA2", "0");
                }
                const bool p5_type = (gu == 16 || gu == 17 || gu == 18 || gu == 21 || gu == 22) && (dt == 20 || dt == 42);
                if (tm == 8 && p5_type && tl.second == 0) {
                    bool rdna2_card = false;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                    cudaDeviceProp prop{};
                    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                        rdna2_card = std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 ||
                                     std::strncmp(prop.gcnArchName, "gfx1031", 7) == 0 ||
                                     std::strncmp(prop.gcnArchName, "gfx1032", 7) == 0;
                    }
#endif
                    const bool b_ok = (H % 128 == 0) && (FF % 64 == 0);
                    for (const int candidate_tm : {10, 11, 12, 13}) {
                        set_env("STRATA_I8_TM", std::to_string(candidate_tm).c_str());
                        for (const int unpack : {0, 1}) {
                            set_env("STRATA_I8_RDNA2", unpack ? "1" : "0");
                            const auto candidate = S.result(true, 0x7F, s);
                            const auto last_c = k::native_expert_i8_last_launch();
                            if (!same_bits(a, candidate)) {
                                std::printf("  tm %d vs %d base %d unpack %d: P5 diagnostic tile changed the bits  FAIL\n",
                                            tm, candidate_tm, base, unpack);
                                fail = true;
                            }
                            if (rdna2_card && b_ok && (candidate_tm == 11 || candidate_tm == 12 || candidate_tm == 13)) {
                                const int exp_gu_c = (candidate_tm == 13 && gu != 22) ? 10 : candidate_tm;
                                const int exp_dn_c = (candidate_tm == 13) ? 10 : candidate_tm;
                                if (last_c.gu_tile != exp_gu_c || last_c.down_tile != exp_dn_c) {
                                    std::printf("  P5 diagnostic TM=%d mismatch (%s/%s unpack=%d): got %d/%d expected %d/%d  FAIL\n",
                                                candidate_tm, name_of(gu), name_of(dt), unpack,
                                                last_c.gu_tile, last_c.down_tile, exp_gu_c, exp_dn_c);
                                    fail = true;
                                }
                            }
                        }
                    }
                    set_env("STRATA_I8_RDNA2", "0");
                    if (base == 0 && sizes.size() == 5 && sizes[0] == 64) {
                        for (const int grp_cnt : {10, 7, 4, 2}) {   // S.cap=320 -> avg = 32, 45, 80, 160; plan exact grp_cnt groups summing to S.cap
                            std::vector<int> grp_sizes((size_t) grp_cnt, S.cap / grp_cnt);
                            for (int rem = 0; rem < S.cap % grp_cnt; ++rem) ++grp_sizes[(size_t) rem];
                            S.plan_sizes(grp_sizes, 0, rng);
                            set_env("STRATA_I8_TM", "0");
                            set_env("STRATA_I8_RDNA2", "0");
                            set_env("STRATA_I8_RDNA2_P5", "0");
                            const auto ref_auto = S.result(true, 0x00, s, grp_cnt);
                            for (const int unpack : {0, 1}) {
                                set_env("STRATA_I8_RDNA2", unpack ? "1" : "0");
                                set_env("STRATA_I8_RDNA2_P5", "1");
                                const auto p5_auto = S.result(true, 0x7F, s, grp_cnt);
                                const auto last = k::native_expert_i8_last_launch();
                                if (!same_bits(ref_auto, p5_auto)) {
                                    std::printf("  tm %d grp_cnt %d unpack %d: STRATA_I8_RDNA2_P5=1 changed the bits  FAIL\n",
                                                tm, grp_cnt, unpack);
                                    fail = true;
                                }
                                if (rdna2_card && b_ok) {
                                    const int avg = S.cap / grp_cnt;
                                    const int exp_gu = avg >= 96 ? (gu == 22 ? 13 : 10)
                                                                 : (avg >= ((gu == 17 || gu == 22) ? 32 : 40) ? 12 : 2);
                                    const int exp_dn = avg >= 96 ? 10 : exp_gu;
                                    if (last.gu_tile != exp_gu || last.down_tile != exp_dn) {
                                        std::printf("  P5 auto dispatch mismatch (%s/%s avg=%d unpack=%d): got %d/%d expected %d/%d  FAIL\n",
                                                    name_of(gu), name_of(dt), avg, unpack,
                                                    last.gu_tile, last.down_tile, exp_gu, exp_dn);
                                        fail = true;
                                    }
                                }
                            }
                        }
                        // Restore `S` to the outer loop's `sizes`/`base` plan for the subsequent active-row RMS check below!
                        S.plan_sizes(sizes, base, rng);
                    }
                    set_env("STRATA_I8_RDNA2", "0");
                    set_env("STRATA_I8_RDNA2_P5", "0");
                    set_env("STRATA_I8_TM", std::to_string(tm).c_str());
                }
                if (tm <= 4) {   // tile codes 2-4 also run as 8-entry slices (STRATA_I8_N8=1): the same terms in the same order, so the same bits
                    set_env("STRATA_I8_N8", "1");
                    const auto d8 = S.result(true, 0x7F, s);
                    set_env("STRATA_I8_RDNA2", "1");
                    const auto d8_r2 = S.result(true, 0x7F, s);
                    set_env("STRATA_I8_RDNA2", "0");
                    set_env("STRATA_I8_N8", "0");
                    if (!same_bits(a, d8_r2)) { std::printf("  tm %d base %d: RDNA2 N8 unpack changed the bits  FAIL\n", tm, base); fail = true; }
                    if (hash_bits(a) != hash_bits(d8)) { std::printf("  tm %d base %d: 8-entry slices (N8) changed the bits  FAIL\n", tm, base); fail = true; }
                }
                std::vector<char> active((size_t) S.cap, 0);
                for (int e = S.active_lo; e < S.active_hi; ++e) active[(size_t) S.dst_h[(size_t) e]] = 1;
                double e2 = 0, r2 = 0;
                for (int r = 0; r < S.cap && !fail; ++r) {
                    for (int64_t col = 0; col < H; ++col) {
                        const size_t i = (size_t) r * (size_t) H + (size_t) col;
                        uint32_t ua;
                        std::memcpy(&ua, &a[i], 4);
                        if (!active[(size_t) r]) {
                            if (ua != 0xFFFFFFFFu) { std::printf("  tm %d: row %d (no entry) was written  FAIL\n", tm, r); fail = true; break; }
                            continue;
                        }
                        if (!std::isfinite(a[i])) { std::printf("  tm %d: row %d col %lld is not finite  FAIL\n", tm, r, (long long) col); fail = true; break; }
                        const double d = (double) a[i] - (double) ref[i];
                        e2 += d * d;
                        r2 += (double) ref[i] * (double) ref[i];
                    }
                }
                const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 0;
                worst = std::max(worst, rel);
                if (!fail && (r2 == 0 && total > 0)) {
                    double mr = 0, ma = 0;
                    size_t nzr = 0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        if (std::isfinite(ref[i])) mr = std::max(mr, (double) std::fabs(ref[i]));
                        if (std::isfinite(a[i])) ma = std::max(ma, (double) std::fabs(a[i]));
                        nzr += ref[i] != 0.0f && std::isfinite(ref[i]);
                    }
                    std::printf("  tm %d base %d: nothing was written  FAIL (entries %d, active rows %d; max |grouped| %.3e, max |i8| %.3e, non-zero finite grouped %zu)\n", tm, base,
                                total, (int) std::count(active.begin(), active.end(), (char) 1), mr, ma, nzr);
                    fail = true;
                }
                if (!fail && rel > 5e-3) { std::printf("  tm %d base %d: relative RMS against grouped %.3e > 5e-3  FAIL\n", tm, base, rel); fail = true; }
                bad += fail;
            }
        }
    }
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    for (const int tm : {2, 3, 4, 8}) {   // the carved layer of a CPU share (check_carved), the device's own limit
        set_env("STRATA_I8_TM", std::to_string(tm).c_str());
        check_carved(S, H, FF, s, rng, tm, bad, worst, calls);
    }
    std::printf("%-8s/%-7s %5lld x %4lld  %d calls: %s (worst relative RMS against grouped %.3e)\n", name_of(gu), name_of(dt), (long long) H,
                (long long) FF, calls, bad ? "FAIL" : "ok", worst);
    g_fail += bad;
}

// Hot synthetic expert tiles only: all weights and activations are generated in RAM, uploaded once,
// then the exact same buffers are timed in A B B A order.  Event timing includes all three OWN-I8
// launches, but excludes generation, transfers, and output validation.  The working set is reported.
void bench_rdna2(cudaStream_t s) {
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    set_env("STRATA_I8_TM", "0");
    set_env("STRATA_I8_N8", "-1");
    std::mt19937 rng(20261127);
    constexpr int groups = 16, warm = 8, iters = 40, rounds = 3;
    std::printf("RDNA2 OWN-I8: default tile, %d groups, %d x ABBA, %d calls/arm; byte-exact required\n", groups, rounds, iters);
    for (const auto& types : std::vector<std::pair<int, int>>{{18, 42}, {18, 20}, {21, 42}, {22, 42}, {23, 20}, {42, 42}}) {
        const auto layout = k::native_expert_layout(types.first, types.second, 2560, 640);
        if (!k::native_expert_i8_supported(layout)) { ++g_skipped; continue; }
        for (const int rows : {32, 64, 128, 320}) {
            Setup S(types.first, types.second, 2560, 640, groups * rows / 8, 8, groups, rng, s);
            S.plan_sizes(std::vector<int>(groups, rows), 0, rng);
            set_env("STRATA_I8_RDNA2", "0");
            const auto a = S.result(true, 0, s, groups);
            const auto resource_a = k::native_expert_i8_last_launch();
            set_env("STRATA_I8_RDNA2", "1");
            const auto b = S.result(true, 0x7F, s, groups);
            const auto resource_b = k::native_expert_i8_last_launch();
            const bool exact = same_bits(a, b);
            ++g_run;
            if (!exact) {
                std::printf("%-8s/%-7s rows/expert=%3d: byte parity FAIL\n", name_of(types.first), name_of(types.second), rows);
                ++g_fail;
                continue;
            }
            auto call = [&] {
                k::native_expert_i8(S.L, S.ptr, S.start, S.n, S.dst, S.tok, groups, S.cap, S.xq8, S.scr, S.out, s);
            };
            cudaEvent_t begin, end;
            ck(cudaEventCreate(&begin), "event begin");
            ck(cudaEventCreate(&end), "event end");
            double total[2] = {};
            int count[2] = {};
            for (int round = 0; round < rounds; ++round) {
                for (const int mode : {0, 1, 1, 0}) {
                    set_env("STRATA_I8_RDNA2", mode ? "1" : "0");
                    for (int i = 0; i < warm; ++i) call();
                    ck(cudaEventRecord(begin, s), "event start");
                    for (int i = 0; i < iters; ++i) call();
                    ck(cudaEventRecord(end, s), "event end");
                    ck(cudaEventSynchronize(end), "event wait");
                    float ms = 0;
                    ck(cudaEventElapsedTime(&ms, begin, end), "event elapsed");
                    total[mode] += (double) ms / iters;
                    ++count[mode];
                }
            }
            const auto launch = k::native_expert_i8_last_launch();
            const double base = total[0] / count[0], candidate = total[1] / count[1];
            std::printf("%-8s/%-7s rows/expert=%3d entries=%4d weights=%.2f MiB tile=%d: base=%.4f ms rdna2=%.4f ms speedup=%.4fx exact=PASS\n",
                        name_of(types.first), name_of(types.second), rows, S.cap, S.slot * (double) groups / (1024.0 * 1024.0),
                        launch.tile, base, candidate, base / candidate);
            const auto print_resources = [](const char* name, const k::NativeExpertI8Launch& launch) {
                const auto& gu = launch.gu_resources;
                const auto& down = launch.down_resources;
                std::printf("  %s resources: GU regs=%d private=%zu staticLDS=%zu dynamicLDS=%zu blocks=%d query=%d/%d; "
                            "Down regs=%d private=%zu staticLDS=%zu dynamicLDS=%zu blocks=%d query=%d/%d\n",
                            name, gu.num_regs, gu.local_bytes, gu.static_shared_bytes, launch.gu_bytes, gu.active_blocks,
                            gu.attr_error, gu.occupancy_error, down.num_regs, down.local_bytes, down.static_shared_bytes,
                            launch.down_bytes, down.active_blocks, down.attr_error, down.occupancy_error);
            };
            print_resources("base", resource_a);
            print_resources("rdna2", resource_b);
            ck(cudaEventDestroy(begin), "event destroy");
            ck(cudaEventDestroy(end), "event destroy");
        }
    }
    set_env("STRATA_I8_RDNA2", "0");
}

// Tile shape alone, once with the old unpack and once with the V3 unpack.
// Both arms use the same allocated weights, routes and activations.
void bench_rdna2_tile(cudaStream_t s, bool single = false, int groups = 16) {
    const I8TileEnvRestore restore_tm;
    const int candidate_tm = single ? 10 : 9;
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    set_env("STRATA_I8_TM", "8");   // explicit 8 vs 9/10; do not compare a different auto tile
    set_env("STRATA_I8_N8", "-1");
    std::mt19937 rng(20261128);
    constexpr int warm = 8, iters = 40, rounds = 3;
    if (groups != 16 && !(single && groups == 128)) {
        std::fprintf(stderr, "bounded single-buffer bench permits only 16 or 128 groups\n"); ++g_fail; return;
    }
    const std::vector<int> row_counts = groups == 128 ? std::vector<int>{320} : std::vector<int>{96, 128, 320};
    std::printf("RDNA2 OWN-I8 %s: %d groups, %d x ABBA, %d calls/arm; explicit TM=8 vs %d, unpack held fixed per pair\n",
                single ? "128x128 single buffer" : "64x64 tile", groups, rounds, iters, candidate_tm);
    std::vector<std::pair<int, int>> pairs{{18, 42}, {18, 20}, {21, 42}};
    if (single) pairs.emplace_back(21, 20);   // completes actual model coverage of all 19 eligible layers
    for (const auto& types : pairs) {
        for (const int rows : row_counts) {
            const auto L = k::native_expert_layout(types.first, types.second, 2560, 640);
            const size_t entries = (size_t) groups * rows;
            const size_t output_bytes = entries * 2560 * sizeof(float);
            // Three simultaneous parity images at most; source activations and
            // per-expert generation buffers are conservatively added, though the
            // constructor frees those before parity. Never allocate cache pressure.
            const size_t host_bound = 3 * output_bytes + entries / 8 * 2560 * sizeof(float) +
                4 * L.bytes + entries * 32 + 8 * 1024 * 1024;
            if (host_bound > (size_t) 1536 * 1024 * 1024) {
                std::fprintf(stderr, "synthetic host bound exceeds 1.5 GiB\n"); ++g_fail; return;
            }
            Setup S(types.first, types.second, 2560, 640, groups * rows / 8, 8, groups, rng, s);
            const size_t gpu_bytes = S.slot * groups + 2 * entries / 8 * (2560 / 32) * 36 +
                S.scr_bytes + output_bytes + entries * 20 + 4096;
            std::printf("  fixture %s/%s groups=%d rows=%d: weights=%.2f MiB host_bound=%.2f MiB GPU_buffers=%.2f MiB\n",
                        name_of(types.first), name_of(types.second), groups, rows,
                        S.slot * (double) groups / (1024 * 1024), host_bound / (1024.0 * 1024), gpu_bytes / (1024.0 * 1024));
            S.plan_sizes(std::vector<int>(groups, rows), 0, rng);
            for (const int unpack : {0, 1}) {
                set_env("STRATA_I8_RDNA2", unpack ? "1" : "0");
                set_env("STRATA_I8_TM", "8");
                const auto a = S.result(true, 0, s, groups);
                const auto ra = k::native_expert_i8_last_launch();
                set_env("STRATA_I8_TM", std::to_string(candidate_tm).c_str());
                const auto b = S.result(true, 0x7F, s, groups);
                const auto rb = k::native_expert_i8_last_launch();
                if (ra.tile != 8 || rb.tile != candidate_tm) {
                    std::printf("%-8s/%-7s rows/expert=%3d unpack=%d: explicit 8/%d unavailable (got %d/%d), SKIP\n",
                                name_of(types.first), name_of(types.second), rows, unpack, candidate_tm, ra.tile, rb.tile);
                    ++g_skipped;
                    continue;
                }
                ++g_run;
                if (!same_bits(a, b)) {
                    std::printf("%-8s/%-7s rows/expert=%3d unpack=%d: TM=%d byte parity FAIL\n",
                                name_of(types.first), name_of(types.second), rows, unpack, candidate_tm);
                    ++g_fail;
                    continue;
                }
                if (single) {
                    // At these >=96-entry shapes, production auto resolves to 8.
                    // Verify the normal opt-in selects exactly diagnostic 10.
                    set_env("STRATA_I8_TM", "0");
                    set_env("STRATA_I8_RDNA2_SINGLE", "1");
                    const auto normal = S.result(true, 0x7F, s, groups);
                    const auto normal_launch = k::native_expert_i8_last_launch();
                    set_env("STRATA_I8_RDNA2_SINGLE", "0");
                    set_env("STRATA_I8_TM", "10");
                    if (normal_launch.tile != 10 || !same_bits(b, normal)) {
                        std::printf("%-8s/%-7s rows/expert=%3d unpack=%d: normal single flag differs from diagnostic 10 FAIL\n",
                                    name_of(types.first), name_of(types.second), rows, unpack);
                        ++g_fail;
                        continue;
                    }
                }
                auto call = [&] {
                    k::native_expert_i8(S.L, S.ptr, S.start, S.n, S.dst, S.tok, groups, S.cap, S.xq8, S.scr, S.out, s);
                };
                cudaEvent_t begin, end;
                ck(cudaEventCreate(&begin), "tile event begin");
                ck(cudaEventCreate(&end), "tile event end");
                double total[2] = {};
                int count[2] = {};
                for (int round = 0; round < rounds; ++round) {
                    for (const int mode : {0, 1, 1, 0}) {
                        set_env("STRATA_I8_TM", mode ? std::to_string(candidate_tm).c_str() : "8");
                        for (int i = 0; i < warm; ++i) call();
                        ck(cudaEventRecord(begin, s), "tile event start");
                        for (int i = 0; i < iters; ++i) call();
                        ck(cudaEventRecord(end, s), "tile event end");
                        ck(cudaEventSynchronize(end), "tile event wait");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, begin, end), "tile event elapsed");
                        total[mode] += (double) ms / iters;
                        ++count[mode];
                    }
                }
                const double base = total[0] / count[0], candidate = total[1] / count[1];
                std::printf("%-8s/%-7s rows/expert=%3d entries=%4d unpack=%d tile=%d/%d: base=%.4f ms candidate=%.4f ms speedup=%.4fx exact=PASS\n",
                            name_of(types.first), name_of(types.second), rows, S.cap, unpack, ra.tile, rb.tile,
                            base, candidate, base / candidate);
                const auto resources = [](const char* name, const k::NativeExpertI8Launch& l) {
                    const auto& g = l.gu_resources; const auto& d = l.down_resources;
                    std::printf("  %s: GU regs=%d private=%zu LDS=%zu blocks=%d query=%d/%d; Down regs=%d private=%zu LDS=%zu blocks=%d query=%d/%d\n",
                                name, g.num_regs, g.local_bytes, l.gu_bytes, g.active_blocks, g.attr_error, g.occupancy_error,
                                d.num_regs, d.local_bytes, l.down_bytes, d.active_blocks, d.attr_error, d.occupancy_error);
                };
                resources("base", ra); resources(single ? "single" : "small", rb);
                ck(cudaEventDestroy(begin), "tile event destroy");
                ck(cudaEventDestroy(end), "tile event destroy");
                std::fflush(stdout);
            }
        }
    }
    set_env("STRATA_I8_RDNA2", "0");
}

// One tiny synthetic invocation per arm registers the existing kernel pointers.
// Subsequent half-LDS occupancy queries never launch with the hypothetical size.
void probe_rdna2_resources(cudaStream_t s) {
    const I8TileEnvRestore restore_tm;
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    set_env("STRATA_I8_TM", "8");
    set_env("STRATA_I8_N8", "-1");
    std::mt19937 rng(20261129);
    constexpr int groups = 2, rows = 128;
    std::printf("RDNA2 resource feasibility: no timing loops; half-LDS is a query only\n");
    for (const auto& types : std::vector<std::pair<int, int>>{{18, 42}, {21, 20}}) {
        Setup S(types.first, types.second, 2560, 640, groups * rows / 8, 8, groups, rng, s);
        S.plan_sizes(std::vector<int>(groups, rows), 0, rng);
        std::vector<float> ref;
        for (const int unpack : {0, 1}) {
            set_env("STRATA_I8_RDNA2", unpack ? "1" : "0");
            for (const int tile : {8, 9, 10}) {
                set_env("STRATA_I8_TM", std::to_string(tile).c_str());
                const auto y = S.result(true, 0x7F, s, groups);
                const auto launch = k::native_expert_i8_last_launch();
                if (ref.empty()) ref = y;
                const bool exact = same_bits(ref, y);
                if (!exact) ++g_fail;
                const auto print = [&](const char* role, const k::NativeExpertI8Resources& r, size_t bytes) {
                    std::printf("%-8s/%-7s unpack=%d tile=%d %s: regs=%d private=%zu staticLDS=%zu dynamicLDS=%zu blocks=%d query=%d/%d "
                                "singleBufferLDS=%zu sameKernelBlocks=%d hypotheticalQuery=%d exact=%s\n",
                                name_of(types.first), name_of(types.second), unpack, launch.tile, role,
                                r.num_regs, r.local_bytes, r.static_shared_bytes, bytes, r.active_blocks,
                                r.attr_error, r.occupancy_error, r.half_lds_bytes, r.half_lds_active_blocks,
                                r.half_lds_occupancy_error, exact ? "PASS" : "FAIL");
                    if (r.attr_error == -1) { ++g_skipped; return; }
                    ++g_run;
                    if (r.attr_error != 0 || r.occupancy_error != 0 ||
                        (launch.tile == 8 && r.half_lds_occupancy_error != 0)) ++g_fail;
                };
                print("GU", launch.gu_resources, launch.gu_bytes);
                print("Down", launch.down_resources, launch.down_bytes);
            }
        }
    }
    set_env("STRATA_I8_RDNA2", "0");
}

void bench_rdna2_p5(cudaStream_t s, int groups = 16) {
    const I8TileEnvRestore restore_tm;
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    set_env("STRATA_I8_N8", "-1");
    set_env("STRATA_I8_RDNA2", "0");
    std::mt19937 rng(20261130);
    constexpr int warm = 6, iters = 30, rounds = 2;
    const std::vector<int> row_counts = groups == 128 ? std::vector<int>{64, 80, 320} : std::vector<int>{32, 48, 64, 80, 128, 320};
    const std::vector<std::pair<int, int>> pairs{
        {16, 42}, {16, 20}, {17, 42}, {17, 20}, {18, 42}, {18, 20}, {21, 42}, {21, 20}, {22, 42}, {22, 20}
    };
    std::printf("RDNA2 OWN-I8 P5 full-format bench: %d groups, %d x ABBA, %d calls/arm; byte-exact required\n",
                groups, rounds, iters);
    for (const auto& types : pairs) {
        for (const int rows : row_counts) {
            Setup S(types.first, types.second, 2560, 640, std::max(1, groups * rows / 8), 8, groups, rng, s);
            S.plan_sizes(std::vector<int>(groups, rows), 0, rng);
            // Baseline P4 auto (STRATA_I8_RDNA2_SINGLE=1, STRATA_I8_RDNA2_P5=0)
            set_env("STRATA_I8_TM", "0");
            set_env("STRATA_I8_RDNA2_SINGLE", "1");
            set_env("STRATA_I8_RDNA2_P5", "0");
            const auto ref = S.result(true, 0, s, groups);
            const auto r_ref = k::native_expert_i8_last_launch();

            // Check TM=11 (128x64 double), TM=12 (128x64 single), and P5 auto
            const std::vector<int> cands = rows < 96 ? std::vector<int>{11, 12, 0} : std::vector<int>{0};
            for (const int cand_tm : cands) {
                if (cand_tm > 0) {
                    set_env("STRATA_I8_RDNA2_P5", "0");
                    set_env("STRATA_I8_TM", std::to_string(cand_tm).c_str());
                } else {
                    set_env("STRATA_I8_TM", "0");
                    set_env("STRATA_I8_RDNA2_P5", "1");
                }
                const auto y = S.result(true, 0x7F, s, groups);
                const auto r_cand = k::native_expert_i8_last_launch();
                ++g_run;
                if (!same_bits(ref, y)) {
                    std::printf("%-8s/%-7s rows=%3d cand=%d (tile %d): byte parity FAIL\n",
                                name_of(types.first), name_of(types.second), rows, cand_tm, r_cand.tile);
                    ++g_fail;
                    continue;
                }
                auto call = [&] {
                    k::native_expert_i8(S.L, S.ptr, S.start, S.n, S.dst, S.tok, groups, S.cap, S.xq8, S.scr, S.out, s);
                };
                cudaEvent_t begin, end;
                ck(cudaEventCreate(&begin), "p5 event begin");
                ck(cudaEventCreate(&end), "p5 event end");
                double total[2] = {};
                int count[2] = {};
                for (int round = 0; round < rounds; ++round) {
                    for (const int mode : {0, 1, 1, 0}) {
                        if (mode == 0) {
                            set_env("STRATA_I8_TM", "0");
                            set_env("STRATA_I8_RDNA2_SINGLE", "1");
                            set_env("STRATA_I8_RDNA2_P5", "0");
                        } else if (cand_tm > 0) {
                            set_env("STRATA_I8_RDNA2_P5", "0");
                            set_env("STRATA_I8_TM", std::to_string(cand_tm).c_str());
                        } else {
                            set_env("STRATA_I8_TM", "0");
                            set_env("STRATA_I8_RDNA2_SINGLE", "1");
                            set_env("STRATA_I8_RDNA2_P5", "1");
                        }
                        for (int i = 0; i < warm; ++i) call();
                        ck(cudaEventRecord(begin, s), "p5 event start");
                        for (int i = 0; i < iters; ++i) call();
                        ck(cudaEventRecord(end, s), "p5 event end");
                        ck(cudaEventSynchronize(end), "p5 event wait");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, begin, end), "p5 event elapsed");
                        total[mode] += (double) ms / iters;
                        ++count[mode];
                    }
                }
                const double base_ms = total[0] / count[0], cand_ms = total[1] / count[1];
                std::printf("%-8s/%-7s rows=%3d grp=%3d mode=%s tile=%d/%d->%d/%d: p4=%.4f ms cand=%.4f ms speedup=%.4fx (GU regs=%d/%d blks=%d/%d LDS=%zu/%zu) exact=PASS\n",
                            name_of(types.first), name_of(types.second), rows, groups,
                            cand_tm == 11 ? "TM11(db)" : cand_tm == 12 ? "TM12(sb)" : "P5_AUTO ",
                            r_ref.gu_tile, r_ref.down_tile, r_cand.gu_tile, r_cand.down_tile, base_ms, cand_ms, base_ms / cand_ms,
                            r_ref.gu_resources.num_regs, r_cand.gu_resources.num_regs,
                            r_ref.gu_resources.active_blocks, r_cand.gu_resources.active_blocks,
                            r_ref.gu_bytes, r_cand.gu_bytes);
                ck(cudaEventDestroy(begin), "p5 event destroy");
                ck(cudaEventDestroy(end), "p5 event destroy");
                std::fflush(stdout);
            }
        }
    }
    set_env("STRATA_I8_RDNA2_P5", "0");
    set_env("STRATA_I8_RDNA2_SINGLE", "0");
    set_env("STRATA_I8_TM", "0");
}

#include "native_i8_v4_bench.inc"

}  // namespace

int main(int argc, char** argv) {
    const I8TileEnvRestore restore_tm;
    set_env("STRATA_I8_RDNA2_SINGLE", "0");
    const bool bench = argc == 2 && std::strcmp(argv[1], "--rdna2-bench") == 0;
    const bool tile_bench = argc == 2 && std::strcmp(argv[1], "--rdna2-tile-bench") == 0;
    const bool resources = argc == 2 && std::strcmp(argv[1], "--rdna2-resources") == 0;
    const bool single_bench = argc >= 2 && std::strcmp(argv[1], "--rdna2-single-bench") == 0;
    const bool p5_bench = argc >= 2 && std::strcmp(argv[1], "--p5-bench") == 0;
    const bool v4_bench = argc >= 2 && std::strcmp(argv[1], "--v4-bench") == 0;
    const bool v4_parity = argc >= 2 && std::strcmp(argv[1], "--v4-parity") == 0;
    const bool v4_dma = argc == 2 && std::strcmp(argv[1], "--v4-dma-bench") == 0;
    const bool large_groups = (single_bench || p5_bench || v4_bench || v4_parity) && argc == 3 && std::strcmp(argv[2], "--groups=128") == 0;
    if (argc > 1 && ((!bench && !tile_bench && !resources && !single_bench && !p5_bench && !v4_bench && !v4_parity && !v4_dma) || (argc > 2 && !large_groups))) {
        std::fprintf(stderr, "usage: native_i8_parity [--rdna2-bench|--rdna2-tile-bench|--rdna2-resources|--rdna2-single-bench|--p5-bench|--v4-dma-bench|--v4-bench|--v4-parity [--groups=128]]\n"); return 2;
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no GPU device: skipped\n"); return 77; }
    {   // for the log: what the device reports (the call's own limit is one of its own to find: i8_smem_limit)
        int dev = 0, a = 0, b = 0, mj = 0, mn = 0;
        cudaGetDevice(&dev);
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        cudaDeviceGetAttribute(&a, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
#else
        cudaDeviceGetAttribute(&a, cudaDevAttrMaxSharedMemoryPerBlock, dev);
#endif
        cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev);
        cudaFree(nullptr);
        std::printf("device: sm_%d%d, shared memory per block %d bytes, opt-in %d bytes\n", mj, mn, a, b);
        // to stderr (the result lines on stdout stay the same on every card): the limit the call uses, and which sizes an empty kernel really launches with (1 yes, 0 refused,
        // -1 not available): 49152 = 48 KB, then the sizes the iteration-3 and later tiles of IQ2_S ask for (TM 2 / 3 / 4: 41,088 / 46,272 / 51,456 bytes; later sources 51,328 / 56,512 / 61,696)
        std::fprintf(stderr, "i8 shared-memory limit used by the call: %zu bytes\n", k::native_expert_i8_smem_limit());
        std::fprintf(stderr, "empty-kernel launch with dynamic shared memory:");
        for (const size_t sz : {(size_t) 41088, (size_t) 46272, (size_t) 49152, (size_t) 49408, (size_t) 51328, (size_t) 51456, (size_t) 56512, (size_t) 61696, (size_t) 65536})
            std::fprintf(stderr, " %zu %s", sz, k::native_expert_i8_probe_launch(sz) == 1 ? "ok" : k::native_expert_i8_probe_launch(sz) == 0 ? "REFUSED" : "n/a");
        std::fprintf(stderr, "\n");
    }
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    if (bench || tile_bench || resources || single_bench || p5_bench || v4_bench || v4_parity || v4_dma) {
        if (v4_dma) bench_rdna2_v4_dma(s);
        else if (v4_bench || v4_parity) bench_rdna2_v4(s, large_groups ? 128 : 16, v4_bench);
        else if (resources) probe_rdna2_resources(s);
        else if (p5_bench) bench_rdna2_p5(s, large_groups ? 128 : 16);
        else if (tile_bench || single_bench) bench_rdna2_tile(s, single_bench, large_groups ? 128 : 16);
        else bench_rdna2(s);
        ck(cudaStreamDestroy(s), "stream destroy");
        std::printf("%s: %s\n", resources ? "native_i8_rdna2_resources" : "native_i8_rdna2_bench", g_fail ? "FAILED" : "all exact");
        return g_fail ? 1 : g_run == 0 ? 77 : 0;
    }
    std::mt19937 rng(20261112);
    for (const int gu : {16, 17, 18, 21, 22})
        for (const int dt : {20, 42}) {
            check(gu, dt, 512, 256, s, rng);
            if (gu == 22 || dt == 42 || gu == 18) check(gu, dt, 2560, 640, s, rng);
        }
    // second wave: gate/up IQ4_XS, IQ1_M and Q2_0, down Q5_0 and Q8_0 (after the first-wave rows, so those lines keep their place)
    for (const auto& pr : std::vector<std::pair<int, int>>{{23, 20}, {23, 42}, {23, 6}, {19, 20}, {19, 42}, {19, 8}, {29, 20}, {29, 42}, {29, 8}, {16, 6}, {21, 8}, {22, 6}, {22, 8}, {42, 42}, {42, 20}, {42, 6}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2560, 640, s, rng);
    }
    // third wave: the K-quants Q4_K, Q5_K, Q6_K as gate/up and Q5_1 as down (the UD-Q4_K_XL / Q6_K_XL pairs and mixes of them with the earlier formats)
    for (const auto& pr : std::vector<std::pair<int, int>>{{12, 7}, {12, 8}, {13, 7}, {13, 8}, {14, 8}, {14, 7}, {12, 20}, {12, 42}, {13, 20}, {14, 20}, {14, 42}, {16, 7}, {23, 7}, {42, 7}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2560, 640, s, rng);
    }
    // fourth wave: the Qwen3.6 sets (n_embd 2048, n_ff 512): UD-Q4_K_XL's Q4_K / Q5_K, Q4_K / Q6_K, Q5_K / Q6_K (Q5_K and Q6_K as down), UD-Q6_K_XL's Q6_K / Q8_0 and its one
    // Q8_0 / Q8_0 layer, and the smaller shapes of the same pairs
    for (const auto& pr : std::vector<std::pair<int, int>>{{12, 13}, {12, 14}, {13, 14}, {14, 13}, {14, 14}, {8, 8}, {8, 13}, {16, 13}, {23, 14}, {14, 8}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2048, 512, s, rng);
    }
    if (g_run == 0) { std::printf("native_i8_parity: nothing ran (%d skipped: not covered on this device)\n", g_skipped); return 77; }
    if (g_skipped) std::printf("native_i8_parity: %d format rows skipped: not covered on this device\n", g_skipped);
    ck(cudaStreamDestroy(s), "stream destroy");
    std::printf("native_i8_parity: %s (RDNA2 unpack exact checks included)\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
