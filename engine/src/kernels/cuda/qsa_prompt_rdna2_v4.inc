// V4 opt-in gfx1030 k8v4 prompt attention. Included inside qsa_prompt_attn.cu's
// anonymous namespace. No model I/O, matrix-core instructions or temporary allocation.
//
// Each query's 64-element groups are represented as two int8 residual images:
// q ~= sh * qh + sl * ql. Both dot products are exact integers; only the query
// representation and FP32 association change. If sh=max|q|/127 and
// sl=max|q-sh*qh|/127, the final element error is <= max|q|/(4*127^2).
// The measured operator delta and held-out model quality are acceptance gates.
//
// Bounds: width is clamped to [0, cap] BEFORE ids are read. A cell is checked
// against [0, step[NKv]) BEFORE the page table is read. A negative physical page
// masks the row. Each K and V load is dominated by the checked row. Positive
// physical pages retain the existing QsaAttnPools valid-allocation contract.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
constexpr int R4_CELLS = 32;
constexpr int R4_THREADS = 256;
constexpr int R4_WAVES = R4_THREADS / 32;
struct __align__(16) QsaR4Shared {
    union Query {
        int8_t bytes[2][G][HD];
        int words[2][G][HD / 4];
    } query;
    float qscale[2][G][HD / KV_Q8_GROUP];
    // Transposing the K words gives coalesced reads when one lane owns a cell.
    // The +1 stride also spreads the gather's column stores across LDS banks.
    int key[HD / 4][R4_CELLS + 1];
    float kscale[HD / KV_Q8_GROUP][R4_CELLS + 1];
    // Cell-major: the value fold reads each cell's 12 probabilities as three
    // aligned float4 broadcasts, instead of twelve strided scalar LDS reads.
    float prob[R4_CELLS][G];
    float alpha[G], m[G], l[G];
    long long row[R4_CELLS];
};

__device__ __forceinline__ float qsa_r4_max(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}
__device__ __forceinline__ float qsa_r4_sum(float x) {
#pragma unroll
    for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ int qsa_r4_dot(int a, int b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    // This body is not dispatched on another architecture.
#pragma unroll
    for (int k = 0; k < 4; ++k)
        c += (int) (int8_t) ((unsigned) a >> (8 * k)) * (int) (int8_t) ((unsigned) b >> (8 * k));
    return c;
#endif
}
__device__ __forceinline__ int qsa_r4_quant(float x) {
    return max(-127, min(127, __float2int_rn(x)));
}

// Caller proves row>=0 before every invocation, including masked/tail groups.
__device__ __forceinline__ float qsa_r4_value(const QsaAttnPools& p, long long row, int d) {
    constexpr int BYTES = (HD / QK4_0) * sizeof(block_q4_0);
    const block_q4_0* b = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * BYTES) + d / QK4_0;
    const unsigned char code = b->qs[d & 15];
    const int vcode = ((d & 31) < 16 ? (code & 15) : (code >> 4)) - 8;
    return (float) vcode * __half2float(__ushort_as_half(b->d));
}

__global__ void __launch_bounds__(R4_THREADS) qsa_prompt_rdna2_v4_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, int cap,
    float* __restrict__ attn) {
    __shared__ QsaR4Shared S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const size_t off = ((size_t) qi * n_kv_heads + kvh) * G * HD;
    q += off;
    attn += off;
    ids += (size_t) qi * cap;
    steps += (size_t) qi * kStepCount;
    const int n = max(0, min(cap, __ldg(steps + kStepWidth)));
    const int nkv = max(0, __ldg(steps + kStepNKv));
    constexpr int GROUPS = HD / KV_Q8_GROUP;
    static_assert(KV_Q8_GROUP == 64 && HD == 256, "V4 group geometry");
    static_assert(G % 4 == 0 && R4_CELLS % 4 == 0, "V4 float4 fold geometry");

    for (int hg = wave; hg < G * GROUPS; hg += R4_WAVES) {
        const int h = hg / GROUPS, g = hg % GROUPS;
        const int d0 = g * KV_Q8_GROUP + lane, d1 = d0 + 32;
        const float x0 = q[h * HD + d0], x1 = q[h * HD + d1];
        const float amax = qsa_r4_max(fmaxf(fabsf(x0), fabsf(x1)));
        const float sh = amax > 0.0f ? amax / 127.0f : 1.0f;
        const int h0 = qsa_r4_quant(x0 / sh), h1 = qsa_r4_quant(x1 / sh);
        const float r0 = fmaf(-(float) h0, sh, x0), r1 = fmaf(-(float) h1, sh, x1);
        const float rmax = qsa_r4_max(fmaxf(fabsf(r0), fabsf(r1)));
        const float sl = rmax > 0.0f ? rmax / 127.0f : 1.0f;
        S.query.bytes[0][h][d0] = (int8_t) h0;
        S.query.bytes[0][h][d1] = (int8_t) h1;
        S.query.bytes[1][h][d0] = (int8_t) qsa_r4_quant(r0 / sl);
        S.query.bytes[1][h][d1] = (int8_t) qsa_r4_quant(r1 / sl);
        if (lane == 0) { S.qscale[0][h][g] = sh; S.qscale[1][h][g] = sl; }
    }
    if (t < G) { S.m[t] = -3.402823466e+38f; S.l[t] = 0.0f; }
    float acc[G] = {};
    __syncthreads();

    for (int c0 = 0; c0 < n; c0 += R4_CELLS) {
        if (t < R4_CELLS) {
            long long row = -1;
            if (t < n - c0) {
                const int cell = ids[c0 + t];
                if (cell >= 0 && cell < nkv) {
                    const int page = p.page_table[cell / page_size];
                    if (page >= 0)
                        row = ((long long) page * n_kv_heads + kvh) * page_size + cell % page_size;
                }
            }
            S.row[t] = row;
        }
        __syncthreads();
        for (int i = t; i < R4_CELLS * (HD / 4); i += R4_THREADS) {
            const int c = i / (HD / 4), k = i % (HD / 4);
            const long long row = S.row[c];
            S.key[k][c] = row >= 0 ? __ldg(reinterpret_cast<const int*>(p.k_q + row * HD) + k) : 0;
        }
        if (t < R4_CELLS * GROUPS) {
            const int c = t % R4_CELLS, g = t / R4_CELLS;
            const long long row = S.row[c];
            S.kscale[g][c] = row >= 0 ? __half2float(__ushort_as_half(p.k_scale[row * GROUPS + g])) : 0.0f;
        }
        __syncthreads();
        for (int h = wave; h < G; h += R4_WAVES) {
            float score = 0.0f;
            // Keep one scale group's K/Q operands live. Full 4x16 unrolling
            // produced 193 VGPRs on gfx1030; integer and FP32 order is unchanged.
#pragma unroll 1
            for (int g = 0; g < GROUPS; ++g) {
                int hi = 0, lo = 0;
#pragma unroll
                for (int j = 0; j < KV_Q8_GROUP / 4; ++j) {
                    const int k = g * (KV_Q8_GROUP / 4) + j;
                    const int key = S.key[k][lane];
                    hi = qsa_r4_dot(key, S.query.words[0][h][k], hi);
                    lo = qsa_r4_dot(key, S.query.words[1][h][k], lo);
                }
                const float part = fmaf((float) hi, S.qscale[0][h][g], (float) lo * S.qscale[1][h][g]);
                score = fmaf(part, S.kscale[g][lane], score);
            }
            constexpr float SCALE_LOG2 = 1.4426950408889634f / 16.0f;
            score = S.row[lane] >= 0 ? score * SCALE_LOG2 : -3.402823466e+38f;
            const float nm = fmaxf(S.m[h], qsa_r4_max(score));
            const float alpha = S.l[h] > 0.0f ? exp2f(S.m[h] - nm) : 0.0f;
            const float prob = S.row[lane] >= 0 ? exp2f(score - nm) : 0.0f;
            const float sum = qsa_r4_sum(prob);
            S.prob[lane][h] = prob;
            if (lane == 0) {
                S.alpha[h] = alpha;
                S.l[h] = fmaf(S.l[h], alpha, sum);
                S.m[h] = nm;
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= S.alpha[h];
        // One value dimension per thread; each Q4 value is reused by all G
        // heads, retaining its original signed FP16 scale and FP32 arithmetic.
        const auto fold = [&](int c, float v) {
#pragma unroll
            for (int h = 0; h < G; h += 4) {
                const float4 pr = *reinterpret_cast<const float4*>(&S.prob[c][h]);
                acc[h]     = fmaf(pr.x, v, acc[h]);
                acc[h + 1] = fmaf(pr.y, v, acc[h + 1]);
                acc[h + 2] = fmaf(pr.z, v, acc[h + 2]);
                acc[h + 3] = fmaf(pr.w, v, acc[h + 3]);
            }
        };
        for (int c = 0; c < R4_CELLS; c += 4) {
            const long long r0=S.row[c], r1=S.row[c+1], r2=S.row[c+2], r3=S.row[c+3];
            if ((r0 | r1 | r2 | r3) >= 0) {
                // Four independent global load chains before the ordered fold.
                const float v0=qsa_r4_value(p,r0,t), v1=qsa_r4_value(p,r1,t);
                const float v2=qsa_r4_value(p,r2,t), v3=qsa_r4_value(p,r3,t);
                fold(c,v0); fold(c+1,v1); fold(c+2,v2); fold(c+3,v3);
            } else {
                // No invalid row reaches a K/V address, including a 1..3-cell tail.
#pragma unroll
                for (int j=0;j<4;++j) {
                    const long long row=S.row[c+j];
                    if (row>=0) fold(c+j,qsa_r4_value(p,row,t));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < G; ++h)
        attn[h * HD + t] = S.l[h] > 0.0f ? acc[h] / S.l[h] : 0.0f;
}

std::atomic<int> g_qsa_r4_override{-1};
bool qsa_r4_enabled() {
    const int forced = g_qsa_r4_override.load(std::memory_order_relaxed);
    if (forced >= 0) return forced == 1;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_QSA_RDNA2_PROMPT");
        return e && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}
bool qsa_r4_device() {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> supported[64]{};
    int v = supported[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        v = std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 &&
            (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':') && prop.warpSize == 32 ? 1 : -1;
        supported[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
bool qsa_r4_launch(const float* q, const QsaAttnPools& p, const int32_t* ids,
                   const int32_t* steps, int64_t cap, const QsaShapes& s,
                   float* attn, int64_t nq, cudaStream_t st) {
    if (!qsa_r4_enabled()) return false;  // default OFF does not query the device
    if (G != 12 || !q || !attn || !ids || !steps || !p.page_table || !p.k_q || !p.k_scale || !p.v_q4 ||
        p.k_pool || p.v_pool || p.v_q || p.k_q4 || s.head_dim != HD ||
        s.n_head_kv != 2 || s.n_head != 24 || s.page_size <= 0 ||
        s.page_size > 2147483647 || cap <= 0 || cap > 2147483615 || nq <= 0 || !qsa_r4_device())
        return false;
    for (int64_t q0 = 0; q0 < nq; q0 += 65535) {
        const unsigned nb = (unsigned) std::min<int64_t>(65535, nq - q0);
        qsa_prompt_rdna2_v4_kernel<<<dim3(nb, (unsigned) s.n_head_kv), R4_THREADS, 0, st>>>(
            q + q0 * s.n_head * HD, p, ids + q0 * cap, steps + q0 * kStepCount,
            (int) s.n_head_kv, (int) s.page_size, (int) cap, attn + q0 * s.n_head * HD);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_rdna2_v4: %s\n", cudaGetErrorString(err));
        std::exit(1);  // launched work must not be mistaken for an ineligible path
    }
    return true;
}
#endif
