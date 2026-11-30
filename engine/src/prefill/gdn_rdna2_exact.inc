// Strata v3 gfx1030 exact GDN recurrence. Included in prefill/kernels.cu's HIP namespace.
// Preserve the two-column kernel's FMA chains, four-group sums, and state/output bits.
// Adjacent lanes own the four row groups of a column: fixed quad DPP broadcasts replace
// ds_bpermute. GT only changes the shared input staging depth (4 or 8); tails are guarded.
template<int G>
__device__ __forceinline__ float gdn_rdna2_bcast(float v) {
#if defined(__gfx1030__)
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), G * 0x55, 0xf, 0xf, false));
#else
    return __shfl_sync(0xffffffffu, v, (threadIdx.x & 28) + G);
#endif
}
template<int GT>
__global__ void __launch_bounds__(QTH) gdn_rec_quad2c_dpp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][GT][2][4 * QRS];
    __shared__ float sgb[2][2][GT];
    __shared__ float sv[2][GT][C2CB];
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int g = lane & 3, cl0 = wave * 16 + (lane >> 2), cl1 = cl0 + 8;   // the lane's two columns in the block
    const int col0 = cb * C2CB + cl0, col1 = cb * C2CB + cl1;
    const int qh = head % HK;
    float s0[32], s1[32];
    {
        const float* sb = state + (size_t) head * S;
        const uint32_t voff = (uint32_t) ((g * 32) * HV * S);
#pragma unroll
        for (int r = 0; r < 32; ++r) { s0[r] = sb[(size_t) r * HV * S + voff + col0]; s1[r] = sb[(size_t) r * HV * S + voff + col1]; }
    }
    float4 pf[(GT * 2 * S / 4 / QTH)];
    float pv[2][GT], pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * GT;
#pragma unroll
        for (int u = 0; u < (GT * 2 * S / 4 / QTH); ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *reinterpret_cast<const float4*>(h + t * C + part * HK * S + qh * S + r4 * 4)
                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < GT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col0] : 0.0f;
                pv[1][tt] = t < T ? h[t * C + 2 * HK * S + head * S + col1] : 0.0f;
            }
        }
        if (tid < 2 * GT) {
            const int64_t t = t0 + (tid % GT);
            pgb = t < T ? (tid < GT ? gate : beta)[t * HV + head] : 0.0f;
        }
    };
    const float rs_s = rsqrtf((float) S);
    const int64_t nch = (T + GT - 1) / GT;
    if (nch > 0) fetch(0);
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (g == 0) {
#pragma unroll
            for (int tt = 0; tt < GT; ++tt) { sv[b][tt][cl0] = pv[0][tt]; sv[b][tt][cl1] = pv[1][tt]; }
        }
#pragma unroll
        for (int u = 0; u < (GT * 2 * S / 4 / QTH); ++u) {
            const int i = tid + u * QTH;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
        }
        if (tid < 2 * GT) sgb[b][tid / GT][tid % GT] = pgb;
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);
        const int64_t t0 = c * GT;
        const int nt = (int) (T - t0 < GT ? T - t0 : GT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4* k4 = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
                const float4* q4 = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4 * j] = kk.x; k[4 * j + 1] = kk.y; k[4 * j + 2] = kk.z; k[4 * j + 3] = kk.w;
                    q[4 * j] = qq.x; q[4 * j + 1] = qq.y; q[4 * j + 2] = qq.z; q[4 * j + 3] = qq.w;
                }
            }
            const float g_exp = __expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) { kv0 = fmaf(s0[r], k[r], kv0); kv1 = fmaf(s1[r], k[r], kv1); }
            const float a0 = gdn_rdna2_bcast<0>(kv0), a1 = gdn_rdna2_bcast<1>(kv0),
                        a2 = gdn_rdna2_bcast<2>(kv0), a3 = gdn_rdna2_bcast<3>(kv0);
            const float b0 = gdn_rdna2_bcast<0>(kv1), b1 = gdn_rdna2_bcast<1>(kv1),
                        b2 = gdn_rdna2_bcast<2>(kv1), b3 = gdn_rdna2_bcast<3>(kv1);
            const float kvc0 = a0 + a1 + a2 + a3, kvc1 = b0 + b1 + b2 + b3;
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s0[r] = fmaf(g_exp, s0[r], k[r] * d0);
                s1[r] = fmaf(g_exp, s1[r], k[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
            }
            const float x0 = gdn_rdna2_bcast<0>(o0), x1 = gdn_rdna2_bcast<1>(o0),
                        x2 = gdn_rdna2_bcast<2>(o0), x3 = gdn_rdna2_bcast<3>(o0);
            const float y0 = gdn_rdna2_bcast<0>(o1), y1 = gdn_rdna2_bcast<1>(o1),
                        y2 = gdn_rdna2_bcast<2>(o1), y3 = gdn_rdna2_bcast<3>(o1);
            if (g == 0) {
                oc_out[(t0 + tt) * HV * S + head * S + col0] = (x0 + x1 + x2 + x3) * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] = (y0 + y1 + y2 + y3) * rs_s;
            }
        }
    }
    {
        float* sb = state + (size_t) head * S;
        uint32_t voff = (uint32_t) ((g * 32) * HV * S);
        asm volatile("" : "+v"(voff));
#pragma unroll
        for (int r = 0; r < 32; ++r) { sb[(size_t) r * HV * S + voff + col0] = s0[r]; sb[(size_t) r * HV * S + voff + col1] = s1[r]; }
    }
}
