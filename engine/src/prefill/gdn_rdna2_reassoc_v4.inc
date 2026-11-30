// V4 gfx1030 reassociated serial recurrence, mode 3 (default OFF).
// q.S_old and k.S_old have independent FMA chains. A shared q.k image
// removes the output-after-state-update dependency without rounding state.
// Included after gdn_rdna2_exact.inc; keeps that baseline implementation intact.
template<int GT>
__global__ void __launch_bounds__(QTH) gdn_rec_quad2c_reassoc_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate, const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sqk[2][GT][2][4 * QRS];
    __shared__ float sgb[2][2][GT];
    __shared__ float sv[2][GT][C2CB];
    static_assert(GT == 8, "one 16-lane subgroup per staged token");
    __shared__ float sqdot[2][GT]; // Published before the tile barrier, like the Q/K image.
    const int head = blockIdx.x / (S / C2CB), cb = blockIdx.x % (S / C2CB);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int qt = tid >> 4, row8 = (tid & 15) * 8;
    const int padrow = (row8 >> 5) * QRS + (row8 & 31);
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
        // Same four float4 loads per thread as the original tile, remapped so
        // each 16-lane subgroup owns one token's Q AND K (eight rows per lane).
        // The paired registers also provide q.k without another global/LDS read.
        const int64_t t = t0 + qt;
        pf[0] = t < T ? *reinterpret_cast<const float4*>(h + t * C + qh * S + row8)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
        pf[1] = t < T ? *reinterpret_cast<const float4*>(h + t * C + qh * S + row8 + 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
        pf[2] = t < T ? *reinterpret_cast<const float4*>(h + t * C + HK * S + qh * S + row8)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
        pf[3] = t < T ? *reinterpret_cast<const float4*>(h + t * C + HK * S + qh * S + row8 + 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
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
        *reinterpret_cast<float4*>(&sqk[b][qt][0][padrow]) = pf[0];
        *reinterpret_cast<float4*>(&sqk[b][qt][0][padrow + 4]) = pf[1];
        *reinterpret_cast<float4*>(&sqk[b][qt][1][padrow]) = pf[2];
        *reinterpret_cast<float4*>(&sqk[b][qt][1][padrow + 4]) = pf[3];
        if (tid < 2 * GT) sgb[b][tid / GT][tid % GT] = pgb;
        float qk0 = 0.f, qk1 = 0.f;
        qk0 = fmaf(pf[0].x, pf[2].x, qk0); qk1 = fmaf(pf[0].y, pf[2].y, qk1);
        qk0 = fmaf(pf[0].z, pf[2].z, qk0); qk1 = fmaf(pf[0].w, pf[2].w, qk1);
        qk0 = fmaf(pf[1].x, pf[3].x, qk0); qk1 = fmaf(pf[1].y, pf[3].y, qk1);
        qk0 = fmaf(pf[1].z, pf[3].z, qk0); qk1 = fmaf(pf[1].w, pf[3].w, qk1);
        float qkdot = qk0 + qk1;
#pragma unroll
        for (int off = 8; off; off >>= 1)
            qkdot += __shfl_xor_sync(0xffffffffu, qkdot, off, 16);
        if ((tid & 15) == 0) sqdot[b][qt] = qkdot;
        // The original tile-ready barrier now publishes q.k too; no extra
        // barrier or q/k LDS reads are needed. Double buffering protects tails
        // of the previous tile if one wave reaches this point sooner.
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
            float kv0 = 0.0f, kv1 = 0.0f, qo0 = 0.0f, qo1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                kv0 = fmaf(s0[r], k[r], kv0); kv1 = fmaf(s1[r], k[r], kv1);
                qo0 = fmaf(s0[r], q[r], qo0); qo1 = fmaf(s1[r], q[r], qo1);
            }
            const float a0 = gdn_rdna2_bcast<0>(kv0), a1 = gdn_rdna2_bcast<1>(kv0),
                        a2 = gdn_rdna2_bcast<2>(kv0), a3 = gdn_rdna2_bcast<3>(kv0);
            const float b0 = gdn_rdna2_bcast<0>(kv1), b1 = gdn_rdna2_bcast<1>(kv1),
                        b2 = gdn_rdna2_bcast<2>(kv1), b3 = gdn_rdna2_bcast<3>(kv1);
            const float kvc0 = a0 + a1 + a2 + a3, kvc1 = b0 + b1 + b2 + b3;
            const float cbt = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_exp * kvc0) * cbt, d1 = (sv[b][tt][cl1] - g_exp * kvc1) * cbt;
            const float x0 = gdn_rdna2_bcast<0>(qo0), x1 = gdn_rdna2_bcast<1>(qo0),
                        x2 = gdn_rdna2_bcast<2>(qo0), x3 = gdn_rdna2_bcast<3>(qo0);
            const float y0 = gdn_rdna2_bcast<0>(qo1), y1 = gdn_rdna2_bcast<1>(qo1),
                        y2 = gdn_rdna2_bcast<2>(qo1), y3 = gdn_rdna2_bcast<3>(qo1);
            if (g == 0) {
                // q.S_new = a(q.S_old) + (q.k)delta. Output no longer depends
                // on the per-element state update; retain FP32 until the norm.
                oc_out[(t0 + tt) * HV * S + head * S + col0] =
                    fmaf(g_exp, x0 + x1 + x2 + x3, sqdot[b][tt] * d0) * rs_s;
                oc_out[(t0 + tt) * HV * S + head * S + col1] =
                    fmaf(g_exp, y0 + y1 + y2 + y3, sqdot[b][tt] * d1) * rs_s;
            }
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                // Preserve the baseline state FMA and k.S reduction order.
                s0[r] = fmaf(g_exp, s0[r], k[r] * d0);
                s1[r] = fmaf(g_exp, s1[r], k[r] * d1);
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
