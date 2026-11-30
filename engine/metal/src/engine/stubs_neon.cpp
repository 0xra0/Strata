// metal/src/engine/stubs_neon.cpp - Metal link stubs for the opt-in CUDA/HIP research kernels
// (STRATA_ROUTE_SMART / STRATA_ROUTE_SMART_V2 in verify.cpp, STRATA_HC_REQ4 in prefill.cpp).
// Both features are opt-in (default OFF); on Metal the default path never calls these symbols,
// and enabling them explicitly fails cleanly with the entry-point name via strata::metal_engine::missing.
// V3 STRATA_GDN_RDNA2 / STRATA_QSA_RDNA2_LDS / STRATA_MMVQ_RDNA2_ROWS,
// P4 STRATA_MMVQ_RDNA2_IL / STRATA_DF2_RDNA2, and
// P5 STRATA_I8_RDNA2_P5 / STRATA_PF_P5_STAGE / STRATA_ADAPT_FAST_H2D alongside
// STRATA_I8_RDNA2 / STRATA_I8_RDNA2_SINGLE are internal HIP/CUDA-HIP dispatches;
// STRATA_IQ512_EXACT_DOWN and STRATA_POOL_DEP_Q2 are CPU-only. They add no Metal-linked entry point.
// The grouped expert's V3 max_group_entries argument is mirrored in stubs.cpp.

#include <cstdint>

#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/route_smart.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels {

// V4 diagnostic controls are inert on Metal; production stays on its own path.
void qsa_prompt_attn_set_rdna2(int) {}
bool qsa_prompt_attn_rdna2_resources(QsaPromptRdna2Resources& out) {
    out = {};
    return false;
}

void route_smart_top10(const float*, const int32_t*, int32_t*, float*, int,
                       const RouteSmartParams&, unsigned long long*, void*) {
    strata::metal_engine::missing("strata::kernels::route_smart_top10");
}

void hc_iq4_to_bf16(const void*, const float*, uint16_t*, long long, void*) {
    strata::metal_engine::missing("strata::kernels::hc_iq4_to_bf16");
}

}  // namespace strata::kernels
