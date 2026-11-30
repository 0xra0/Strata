// gfx1030 V4 k8v4 online prompt attention: zero-model-I/O numerical/bounds
// regression and same-buffer symmetric ABBA. Deliberately not a bitwise test.
// Unused selection tails contain INT_MAX; invalid live cells are checked
// against a CPU oracle and a sanitized old-kernel reference.
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_rdna2_parity: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
struct Buffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit Buffer(size_t n) : bytes(n) {
        ck(cudaMalloc(&ptr, n + 128), "allocate");
        ck(cudaMemset(ptr, 0xA5, n + 128), "canary");
    }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    template<class T> T* as() const { return reinterpret_cast<T*>(static_cast<unsigned char*>(ptr) + 64); }
    void upload(const void* h) { ck(cudaMemcpy(as<void>(), h, bytes, cudaMemcpyHostToDevice), "upload"); }
    template<class T> std::vector<T> download() const {
        std::vector<T> h(bytes / sizeof(T));
        ck(cudaMemcpy(h.data(), as<void>(), bytes, cudaMemcpyDeviceToHost), "download");
        return h;
    }
    bool canary() const {
        unsigned char v[128];
        ck(cudaMemcpy(v, ptr, 64, cudaMemcpyDeviceToHost), "front canary");
        ck(cudaMemcpy(v + 64, static_cast<unsigned char*>(ptr) + 64 + bytes, 64, cudaMemcpyDeviceToHost), "back canary");
        return std::all_of(v, v + 128, [](unsigned char b) { return b == 0xA5; });
    }
};
float half(uint16_t b) {
    const int sign = (b & 0x8000) ? -1 : 1, e = (b >> 10) & 31, m = b & 1023;
    return sign * (e ? std::ldexp(1.0f + (float)m / 1024.0f, e - 15) : std::ldexp((float)m, -24));
}
struct Fixture {
    k::QsaShapes s = k::qsa_real_shapes();
    int nq, cap, cells, pages, baseline_batch;
    std::vector<float> q;
    std::vector<int8_t> kc;
    std::vector<uint16_t> ks;
    std::vector<k::block_q4_0> v;
    std::vector<int32_t> table, ids, refids, steps, refsteps;
    Buffer dq, dk, dks, dv, dt, di, dr, ds, drs, out, ref, scratch;
    Fixture(int ps, int nquery, int capacity, int ncells, bool masked, int seed, bool odd_inputs = false, float qamp = 1.0f, int decode_batch = 0)
        : nq(nquery), cap(capacity), cells(ncells), pages((cells + ps - 1) / ps),
          baseline_batch(decode_batch > 0 ? std::min(nquery,decode_batch) : nquery),
          q((size_t)nq * s.n_head * 256),
          kc((size_t)pages * ps * s.n_head_kv * 256),
          ks((size_t)pages * ps * s.n_head_kv * 4),
          v((size_t)pages * ps * s.n_head_kv * 8),
          table(pages), ids((size_t)nq * cap), refids(ids.size()),
          steps((size_t)nq * k::kStepCount), refsteps(steps.size()),
          dq(q.size()*4), dk(kc.size()), dks(ks.size()*2), dv(v.size()*sizeof(k::block_q4_0)),
          dt(table.size()*4), di(ids.size()*4), dr(ids.size()*4), ds(steps.size()*4), drs(steps.size()*4),
          out(q.size()*4), ref(q.size()*4),
          scratch((size_t)baseline_batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4) {
        s.page_size = ps;
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (auto& x : q) x = normal(rng) * qamp;
        for (auto& x : kc) x = (int8_t)((int)(rng()%255)-127);
        for (auto& x : ks) x = (uint16_t)((9u<<10) | (rng()&1023u));
        for (auto& x : v) {
            x.d = (uint16_t)((13u<<10) | (rng()&1023u) | (rng()&0x8000u));
            for (auto& c : x.qs) c = (uint8_t)rng();
        }
        std::iota(table.begin(), table.end(), 0);
        std::shuffle(table.begin(), table.end(), rng);
        if (masked)
            for (int p = 0; p < pages; ++p) if (p%7 == 0 || (p >= 9 && p < 26)) table[p] = -1;
        // A known unresident sentinel lets the old kernel receive a safe
        // equivalent selection when testing invalid cells in the V4 input.
        if (odd_inputs) table[0] = -1;
        const int widths[] = {-1,0,1,2,3,15,16,17,31,32,33,63,64,65,127,128,129,2050,2051,2052};
        for (int qi = 0; qi < nq; ++qi) {
            int width = cap;
            if (odd_inputs) width = qi%3 == 0 ? cap + 17 : widths[(qi + seed) % (int)(sizeof(widths)/sizeof(*widths))];
            const int nvalid = std::max(0, std::min(cap,width));
            const int nkv = odd_inputs && qi%2 ? std::max(1, cells-3) : cells;
            steps[qi*k::kStepCount+k::kStepPos] = nkv-1;
            steps[qi*k::kStepCount+k::kStepNKv] = nkv;
            steps[qi*k::kStepCount+k::kStepNBid] = nkv/4;
            steps[qi*k::kStepCount+k::kStepWidth] = width;
            for (int j = 0; j < cap; ++j) {
                int cell = (j * 17 + qi * 31 + (j%13 ? 0 : cells-1)) % cells;
                if (j >= nvalid) cell = std::numeric_limits<int>::max();
                else if (odd_inputs && qi%2 && j%19 == 0) cell = j%38 ? -1 : nkv;
                ids[(size_t)qi*cap+j] = cell;
                refids[(size_t)qi*cap+j] = cell >= 0 && cell < nkv ? cell : 0;
            }
        }
        refsteps = steps;
        for (int qi=0;qi<nq;++qi)
            refsteps[qi*k::kStepCount+k::kStepWidth] = std::max(0,std::min(cap,steps[qi*k::kStepCount+k::kStepWidth]));
        dq.upload(q.data()); dk.upload(kc.data()); dks.upload(ks.data()); dv.upload(v.data()); dt.upload(table.data());
        di.upload(ids.data()); dr.upload(refids.data()); ds.upload(steps.data()); drs.upload(refsteps.data());
    }
    k::QsaAttnPools pools() const {
        k::QsaAttnPools p;
        p.k_q=dk.as<int8_t>(); p.k_scale=dks.as<uint16_t>(); p.v_q4=dv.as<uint8_t>(); p.page_table=dt.as<int32_t>();
        return p;
    }
    bool launch(bool candidate) {
        const auto p=pools();
        if (candidate) {
            k::qsa_prompt_attn_set_rdna2(1);
            return k::qsa_prompt_attn_batch(dq.as<float>(),p,di.as<int32_t>(),ds.as<int32_t>(),cap,s,out.as<float>(),nq,nullptr);
        }
        k::qsa_prompt_attn_set_rdna2(0);
        // Production prefill falls back to 32-query slices on one stream,
        // recycling scratch only after each preceding merge has consumed it.
        // Existing microbench fixtures keep baseline_batch=nq.
        for(int q0=0;q0<nq;q0+=baseline_batch) {
            const int nb=std::min(baseline_batch,nq-q0);
            const size_t qo=(size_t)q0*s.n_head*256;
            k::qsa_decode_attn_batch(dq.as<float>()+qo,p,dr.as<int32_t>()+(size_t)q0*cap,
                drs.as<int32_t>()+(size_t)q0*k::kStepCount,cap,s,
                scratch.as<float>(),ref.as<float>()+qo,nb,nullptr);
        }
        return true;
    }
    bool guards() const {
        for (const Buffer* b : {&dq,&dk,&dks,&dv,&dt,&di,&dr,&ds,&drs,&out,&ref,&scratch})
            if (!b->canary()) return false;
        return true;
    }
    std::vector<float> cpu() const {
        std::vector<float> result(q.size(),0.0f);
        for(int qi=0;qi<nq;++qi) for(int h=0;h<s.n_head;++h) {
            const int kvh=h/(s.n_head/s.n_head_kv);
            const int n=std::max(0,std::min(cap,steps[qi*k::kStepCount+k::kStepWidth]));
            const int nkv=steps[qi*k::kStepCount+k::kStepNKv];
            std::vector<long long> rows;
            std::vector<double> scores;
            double mx=-std::numeric_limits<double>::infinity();
            const size_t qo=((size_t)qi*s.n_head+h)*256;
            for(int i=0;i<n;++i) {
                const int cell=ids[(size_t)qi*cap+i];
                if(cell<0||cell>=nkv||table[cell/s.page_size]<0) continue;
                const long long row=((long long)table[cell/s.page_size]*s.n_head_kv+kvh)*s.page_size+cell%s.page_size;
                double dot=0;
                for(int d=0;d<256;++d) dot+=(double)q[qo+d]*(float)kc[row*256+d]*half(ks[row*4+d/64]);
                dot/=16;
                rows.push_back(row); scores.push_back(dot); mx=std::max(mx,dot);
            }
            if(rows.empty())continue;
            double sum=0;
            for(auto& sc:scores){sc=std::exp(sc-mx);sum+=sc;}
            for(int d=0;d<256;++d){
                double outv=0;
                for(size_t i=0;i<rows.size();++i){
                    const auto& b=v[rows[i]*8+d/32];
                    const unsigned char code=b.qs[d&15];
                    const int z=((d&31)<16?(code&15):(code>>4))-8;
                    outv+=scores[i]*z*half(b.d);
                }
                result[qo+d]=(float)(outv/sum);
            }
        }
        return result;
    }
};
// Q residual images bound element error by max|q|/(4*127^2), before
// softmax's data-dependent amplification. Test output error in the reference
// vector's norm/amplitude, instead of treating a component near zero as its
// own scale. These are operator regression limits, not a held-out quality gate.
constexpr double REL_L2_LIMIT=2e-4, MAX_SCALED_LIMIT=5e-4, ABS_FLOOR=1e-5;
struct Error {
    double max_abs=0, rel_l2=0, max_ref=0;
    size_t bad=0, nonfinite=0, max_index=0; // bad retains the old pointwise diagnostic
};
Error compare(const std::vector<float>& a,const std::vector<float>& b) {
    Error e;double err2=0,ref2=0;
    for(size_t i=0;i<a.size();++i) {
        if(!std::isfinite(a[i])||!std::isfinite(b[i])) {
            ++e.nonfinite;++e.bad;continue;
        }
        const double delta=std::abs((double)a[i]-b[i]);
        if(delta>1e-3+2e-4*std::abs((double)a[i]))++e.bad;
        if(delta>e.max_abs){e.max_abs=delta;e.max_index=i;}
        e.max_ref=std::max(e.max_ref,std::abs((double)a[i]));
        err2+=delta*delta;ref2+=(double)a[i]*a[i];
    }
    e.rel_l2=std::sqrt(err2/std::max(ref2,1e-30));return e;
}
bool acceptable(const Error& e) {
    return !e.nonfinite && e.rel_l2<=REL_L2_LIMIT &&
        e.max_abs<=ABS_FLOOR+MAX_SCALED_LIMIT*e.max_ref;
}
double timed(Fixture& f,bool candidate,int iters) {
    for(int i=0;i<2;++i)if(!f.launch(candidate))std::exit(3);
    ck(cudaDeviceSynchronize(),"warm sync");
    cudaEvent_t a{},b{};ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&b),"event");
    ck(cudaEventRecord(a),"record");
    for(int i=0;i<iters;++i)if(!f.launch(candidate))std::exit(3);
    ck(cudaEventRecord(b),"record");ck(cudaEventSynchronize(b),"event sync");
    float ms=0;ck(cudaEventElapsedTime(&ms,a,b),"elapsed");
    cudaEventDestroy(a);cudaEventDestroy(b);return ms/iters;
}
}
int main(int argc,char** argv) {
    bool bench=false,bench_only=false,bench_production=false,iters_set=false;int iters=5;
    for(int i=1;i<argc;++i) {
        if(!std::strcmp(argv[i],"--bench"))bench=true;
        else if(!std::strcmp(argv[i],"--bench-only"))bench=bench_only=true;
        else if(!std::strcmp(argv[i],"--bench-production"))bench_production=bench_only=true;
        else if(!std::strncmp(argv[i],"--iters=",8)){iters=std::max(1,std::atoi(argv[i]+8));iters_set=true;}
        else {std::fprintf(stderr,"unknown argument: %s\n",argv[i]);return 2;}
    }
    if(bench_production&&!iters_set)iters=3;
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    ck(cudaSetDevice(0),"device");
    k::QsaPromptRdna2Resources resources;
    if(!k::qsa_prompt_attn_rdna2_resources(resources)){std::puts("SKIP: requires gfx1030 Wave32");return 77;}
    std::printf("RESOURCES registers=%d shared_bytes=%d local_bytes=%d max_threads=%d\n",resources.registers,resources.shared_bytes,resources.local_bytes,resources.max_threads);
    if(resources.local_bytes!=0){std::puts("FAIL: V4 kernel spills");return 1;}
    size_t cases=0,failures=0,legacy_outliers=0;double max_abs=0,max_rel=0;
    double cpu_base_abs=0,cpu_base_rel=0,cpu_cand_abs=0,cpu_cand_rel=0;
    if(!bench_only){
        {
            Fixture f(4,1,1,5,false,77);
            k::qsa_prompt_attn_set_rdna2(0);
            const auto p=f.pools();
            if(k::qsa_prompt_attn_batch(f.dq.as<float>(),p,f.di.as<int32_t>(),f.ds.as<int32_t>(),f.cap,f.s,f.out.as<float>(),f.nq,nullptr)) {
                std::puts("FAIL: explicit OFF launched a gfx1030 prompt kernel");return 1;
            }
            const auto untouched=f.out.download<unsigned char>();
            if(!std::all_of(untouched.begin(),untouched.end(),[](unsigned char b){return b==0xA5;})) {
                std::puts("FAIL: explicit OFF wrote output");return 1;
            }
        }
        // Every page size crosses its own boundary; final logical pages are
        // partial. Include a one-cell table and both non-power-of-two tiles.
        for(int ps:{1,3,4,31,64,511})for(int cap:{1,31,32,33,63,65,129,2051})for(int masked:{0,1}) {
            const int cells=std::max(5,ps*3+1),nq=7,seed=1000+(int)cases;
            const float qamp=cases%3==0 ? 4.0f : 1.0f;
            Fixture f(ps,nq,cap,cells,masked,seed,true,qamp);
            f.launch(false);if(!f.launch(true)){std::puts("FAIL dispatch");return 1;}
            ck(cudaDeviceSynchronize(),"boundary sync");
            const auto a=f.ref.download<float>(),b=f.out.download<float>();
            const auto e=compare(a,b);
            bool ok=acceptable(e)&&f.guards();
            legacy_outliers+=e.bad;
            if(cap<=65){
                const auto c=f.cpu();
                const auto ce=compare(c,b),be=compare(c,a);
                const bool oracle_ok=acceptable(ce)&&acceptable(be);
                ok=ok&&oracle_ok;
                max_abs=std::max(max_abs,ce.max_abs);max_rel=std::max(max_rel,ce.rel_l2);
                cpu_base_abs=std::max(cpu_base_abs,be.max_abs);cpu_base_rel=std::max(cpu_base_rel,be.rel_l2);
                cpu_cand_abs=std::max(cpu_cand_abs,ce.max_abs);cpu_cand_rel=std::max(cpu_cand_rel,ce.rel_l2);
                std::printf("ORACLE page=%d cap=%d masked=%d seed=%d qamp=%.1f base_abs=%.9g base_rel_l2=%.9g cand_abs=%.9g cand_rel_l2=%.9g max_ref=%.9g norm_gate=%s\n",
                    ps,cap,masked,seed,qamp,be.max_abs,be.rel_l2,ce.max_abs,ce.rel_l2,ce.max_ref,oracle_ok?"PASS":"FAIL");
                if(e.bad||ce.bad||!oracle_ok){
                    const size_t i=ce.max_index;
                    std::printf("PEAK index=%zu cpu=%.9g baseline=%.9g candidate=%.9g base_candidate_legacy_outliers=%zu candidate_cpu_legacy_outliers=%zu\n",
                        i,c[i],a[i],b[i],e.bad,ce.bad);
                }
            }
            max_abs=std::max(max_abs,e.max_abs);max_rel=std::max(max_rel,e.rel_l2);
            if(!ok){++failures;std::printf("FAIL page=%d cap=%d masked=%d max_abs=%.9g rel_l2=%.9g max_ref=%.9g nonfinite=%zu legacy_outliers=%zu\n",ps,cap,masked,e.max_abs,e.rel_l2,e.max_ref,e.nonfinite,e.bad);}
            ++cases;
        }
        // All pages masked, all-zero queries, real 16K and 32K pool spans, and
        // cap=2051's three-cell tail are independent cases.
        for(int cells:{16385,32771})for(int nq:{1,3,64}) {
            Fixture f(4,nq,2051,cells,true,999+(int)cases);
            if(nq==1){std::fill(f.table.begin(),f.table.end(),-1);f.dt.upload(f.table.data());}
            if(nq==3){std::fill(f.q.begin(),f.q.end(),0);f.dq.upload(f.q.data());}
            f.launch(false);if(!f.launch(true))return 1;
            ck(cudaDeviceSynchronize(),"span sync");
            auto e=compare(f.ref.download<float>(),f.out.download<float>());
            max_abs=std::max(max_abs,e.max_abs);max_rel=std::max(max_rel,e.rel_l2);
            if(!acceptable(e)||!f.guards())++failures;
            legacy_outliers+=e.bad;++cases;
        }
        std::printf("PARITY cases=%zu failures=%zu max_abs=%.9g max_rel_l2=%.9g rel_l2_limit=%.9g max_scaled_limit=%.9g abs_floor=%.9g legacy_outliers=%zu\n",
            cases,failures,max_abs,max_rel,REL_L2_LIMIT,MAX_SCALED_LIMIT,ABS_FLOOR,legacy_outliers);
        std::printf("CPU_ORACLE_SUMMARY baseline_max_abs=%.9g baseline_max_rel_l2=%.9g candidate_max_abs=%.9g candidate_max_rel_l2=%.9g\n",
            cpu_base_abs,cpu_base_rel,cpu_cand_abs,cpu_cand_rel);
        if(failures)return 1;
    }
    if(bench)for(int nq:{64,128,256})for(int masked:{0,1}) {
        Fixture f(4,nq,2051,16385,masked,12345);
        double a=0,b=0;int na=0,nb=0;
        for(int round=0;round<2;++round)for(int arm:{0,1,1,0}) {
            const double ms=timed(f,arm!=0,iters);
            std::printf("ARM n_q=%d cap=2051 cells=16385 masked=%d round=%d candidate=%d ms=%.9f\n",nq,masked,round,arm,ms);
            if(arm){b+=ms;++nb;}else{a+=ms;++na;}
        }
        const auto e=compare(f.ref.download<float>(),f.out.download<float>());
        const bool ok=acceptable(e)&&f.guards();
        std::printf("BENCH n_q=%d cap=2051 cells=16385 masked=%d baseline_ms=%.9f candidate_ms=%.9f speedup=%.6f max_abs=%.9g rel_l2=%.9g parity=%s\n",
                    nq,masked,a/na,b/nb,(a/na)/(b/nb),e.max_abs,e.rel_l2,ok?"PASS":"FAIL");
        if(!ok)++failures;
    }
    if(bench_production) {
        // Validate recycled scratch and pointer offsets across a 32+3 slice tail.
        Fixture f(3,35,65,193,true,1701,true,1.0f,32);
        f.launch(false);if(!f.launch(true))return 1;
        ck(cudaDeviceSynchronize(),"production slice-tail sync");
        const auto cpu=f.cpu(),a=f.ref.download<float>(),b=f.out.download<float>();
        const auto ea=compare(cpu,a),eb=compare(cpu,b);
        const bool ok=acceptable(ea)&&acceptable(eb)&&f.guards();
        std::printf("PRODUCTION_SLICE_PARITY n_q=35 baseline_batch=32 last_batch=3 base_cpu_max_abs=%.9g base_cpu_rel_l2=%.9g cand_cpu_max_abs=%.9g cand_cpu_rel_l2=%.9g parity=%s\n",
            ea.max_abs,ea.rel_l2,eb.max_abs,eb.rel_l2,ok?"PASS":"FAIL");
        if(!ok)return 1;
    }
    if(bench_production)for(int nq:{32,256,2048,16384})for(int masked:{0,1}) {
        constexpr int ps=4,cap=2051,cells=16385,batch=32;
        const auto shapes=k::qsa_real_shapes();
        const size_t pages=(cells+ps-1)/ps,rows=pages*ps*shapes.n_head_kv;
        const size_t qbytes=(size_t)nq*shapes.n_head*256*sizeof(float);
        const size_t scratch_bytes=(size_t)batch*k::qsa_decode_attn_scratch_floats(cap,shapes)*sizeof(float);
        // dq/out/ref, K/scales/V/table, ids/refids, steps/refsteps and 12 guards.
        const size_t need=3*qbytes+rows*(256+4*sizeof(uint16_t)+8*sizeof(k::block_q4_0))+
            pages*sizeof(int32_t)+(size_t)nq*(2*cap+2*k::kStepCount)*sizeof(int32_t)+scratch_bytes+12*128;
        size_t free_bytes=0,total_bytes=0;
        ck(cudaMemGetInfo(&free_bytes,&total_bytes),"production memory bound");
        constexpr size_t reserve=(size_t)512*1024*1024,limit=(size_t)2*1024*1024*1024;
        if(need>limit||free_bytes<need+reserve) {
            std::printf("PRODUCTION_SKIP n_q=%d masked=%d estimated_bytes=%zu free_bytes=%zu reserve_bytes=%zu limit_bytes=%zu\n",
                nq,masked,need,free_bytes,reserve,limit);
            continue;
        }
        Fixture f(ps,nq,cap,cells,masked,12345,false,1.0f,batch);
        double a=0,b=0;int na=0,nb=0;
        for(int round=0;round<2;++round)for(int arm:{0,1,1,0}) {
            const double ms=timed(f,arm!=0,iters);
            std::printf("PRODUCTION_ARM n_q=%d cap=%d cells=%d masked=%d round=%d candidate=%d iters=%d ms=%.9f\n",
                nq,cap,cells,masked,round,arm,iters,ms);
            if(arm){b+=ms;++nb;}else{a+=ms;++na;}
        }
        const auto e=compare(f.ref.download<float>(),f.out.download<float>());
        const bool ok=acceptable(e)&&f.guards();
        std::printf("PRODUCTION_BENCH n_q=%d cap=%d cells=%d masked=%d baseline_batch=%d scratch_queries=%d scratch_bytes=%zu estimated_bytes=%zu baseline_ms=%.9f candidate_ms=%.9f speedup=%.6f max_abs=%.9g rel_l2=%.9g parity=%s\n",
            nq,cap,cells,masked,f.baseline_batch,f.baseline_batch,scratch_bytes,need,a/na,b/nb,(a/na)/(b/nb),e.max_abs,e.rel_l2,ok?"PASS":"FAIL");
        if(!ok)++failures;
    }
    k::qsa_prompt_attn_set_rdna2(-1);
    return failures?1:0;
}
