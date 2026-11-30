// gfx1030 GDN WY research paths. Included by prefill/kernels.cu inside its HIP namespace.
// CH=16 removes the token-serial triangular solve from the state scan:
// A_ts=beta_t exp(g_t-g_s) k_t.k_s; L=(I+A)^-1;
// D=L[beta(V-exp(g)KS)], O=exp(g)QS+P D, S'=exp(g_last)S+K^T(exp(g_last-g)D).
// Mode 1 keeps these products in FP32. Mode 2 uses fdot2 on FP16 K/Q and the state image;
// the live state, triangular inverse, deltas and accumulators remain FP32.
// No separate allocation: y is documented scratch, and holds L/P/g. The scan writes unnormalised
// FP16 output into y16, then a separate norm pass consumes it in-place. This extra rounding is
// intentional and is covered by numerical (not byte-equality) tests.
constexpr int R2W_CH = 16;
constexpr int R2W_DV = 32;
constexpr int R2W_KP = S + 4;
constexpr int R2W_HF = 2 * R2W_CH * R2W_CH + R2W_CH;
typedef _Float16 r2w_h2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float r2w_dot(unsigned a, unsigned b, float v) {
#if defined(__gfx1030__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(r2w_h2, a), __builtin_bit_cast(r2w_h2, b), v, false);
#else
    const r2w_h2 x = __builtin_bit_cast(r2w_h2, a), y = __builtin_bit_cast(r2w_h2, b);
    return fmaf((float)x[1], (float)y[1], fmaf((float)x[0], (float)y[0], v));
#endif
}

// One block per key head and chunk: Q/K Gram products shared by its three value heads.
__global__ void __launch_bounds__(128) gdn_r2wy_prep_kernel(
    const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ tp, int64_t T) {
    __shared__ float sk[R2W_CH][S + 1], sq[R2W_CH][S + 1];
    __shared__ float kk[R2W_CH][R2W_CH + 1], qk[R2W_CH][R2W_CH + 1];
    __shared__ float inv[HV / HK][R2W_CH][R2W_CH + 1];
    const int tid=threadIdx.x, lane=tid&31, wave=tid>>5, qh=blockIdx.y;
    const int64_t tb=(int64_t)blockIdx.x*R2W_CH;
    const int n=(int)min((int64_t)R2W_CH,T-tb);
    for(int p=tid;p<R2W_CH*S;p+=128) {
        const int t=p/S,r=p%S;
        sk[t][r]=t<n?h[(tb+t)*C+HK*S+qh*S+r]:0.0f;
        sq[t][r]=t<n?h[(tb+t)*C+qh*S+r]:0.0f;
    }
    __syncthreads();
    for(int p=tid;p<R2W_CH*R2W_CH;p+=128) {
        const int t=p/R2W_CH,i=p%R2W_CH;
        float a0=0,a1=0,b0=0,b1=0;
        if(i<=t) {
#pragma unroll 4
            for(int r=0;r<S;r+=2) {
                a0=fmaf(sk[t][r],sk[i][r],a0); a1=fmaf(sk[t][r+1],sk[i][r+1],a1);
                b0=fmaf(sq[t][r],sk[i][r],b0); b1=fmaf(sq[t][r+1],sk[i][r+1],b1);
            }
        }
        kk[t][i]=a0+a1; qk[t][i]=b0+b1;
    }
    __syncthreads();
    if(wave>=HV/HK) return;
    const int i=lane&15, vh=qh+wave*HK;
    // Two duplicate half waves make shuffle width=16 explicit and keep all lanes active.
    float gam=i<n?gate[(tb+i)*HV+vh]:0.f;
    const float bet=i<n?beta[(tb+i)*HV+vh]:0.f;
#pragma unroll
    for(int off=1;off<16;off<<=1) {
        const float g=__shfl_up_sync(0xffffffffu,gam,off,16);
        if(i>=off) gam+=g;
    }
    for(int t=0;t<R2W_CH;++t) {
        const float gt=__shfl_sync(0xffffffffu,gam,t,16),bt=__shfl_sync(0xffffffffu,bet,t,16);
        if(lane<16) inv[wave][t][i]=i<t?bt*expf(gt-gam)*kk[t][i]:(i==t?1.f:0.f);
    }
    __syncwarp();
    for(int t=1;t<R2W_CH;++t) {
        float v=0.f;
#pragma unroll
        for(int k=0;k<R2W_CH;++k)
            if(k<t) v=fmaf(-inv[wave][t][k],inv[wave][k][i],v);
        __syncwarp();
        if(lane<16 && i<t) inv[wave][t][i]=v;
        __syncwarp();
    }
    float* dst=tp+((int64_t)blockIdx.x*HV+vh)*R2W_HF;
    for(int t=0;t<R2W_CH;++t) {
        const float gt=__shfl_sync(0xffffffffu,gam,t,16);
        if(lane<16) {
            dst[t*R2W_CH+i]=inv[wave][t][i];
            dst[R2W_CH*R2W_CH+t*R2W_CH+i]=i<=t?expf(gt-gam)*qk[t][i]:0.f;
        }
    }
    if(lane<16) dst[2*R2W_CH*R2W_CH+i]=gam;
}

// 128 threads per 32 columns; eight state rows and four columns per thread.
// FP32 LDS = 39 KiB; fdot2 LDS = 22.5 KiB. No tensor-matrix instructions.
template<bool H2>
__global__ void __launch_bounds__(128) gdn_r2wy_scan_kernel(
    float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ beta,
    const float* __restrict__ tp, uint16_t* __restrict__ out, int64_t T, int64_t ld) {
    using Elem=typename std::conditional<H2,_Float16,float>::type;
    __shared__ __align__(16) Elem sk[R2W_CH][R2W_KP],sq[R2W_CH][R2W_KP];
    __shared__ __align__(16) Elem ss[R2W_DV][R2W_KP]; // transpose: fdot2's adjacent input rows form one word
    __shared__ float sy[R2W_CH][R2W_DV],sd[R2W_CH][R2W_DV],sdd[R2W_CH][R2W_DV];
    const int tid=threadIdx.x, tt=tid>>3, vv=4*(tid&7), vh=blockIdx.y,qh=vh%HK,c0=blockIdx.x*R2W_DV;
    constexpr int SR=S/R2W_CH;
    float st[SR][4];
#pragma unroll
    for(int r=0;r<SR;++r) {
#pragma unroll
        for(int j=0;j<4;++j) {
            const float x=state[(size_t)(tt*SR+r)*HV*S+vh*S+c0+vv+j];
            st[r][j]=x;ss[vv+j][tt*SR+r]=(Elem)x;
        }
    }
    const int nch=(int)((T+R2W_CH-1)/R2W_CH);
    for(int ch=0;ch<nch;++ch) {
        const int64_t tb=(int64_t)ch*R2W_CH;
        const int n=(int)min((int64_t)R2W_CH,T-tb);
        for(int p=tid;p<R2W_CH*S;p+=128) {
            const int t=p/S,r=p%S;
            sk[t][r]=(Elem)(t<n?h[(tb+t)*C+HK*S+qh*S+r]:0.f);
            sq[t][r]=(Elem)(t<n?h[(tb+t)*C+qh*S+r]:0.f);
        }
        const float* src=tp+((int64_t)ch*HV+vh)*R2W_HF;
        float tr[R2W_CH],pr[R2W_CH];
#pragma unroll
        for(int j=0;j<R2W_CH;++j) {
            tr[j]=src[tt*R2W_CH+j];
            pr[j]=src[R2W_CH*R2W_CH+tt*R2W_CH+j];
        }
        const float gam=src[2*R2W_CH*R2W_CH+tt],glast=src[R2W_HF-1];
        const float eg=expf(gam),bet=tt<n?beta[(tb+tt)*HV+vh]:0.f;
        float4 v=tt<n?*reinterpret_cast<const float4*>(h+(tb+tt)*C+2*HK*S+vh*S+c0+vv):make_float4(0,0,0,0);
        __syncthreads();
        float x[4]={},q[4]={};
#pragma unroll 4
        for(int r=0;r<S;r+=2) {
            if constexpr(H2) {
                const unsigned k=*reinterpret_cast<const unsigned*>(&sk[tt][r]),a=*reinterpret_cast<const unsigned*>(&sq[tt][r]);
#pragma unroll
                for(int j=0;j<4;++j) {
                    const unsigned w=*reinterpret_cast<const unsigned*>(&ss[vv+j][r]);
                    x[j]=r2w_dot(k,w,x[j]);q[j]=r2w_dot(a,w,q[j]);
                }
            } else {
                const float k0=sk[tt][r],k1=sk[tt][r+1],a0=sq[tt][r],a1=sq[tt][r+1];
#pragma unroll
                for(int j=0;j<4;++j) {
                    const float s0=ss[vv+j][r],s1=ss[vv+j][r+1];
                    x[j]=fmaf(k1,s1,fmaf(k0,s0,x[j]));q[j]=fmaf(a1,s1,fmaf(a0,s0,q[j]));
                }
            }
        }
        sy[tt][vv]=bet*(v.x-eg*x[0]);sy[tt][vv+1]=bet*(v.y-eg*x[1]);
        sy[tt][vv+2]=bet*(v.z-eg*x[2]);sy[tt][vv+3]=bet*(v.w-eg*x[3]);
        __syncthreads();
        float d[4]={};
#pragma unroll
        for(int i=0;i<R2W_CH;++i)
#pragma unroll
            for(int j=0;j<4;++j) d[j]=fmaf(tr[i],sy[i][vv+j],d[j]);
        const float de=expf(glast-gam);
#pragma unroll
        for(int j=0;j<4;++j) {sd[tt][vv+j]=d[j];sdd[tt][vv+j]=de*d[j];}
        __syncthreads();
        float o[4]={eg*q[0],eg*q[1],eg*q[2],eg*q[3]};
#pragma unroll
        for(int i=0;i<R2W_CH;++i)
#pragma unroll
            for(int j=0;j<4;++j) o[j]=fmaf(pr[i],sd[i][vv+j],o[j]);
        if(tt<n) {
#pragma unroll
            for(int j=0;j<4;++j) out[(tb+tt)*ld+vh*S+c0+vv+j]=__half_as_ushort(__float2half_rn(o[j]*rsqrtf((float)S)));
        }
        const float decay=expf(glast);
#pragma unroll
        for(int r=0;r<SR;++r)
#pragma unroll
            for(int j=0;j<4;++j) st[r][j]*=decay;
#pragma unroll
        for(int t=0;t<R2W_CH;++t) {
#pragma unroll
            for(int r=0;r<SR;++r) {
                const float k=(float)sk[t][tt*SR+r];
#pragma unroll
                for(int j=0;j<4;++j) st[r][j]=fmaf(k,sdd[t][vv+j],st[r][j]);
            }
        }
#pragma unroll
        for(int r=0;r<SR;++r)
#pragma unroll
            for(int j=0;j<4;++j) ss[vv+j][tt*SR+r]=(Elem)st[r][j];
        __syncthreads();
    }
#pragma unroll
    for(int r=0;r<SR;++r)
#pragma unroll
        for(int j=0;j<4;++j) state[(size_t)(tt*SR+r)*HV*S+vh*S+c0+vv+j]=st[r][j];
}

__global__ void __launch_bounds__(128) gdn_r2wy_norm_kernel(
    const float* __restrict__ z,const float* __restrict__ gamma,float eps,
    uint16_t* __restrict__ y16,int64_t rows,int64_t ld) {
    __shared__ float sums[4];
    const int d=threadIdx.x,lane=d&31,wave=d>>5;
    for(int64_t row=blockIdx.x;row<rows;row+=gridDim.x) {
        const int64_t t=row/HV,h=row%HV;
        const float y=__half2float(__ushort_as_half(y16[t*ld+h*S+d]));
        float sum=warp_sum(y*y);
        if(lane==0)sums[wave]=sum;
        __syncthreads();
        const float ss=sums[0]+sums[1]+sums[2]+sums[3];
        const float v=y*rsqrtf(ss*(1.f/S)+eps)*gamma[d]*sigm(z[row*S+d]);
        y16[t*ld+h*S+d]=__half_as_ushort(__float2half_rn(v));
        __syncthreads();
    }
}

bool gdn_r2wy_arch() {
    static strata::core::PerDeviceFlag<> cache;
    int d=-1;
    return cudaGetDevice(&d)==cudaSuccess && cache.get(d,[](int device) {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p,device)==cudaSuccess &&
            std::strncmp(p.gcnArchName,"gfx1030",7)==0 &&
            (p.gcnArchName[7]=='\0'||p.gcnArchName[7]==':')&&p.warpSize==32;
    });
}
int gdn_r2wy_mode() {
    static const int mode=[] {
        const char* v=std::getenv("STRATA_GDN_RDNA2_WY");
        return v&&std::strcmp(v,"1")==0?1:v&&std::strcmp(v,"2")==0?2:v&&std::strcmp(v,"3")==0?3:0;
    }();
    return mode;
}
bool gdn_r2wy_run(int mode,float* state,const float* h,const float* gate,const float* beta,
    const float* z,const float* gamma,float eps,float* scratch,uint16_t* y16,int64_t T,cudaStream_t stream,int64_t ld) {
    if(mode<1||mode>2||T<16||S!=128||HV%HK!=0||HV/HK>4||!scratch||!y16||!gdn_r2wy_arch())return false;
    // ceil(T/16)*HV*528 floats fits the existing T*HV*S scratch for every T>=16.
    const int nch=(int)((T+R2W_CH-1)/R2W_CH);
    gdn_r2wy_prep_kernel<<<dim3((unsigned)nch,HK),128,0,stream>>>(h,gate,beta,scratch,T);
    if(mode==2)gdn_r2wy_scan_kernel<true><<<dim3(S/R2W_DV,HV),128,0,stream>>>(state,h,beta,scratch,y16,T,ld);
    else gdn_r2wy_scan_kernel<false><<<dim3(S/R2W_DV,HV),128,0,stream>>>(state,h,beta,scratch,y16,T,ld);
    gdn_r2wy_norm_kernel<<<(unsigned)std::min<int64_t>(T*HV,4096),128,0,stream>>>(z,gamma,eps,y16,T*HV,ld);
    return true;
}
