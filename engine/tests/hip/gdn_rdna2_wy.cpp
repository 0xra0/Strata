// gfx1030 WY differential test. Production kernels, random normalized inputs, no model/SSD I/O.
// --bench uses same-binary ABBA with reset state outside timed regions.
// --mode 1|2|3 chooses FP32 WY, fdot2 WY, or reassociated serial FP32.
// Tests and ABBA use the production environment dispatch; forced variants cross-check it.
// --quick omits the 16K case.
#include "strata/prefill/kernels.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace {
constexpr int S=128,HK=16,HV=48,C=10240,R=HV*S;
constexpr uint16_t GUARD=0x7bff;
void ck(cudaError_t e,const char* w){if(e!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",w,cudaGetErrorString(e));std::exit(2);}}
template<class X>X* up(const std::vector<X>&v){X*p=nullptr;ck(cudaMalloc(&p,v.size()*sizeof(X)),"alloc");ck(cudaMemcpy(p,v.data(),v.size()*sizeof(X),cudaMemcpyHostToDevice),"upload");return p;}
template<class X>std::vector<X> down(const X*p,size_t n){std::vector<X>v(n);ck(cudaMemcpy(v.data(),p,n*sizeof(X),cudaMemcpyDeviceToHost),"download");return v;}
float half(uint16_t u){__half_raw r;r.x=u;return __half2float(__half(r));}
struct Input{
 int64_t T;
 std::vector<float> h,g,b,z,gamma,state;
 Input(int64_t n,float decay=2,float scale=1,int beta_mode=0):T(n),h(std::max<int64_t>(n,1)*C),g(std::max<int64_t>(n,1)*HV),b(g.size()),z(std::max<int64_t>(n,1)*R),gamma(S),state(S*R){
  std::mt19937 rng(1109);std::normal_distribution<float> normal(0,1);std::uniform_real_distribution<float> uniform(0,1);
  for(auto&x:h)x=normal(rng);
  for(int64_t t=0;t<n;++t){float*row=h.data()+t*C;for(int j=0;j<2*HK;++j){double ss=0;for(int r=0;r<S;++r)ss+=double(row[j*S+r])*row[j*S+r];for(int r=0;r<S;++r)row[j*S+r]/=std::sqrt(ss+1e-6);}for(int r=2*HK*S;r<C;++r)row[r]*=scale;}
  for(auto&x:g)x=-decay*uniform(rng);for(auto&x:b)x=beta_mode==1?0.f:beta_mode==2?1.f:uniform(rng);
  for(auto&x:z)x=normal(rng);for(auto&x:gamma)x=.5f+uniform(rng);for(auto&x:state)x=.1f*scale*normal(rng);
 }
};
struct Dev{
 float *h,*g,*b,*z,*gamma,*state,*s0,*scratch;
 uint16_t*y;int64_t T,ld;
 explicit Dev(const Input&v,int pad=8):h(up(v.h)),g(up(v.g)),b(up(v.b)),z(up(v.z)),gamma(up(v.gamma)),state(up(v.state)),s0(up(v.state)),T(v.T),ld(R+pad){
  scratch=up(std::vector<float>(std::max<int64_t>(T,1)*R+64,123.f));
  y=up(std::vector<uint16_t>(std::max<int64_t>(T,1)*ld+64,GUARD));
 }
 ~Dev(){for(void*p:{(void*)h,(void*)g,(void*)b,(void*)z,(void*)gamma,(void*)state,(void*)s0,(void*)scratch,(void*)y})ck(cudaFree(p),"free");}
 void reset(){ck(cudaMemcpy(state,s0,S*R*sizeof(float),cudaMemcpyDeviceToDevice),"reset");}
 void run(int variant,int64_t start=0,int64_t n=-1){
  if(n<0)n=T;
  if(variant<0)strata::prefill::gdn_recurrence(state,h+start*C,g+start*HV,b+start*HV,z+start*R,gamma,1e-6f,scratch,y+start*ld,n,nullptr,ld);
  else strata::prefill::gdn_recurrence_variant(variant,state,h+start*C,g+start*HV,b+start*HV,z+start*R,gamma,1e-6f,scratch,y+start*ld,n,nullptr,ld);
 }
};
struct Out{std::vector<float>st;std::vector<uint16_t>y;bool scratch_guard;};
Out run(Dev&d,int variant,int64_t split=0){d.reset();if(split){d.run(variant,0,split);d.run(variant,split,d.T-split);}else d.run(variant);ck(cudaDeviceSynchronize(),"sync");const auto guard=down(d.scratch+std::max<int64_t>(d.T,1)*R,64);return {down(d.state,S*R),down(d.y,std::max<int64_t>(d.T,1)*d.ld+64),std::all_of(guard.begin(),guard.end(),[](float x){return x==123.f;})};}
struct Err{double e2=0,r2=0,mx=0,refmax=0;bool finite=true;void add(double a,double b){finite&=std::isfinite(a)&&std::isfinite(b);e2+=(a-b)*(a-b);r2+=a*a;mx=std::max(mx,std::abs(a-b));refmax=std::max(refmax,std::abs(a));}double rms()const{return std::sqrt(e2/std::max(r2,1e-30));}};
bool compare(const Out&a,const Out&b,const Dev&d,const char*tag,int mode){
 Err y,s;bool guards=a.scratch_guard&&b.scratch_guard;
 for(int64_t t=0;t<d.T;++t){for(int r=0;r<R;++r)y.add(half(a.y[t*d.ld+r]),half(b.y[t*d.ld+r]));for(int r=R;r<d.ld;++r)guards&=b.y[t*d.ld+r]==GUARD;}
 for(size_t i=d.T*d.ld;i<b.y.size();++i)guards&=b.y[i]==GUARD;
 for(size_t i=0;i<a.st.size();++i)s.add(a.st[i],b.st[i]);
 // Mode 1 differences include one FP16 unnormalised-output staging; state products stay FP32.
 const double st_tol=mode==2?0.003:2e-5;
 const bool ok=guards&&y.finite&&s.finite&&y.rms()<=.003&&y.mx<=.02*y.refmax+1e-5&&s.rms()<=st_tol&&s.mx<=.02*s.refmax+1e-5;
 std::printf("%s %s mode=%d T=%lld ld=%lld y_rms=%.8g y_max=%.8g state_rms=%.8g state_max=%.8g guards=%d\n",ok?"PASS":"FAIL",tag,mode,(long long)d.T,(long long)d.ld,y.rms(),y.mx,s.rms(),s.mx,guards);
 return ok;
}
bool cpu(const Input&in,const Out&o,int64_t ld){
 Err y,st;
 for(int vh:{0,23,47}){const int qh=vh%HK;std::vector<double>s(S*S),d(S),out(S);for(int r=0;r<S;++r)for(int c=0;c<S;++c)s[r*S+c]=in.state[r*R+vh*S+c];
 for(int64_t t=0;t<in.T;++t){const float*row=in.h.data()+t*C;const float*q=row+qh*S,*k=row+HK*S+qh*S,*v=row+2*HK*S+vh*S;const double a=std::exp(in.g[t*HV+vh]),b=in.b[t*HV+vh];
 for(auto&x:s)x*=a;
 for(int c=0;c<S;++c){double p=0;for(int r=0;r<S;++r)p+=k[r]*s[r*S+c];d[c]=b*(v[c]-p);}
 double ss=0;for(int c=0;c<S;++c){double p=0;for(int r=0;r<S;++r){s[r*S+c]+=k[r]*d[c];p+=q[r]*s[r*S+c];}out[c]=p/std::sqrt(double(S));ss+=out[c]*out[c];}
 for(int c=0;c<S;++c)y.add(out[c]/std::sqrt(ss/S+1e-6)*in.gamma[c]/(1+std::exp(-in.z[t*R+vh*S+c])),half(o.y[t*ld+vh*S+c]));
 }
 for(int r=0;r<S;++r)for(int c=0;c<S;++c)st.add(s[r*S+c],o.st[r*R+vh*S+c]);
 }
 const bool ok=y.finite&&st.finite&&y.rms()<=.003&&st.rms()<=.003;
 std::printf("%s independent_fp64 T=%lld y_rms=%.8g state_rms=%.8g\n",ok?"PASS":"FAIL",(long long)in.T,y.rms(),st.rms());return ok;
}
float time_arm(Dev&d,int variant,int reps){
 cudaEvent_t a,b;ck(cudaEventCreate(&a),"event");ck(cudaEventCreate(&b),"event");std::vector<float>v;
 for(int i=-2;i<reps;++i){d.reset();ck(cudaEventRecord(a),"record");d.run(variant);ck(cudaEventRecord(b),"record");ck(cudaEventSynchronize(b),"sync");float ms;ck(cudaEventElapsedTime(&ms,a,b),"time");if(i>=0)v.push_back(ms);}
 ck(cudaEventDestroy(a),"free event");ck(cudaEventDestroy(b),"free event");std::sort(v.begin(),v.end());return v[v.size()/2];
}
}
int main(int argc,char**argv){
 int mode=1;bool bench=false,quick=false;int64_t only=0;int reps=7;
 for(int i=1;i<argc;++i){if(!std::strcmp(argv[i],"--mode")&&i+1<argc)mode=std::atoi(argv[++i]);else if(!std::strcmp(argv[i],"--bench"))bench=true;else if(!std::strcmp(argv[i],"--quick"))quick=true;else if(!std::strcmp(argv[i],"--T")&&i+1<argc)only=std::atoll(argv[++i]);else if(!std::strcmp(argv[i],"--reps")&&i+1<argc)reps=std::atoi(argv[++i]);else return 2;}
 if(mode<1||mode>3||reps<1)return 2;
 const char mode_env[2]={char('0'+mode),0};setenv("STRATA_GDN_RDNA2_WY",mode_env,1);
 setenv("STRATA_GDN_HEAD","1",1);setenv("STRATA_GDN_PP","2",1);setenv("STRATA_GDN_RDNA2","2",1);setenv("STRATA_GDN_NOY","1",1);setenv("STRATA_GDN_CHUNKED","0",1);
 cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,0),"props");
 if(std::strncmp(p.gcnArchName,"gfx1030",7)||(p.gcnArchName[7]&&p.gcnArchName[7]!=':')||p.warpSize!=32){std::printf("INELIGIBLE device=%s\n",p.gcnArchName);return 77;}
 const int variant=mode+7,prod=-1;int fails=0;
 if(bench){for(int64_t T:(only?std::vector<int64_t>{only}:std::vector<int64_t>{2048,8192,16384})){
   Input in(T);Dev d(in);const Out ref=run(d,11),cand=run(d,prod);fails+=!compare(ref,cand,d,"bench-parity",mode);fails+=!compare(cand,run(d,variant),d,"production-dispatch",mode);
   const float a0=time_arm(d,11,reps),b0=time_arm(d,prod,reps),b1=time_arm(d,prod,reps),a1=time_arm(d,11,reps);
   std::printf("ABBA baseline=DPP8_NOY mode=%d T=%lld a0=%.6f b0=%.6f b1=%.6f a1=%.6f baseline_ms=%.6f candidate_ms=%.6f speedup=%.6f\n",mode,(long long)T,a0,b0,b1,a1,(a0+a1)/2,(b0+b1)/2,(a0+a1)/(b0+b1));
 }}else{
  std::vector<int64_t>lens=only?std::vector<int64_t>{only}:std::vector<int64_t>{0,1,15,16,17,31,32,33,63,64,65,257,2051};
  if(!quick&&!only)lens.push_back(16385);
  for(int64_t T:lens){Input in(T);for(int pad:{0,1,8}){if(T>257&&pad!=8)continue;Dev d(in,pad);const Out ref=run(d,11),cand=run(d,prod);fails+=!compare(ref,cand,d,"boundary",mode);if(T==16||T==65)fails+=!compare(cand,run(d,variant),d,"production-dispatch",mode);if(T==65&&pad==8)fails+=!cpu(in,cand,d.ld);if(T==257&&pad==8)fails+=!compare(cand,run(d,prod,129),d,"continuation",mode);}}
  if(!only){for(float decay:{0.f,.01f,64.f}){Input in(2051,decay,16);Dev d(in);fails+=!compare(run(d,11),run(d,prod),d,"decay-stress",mode);}for(int b:{1,2}){Input in(65,.01f,1,b);Dev d(in);const Out cand=run(d,prod);fails+=!compare(run(d,11),cand,d,"beta-extreme",mode);fails+=!cpu(in,cand,d.ld);}}
 }
 std::printf("FAILURES: %d\n",fails);return fails?1:0;
}
