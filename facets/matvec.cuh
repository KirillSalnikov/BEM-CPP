// Shared CUDA kernels for the two-polarization surface operator.
// Included inside prism::facets::mfree. K is an axial surface current.
#pragma once
struct alignas(8) F {
    float x,y;
    __device__ F operator+(F b)const{return {x+b.x,y+b.y};}
    __device__ F operator-(F b)const{return {x-b.x,y-b.y};}
    __device__ F operator*(F b)const{return {x*b.x-y*b.y,y*b.x+x*b.y};}
    __device__ F operator*(float v)const{return {x*v,y*v};}
    __device__ F times_i()const{return {-y,x};}
};
static_assert(sizeof(F)==sizeof(C));
struct PointData {double x,y,z;float area;int start,end;};
struct Plane {
    float a[3],b[3];
    __device__ F test(int u,const F* j)const {
        return u?j[0]*a[0]+j[1]*a[1]+j[2]*a[2]:
            j[0]*(-b[0])+j[1]*(-b[1])+j[2]*(-b[2]);
    }
};
struct Range {int begin,end,slot;}; // negative slot for a shared planar parent
template<int n> struct CurrentArray {F j[n][3],k[n][3];};
using Currents=CurrentArray<2>;
struct Medium {F m,eps,scale; double real; float tail,resolution;};
struct Layout {
    int nodes;
    const PointData* sites;
    const Plane* plane;
    const Range* intervals;
    const F* saved;
    float4* source;
    Medium mat;
};

__device__ F sum(F a) {
    #pragma unroll
    for(int j=16;j;j/=2) {
        a.x+=__shfl_down_sync(0xffffffff,a.x,j);
        a.y+=__shfl_down_sync(0xffffffff,a.y,j);
    }
    return a;
}
__device__ F phase(double r) {
    // Reducing in FP64 prevents a large ka from destroying the FP32 phase.
    const float s=float(r-nearbyint(r*(.5/pi))*(2*pi));
    F w;
    __sincosf(s,&w.y,&w.x);
    return w;
}
// Reduce a compensated phase to [-pi,pi] before evaluating sin and cos.
__device__ F phase(float r,float tail) {
    constexpr float twopi=float(2*pi),low=float(2*pi-double(twopi));
    const float q=nearbyintf(r*float(.5/pi));
    const float s=fmaf(-q,twopi,r)+fmaf(-q,low,tail);
    F w;
    __sincosf(s,&w.y,&w.x);
    return w;
}

// Compensated distance and Green phases, common to pointwise and blocked products.
template<bool exclude_close>
__device__ __forceinline__ bool split_phase(const Medium& mat,float4 th,float4 tl,
        float4 sh,float4 sl,float* d,float& r2,float& ri,float& r,float& w,F& u,F& v) {
    const float dx=th.x-sh.x,dy=th.y-sh.y,dz=th.z-sh.z;
    const float ex=tl.x-sl.x,ey=tl.y-sl.y,ez=tl.z-sl.z;
    d[0]=dx+ex;d[1]=dy+ey;d[2]=dz+ez;
    // Each coordinate difference is an integer times h. The norm
    // in lattice units is below 4096, so its square is exact in
    // FP32. Keep the small linear and quadratic remainder separately.
    const float high=dx*dx+dy*dy+dz*dz;
    const float low=ex*(2*dx+ex)+ey*(2*dy+ey)+ez*(2*dz+ez);
    r2=high+low;
    if constexpr(exclude_close)if(r2<.25f)return false;
    ri=rsqrtf(r2);
    const float a=__fmul_rn(r2,ri);
    const float b=.5f*ri*(fmaf(-a,a,high)+low);
    r=a+b;
    u=phase(a,b);
    const float s=__fmul_rn(a,mat.m.x);
    v=phase(s,fmaf(a,mat.m.x,-s)+a*mat.tail+b*mat.m.x);
    w=sh.w*ri*ri*ri;
    return true;
}

__global__ void expand_currents(Layout g,const F* y) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=g.nodes)return;
    const auto p=g.plane[i];
    Currents z;
    #pragma unroll
    for(int h=0;h<2;++h) {
        const F* s=y+4*(i+h*g.nodes);
        #pragma unroll
        for(int d=0;d<3;++d) {
            z.j[h][d]=s[0]*p.a[d]+s[1]*p.b[d];
            z.k[h][d]=s[2]*p.a[d]+s[3]*p.b[d];
        }
    }
    // Adjacent source lanes read the same physical component. Coordinates
    // are rounded to an exact binary lattice plus a small signed remainder.
    const auto t=g.sites[i];
    const float h=g.mat.resolution;
    const auto x=nearbyintf(float(t.x)/h)*h, y0=nearbyintf(float(t.y)/h)*h;
    const auto z0=nearbyintf(float(t.z)/h)*h;
    g.source[i]=make_float4(x,y0,z0,t.area);
    g.source[i+g.nodes]=make_float4(float(t.x-x),float(t.y-y0),float(t.z-z0),0.f);
    #pragma unroll
    for(int k=0;k<3;++k) {
        g.source[(2+k)*g.nodes+i]=make_float4(z.j[0][k].x,z.j[0][k].y,z.j[1][k].x,z.j[1][k].y);
        g.source[(5+k)*g.nodes+i]=make_float4(z.k[0][k].x,z.k[0][k].y,z.k[1][k].x,z.k[1][k].y);
    }
}

// Same I_x(8,8) as the FFT spectrum. Reflect first to avoid subtracting
// a nearly unit value in the tail. The coefficients are binom(7+k,k).
__device__ __forceinline__ float split_correction(float r,bool near,float radius) {
    const float x=fminf(r*(1.f/radius),1.f);
    const float a=fminf(x,1.f-x),t=1.f-a;
    float p=fmaf(3432.f,t,1716.f);
    p=fmaf(p,t,792.f); p=fmaf(p,t,330.f); p=fmaf(p,t,120.f);
    p=fmaf(p,t,36.f);  p=fmaf(p,t,8.f);   p=fmaf(p,t,1.f);
    const float a2=a*a,a4=a2*a2,tail=(a4*a4)*p;
    const float w=(near==(x<=.5f))?tail:1.f-tail;
    return near?-w:w;
}

// One warp per target. Each thread carries its own position in the short
// sorted list of corrected source intervals. There is no dense mask.
inline constexpr int field_stride=8192;
template<bool split,bool correction=false,bool local=false,class Offset=int,bool orbit=false,bool exclude_close=false,
         bool paired=false,bool short_list=false>
__global__ void distant_field(Layout g,F* result,int first=0,
                              const Offset* offsets=nullptr,const Correction* pairs=nullptr,
                              const int* ids=nullptr,const int* owner=nullptr,const int* order=nullptr,
                              float radius=Correction::radius,const float4* second=nullptr,F* other=nullptr) {
    // The local path can reuse one evaluation of the Green functions
    // for a second incident direction. The two polarizations stay together.
    static_assert(!paired || local);
    static_assert(!short_list || local);
    constexpr int rays=paired?2:1,polarizations=2*rays;
    const int target=first+blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    if(target>=g.nodes)return;
    const int i=local?order[target]:target;
    const auto t=g.sites[i];
    const auto mat=g.mat;
    const auto th=g.source[i],tl=g.source[i+g.nodes];
    int pos=t.start;
    Range next=g.intervals[pos];
    CurrentArray<polarizations> sum_field{};
    // Each lane adds at most 256 source fields before starting a new
    // partial sum. This limits cancellation on very large surfaces.
    constexpr int stride=field_stride;
    // With D6h lists, one row is shared. Only source indices change.
    // Use the physical coordinates and currents at the mapped indices.
    const int image=orbit?owner[i]:0;
    const int box=orbit?image%g.nodes:(local?owner[i]:i);
    const Offset begin=(correction||local)?offsets[box]:0;
    // The global pFFT pair index is wide. A single row still fits in int.
    const int count=(correction||local)?int(offsets[box+1]-begin):g.nodes;
    // A checked single chunk lets the compiler drop the second set of
    // accumulators (48 floats for two rays) throughout the hot loop.
    for(int base=0;base<(short_list?1:count);base+=stride) {
        const int stop=short_list?count:min(count,base+stride);
        CurrentArray<polarizations> part{};
        for(int idx=base+lane;idx<stop;idx+=32) {
            int j=idx;
            bool corrected_panel=false;
            if constexpr(correction) {
                const int code=pairs[begin+idx].code;
                corrected_panel=code<0;
                j=corrected_panel?~code:code;
                if constexpr(orbit)j=ids[(image-box)+j];
            }
            else {
                if constexpr(local)j=ids[begin+idx];
                while(j>=next.end) {
                    if(++pos<t.end)next=g.intervals[pos];
                    else next={g.nodes,g.nodes,0};
                }
                if(j>=next.begin)continue;
            }
            float r,ri,r2,d[3],w;
            F u,v;
            if constexpr(split) {
                const auto sh=g.source[j],sl=g.source[g.nodes+j];
                if(!split_phase<exclude_close>(mat,th,tl,sh,sl,d,r2,ri,r,w,u,v))continue;
            } else {
                const auto src=g.sites[j];
                const double x=t.x-src.x,y=t.y-src.y,z=t.z-src.z;
                const double z2=x*x+y*y+z*z;
                if constexpr(exclude_close)if(z2<.25)continue;
                ri=rsqrtf(float(z2));
                const double phase_r=z2*ri*(1.5-.5*z2*double(ri)*ri);
                d[0]=float(x);d[1]=float(y);d[2]=float(z);
                r=float(phase_r);r2=float(z2);w=src.area*ri*ri*ri;
                u=phase(phase_r);v=phase(phase_r*mat.real);
            }
            if constexpr(correction)w*=split_correction(r,corrected_panel,radius);
            if(mat.m.y!=0.f)v=v*__expf(-r*mat.m.y);
            const auto c0=F{-1.f,r}*u,cm=F{-1.f-r*mat.m.y,r*mat.m.x}*v;
            const F c=(c0-cm)*w,cc=(c0-mat.eps*cm)*w;
            const F a=(u-mat.eps*v)*(float(r2)*w)+c;
            const F b=(a+c*2.f)*(-ri*ri);
            #pragma unroll
            for(int q=0;q<rays;++q) {
                const auto source=q?second:g.source;
                Currents cur;
                #pragma unroll
                for(int p=0;p<3;++p) {
                    const auto s=source[(2+p)*g.nodes+j],t0=source[(5+p)*g.nodes+j];
                    cur.j[0][p]={s.x,s.y};cur.j[1][p]={s.z,s.w};
                    cur.k[0][p]={t0.x,t0.y};cur.k[1][p]={t0.z,t0.w};
                }
                #pragma unroll
                for(int h=0;h<2;++h) {
                    const F* J=cur.j[h];const F* K=cur.k[h];
                    const F bj=b*(J[0]*d[0]+J[1]*d[1]+J[2]*d[2]);
                    const F bk=b*(K[0]*d[0]+K[1]*d[1]+K[2]*d[2]);
                    #pragma unroll
                    for(int p=0;p<3;++p) {
                        const int l=(p+1)%3,k=(p+2)%3;
                        const F curl_j=J[k]*d[l]-J[l]*d[k],curl_k=K[k]*d[l]-K[l]*d[k];
                        part.j[2*q+h][p]=part.j[2*q+h][p]-c*curl_j-(K[p]*a+bk*d[p]).times_i();
                        part.k[2*q+h][p]=part.k[2*q+h][p]-cc*curl_k+(J[p]*a+bj*d[p]).times_i();
                    }
                }
            }
        }
        #pragma unroll
        for(int h=0;h<polarizations;++h) {
            #pragma unroll
            for(int p=0;p<3;++p) {
                sum_field.j[h][p]=sum_field.j[h][p]+part.j[h][p];
                sum_field.k[h][p]=sum_field.k[h][p]+part.k[h][p];
            }
        }
    }
    const auto frame=g.plane[i];
    #pragma unroll
    for(int h=0;h<polarizations;++h) {
        F* out=(h<2?result:other)+4*(i+(h%2)*g.nodes);
        #pragma unroll
        for(int u=0;u<2;++u) {
            const auto sj=sum(frame.test(u,sum_field.j[h]));
            const auto sk=sum(frame.test(u,sum_field.k[h]));
            if(!lane){
                if constexpr(correction){out[u]=out[u]+sj;out[u+2]=out[u+2]+sk;}
                else {out[u]=sj;out[u+2]=sk;}
            }
        }
    }
}

__global__ void scale_input(int n,F factor,F* b) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n && (i&2))b[i]=b[i]*factor;
}

#ifdef PRISM_PFFT
// The split-phase kernel stores area/(4*pi). FFT spectra include 1/(4*pi).
__global__ void pack_fft(Layout g,F* fields,int pol=-1) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=g.nodes)return;
    const float area=g.sites[i].area*float(4*pi);
    for(int k=0;k<6;k++){
        const auto v=g.source[(k+2)*g.nodes+i];
        fields[6*i+k]=(pol==1?F{v.z,v.w}:F{v.x,v.y})*area;
        if(pol<0)fields[6*(i+g.nodes)+k]=F{v.z,v.w}*area;
    }
}
__global__ void unpack_fft(Layout g,const F* fields,F* out,int pol=-1) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=g.nodes)return;
    for(int h=0;h<(pol<0?2:1);h++)for(int k=0;k<4;k++){
        int j=i+h*g.nodes;
        out[4*(pol==1?i+g.nodes:j)+k]=g.plane[i].test(k%2,fields+6*j+3*(k/2));
    }
}
#endif
