// Matrix-free application of the same four-current Müller discretization.
// This file is included inside prism::facets, after the mapped quadrature.
// A single residual polynomial acts on both polarizations. Their common
// geometry and Green functions are evaluated once per source/target pair.
#pragma once
namespace mfree {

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
struct Currents {F j[2][3],k[2][3];};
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
__device__ __forceinline__ float split_correction(float r,bool near) {
    const float x=fminf(r*(1.f/Correction::radius),1.f);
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
template<bool split,bool correction=false,bool local=false,class Offset=int,bool orbit=false>
__global__ void distant_field(Layout g,F* result,int first=0,
                              const Offset* offsets=nullptr,const Correction* pairs=nullptr,
                              const int* ids=nullptr,const int* owner=nullptr,const int* order=nullptr) {
    const int target=first+blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    if(target>=g.nodes)return;
    const int i=local?order[target]:target;
    const auto t=g.sites[i];
    const auto mat=g.mat;
    const auto th=g.source[i],tl=g.source[i+g.nodes];
    int pos=t.start;
    Range next=g.intervals[pos];
    Currents sum_field{};
    // Each lane adds at most 256 source fields before starting a new
    // partial sum. This limits cancellation on very large surfaces.
    constexpr int stride=8192;
    // With D6h lists, one row is shared. Only source indices change.
    // Use the physical coordinates and currents at the mapped indices.
    const int image=orbit?owner[i]:0;
    const int box=orbit?image%g.nodes:(local?owner[i]:i);
    const Offset begin=(correction||local)?offsets[box]:0;
    // The global pFFT pair index is wide. A single row still fits in int.
    const int count=(correction||local)?int(offsets[box+1]-begin):g.nodes;
    for(int base=0;base<count;base+=stride) {
        const int stop=min(count,base+stride);
        Currents part{};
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
                const float dx=th.x-sh.x,dy=th.y-sh.y,dz=th.z-sh.z;
                const float ex=tl.x-sl.x,ey=tl.y-sl.y,ez=tl.z-sl.z;
                d[0]=dx+ex;d[1]=dy+ey;d[2]=dz+ez;
                // Each coordinate difference is an integer times h. The norm
                // in lattice units is below 4096, so its square is exact in
                // FP32. Keep the small linear and quadratic remainder separately.
                const float high=dx*dx+dy*dy+dz*dz;
                const float low=ex*(2*dx+ex)+ey*(2*dy+ey)+ez*(2*dz+ez);
                r2=high+low;
                ri=rsqrtf(r2);
                const float a=__fmul_rn(r2,ri);
                const float b=.5f*ri*(fmaf(-a,a,high)+low);
                r=a+b;
                u=phase(a,b);
                const float s=__fmul_rn(a,mat.m.x);
                v=phase(s,fmaf(a,mat.m.x,-s)+a*mat.tail+b*mat.m.x);
                w=sh.w*ri*ri*ri;
            } else {
                const auto src=g.sites[j];
                const double x=t.x-src.x,y=t.y-src.y,z=t.z-src.z;
                const double z2=x*x+y*y+z*z;
                ri=rsqrtf(float(z2));
                const double phase_r=z2*ri*(1.5-.5*z2*double(ri)*ri);
                d[0]=float(x);d[1]=float(y);d[2]=float(z);
                r=float(phase_r);r2=float(z2);w=src.area*ri*ri*ri;
                u=phase(phase_r);v=phase(phase_r*mat.real);
            }
            if constexpr(correction)w*=split_correction(r,corrected_panel);
            if(mat.m.y!=0.f)v=v*__expf(-r*mat.m.y);
            const auto c0=F{-1.f,r}*u,cm=F{-1.f-r*mat.m.y,r*mat.m.x}*v;
            const F c=(c0-cm)*w,cc=(c0-mat.eps*cm)*w;
            const F a=(u-mat.eps*v)*(float(r2)*w)+c;
            const F b=(a+c*2.f)*(-ri*ri);
            Currents cur;
            #pragma unroll
            for(int p=0;p<3;++p) {
                const auto s=g.source[(2+p)*g.nodes+j],t0=g.source[(5+p)*g.nodes+j];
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
                    part.j[h][p]=part.j[h][p]-c*curl_j-(K[p]*a+bk*d[p]).times_i();
                    part.k[h][p]=part.k[h][p]-cc*curl_k+(J[p]*a+bj*d[p]).times_i();
                }
            }
        }
        #pragma unroll
        for(int h=0;h<2;++h) {
            #pragma unroll
            for(int p=0;p<3;++p) {
                sum_field.j[h][p]=sum_field.j[h][p]+part.j[h][p];
                sum_field.k[h][p]=sum_field.k[h][p]+part.k[h][p];
            }
        }
    }
    const auto frame=g.plane[i];
    #pragma unroll
    for(int h=0;h<2;++h) {
        F* out=result+4*(i+h*g.nodes);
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

#include "near_orbit.hpp"
template<bool reuse=false>
__global__ void corrected_field(Layout g,const F* in,F* out,int first,int end,const unsigned* rev=nullptr) {
    const int i=first+blockDim.y*blockIdx.x+threadIdx.y,lane=threadIdx.x;
    if(i>=end)return;
    const auto t=g.sites[i];
    const bool reflected=reuse && (rev[i]&NearOrbit::flip);
    const float sign=reflected?-1.f:1.f;
    F val[2][4]{};
    for(int p=t.start;p<t.end;++p) {
        const auto s=g.intervals[p];
        const bool self=s.slot<0;
        const size_t start=self?-1-s.slot:s.slot;
        for(int j=s.begin+lane;j<s.end;j+=32) {
            const F* row=g.saved+4*(start+(self?1:3)*(j-s.begin));
            #pragma unroll
            for(int u=0;u<2;++u) {
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const int o=2*u+v;
                    const F c=self?F{}:row[o],cc=self?F{}:row[4+o],a=row[(self?0:8)+o].times_i();
                    #pragma unroll
                    for(int h=0;h<2;++h) {
                        // Pull the four current components into the representative
                        // basis. J is polar, K axial. Their local parities are
                        // (det Q,1) and (1,det Q), respectively.
                        const int l=reflected?int(rev[j]&~NearOrbit::flip):j;
                        const F* input=in+4*(l+h*g.nodes);
                        const F electric=reuse && !v ? input[v]*sign : input[v];
                        const F magnetic=reuse && v ? input[v+2]*sign : input[v+2];
                        val[h][u]=val[h][u]-c*electric-a*magnetic;
                        val[h][u+2]=val[h][u+2]-cc*magnetic+a*electric;
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int h=0;h<2;++h) {
        const int addr=4*(i+h*g.nodes);
        #pragma unroll
        for(int u=0;u<4;++u) {
            const F total=sum(val[h][u]);
            if(!lane) {
                const auto f=out[addr+u]+(reuse && (u==0||u==3)?total*sign:total);
                out[addr+u]=in[addr+u]+(u>=2?g.mat.scale*f:f);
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
__global__ void pack_fft(Layout g,F* fields) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=g.nodes)return;
    const float area=g.sites[i].area*float(4*pi);
    for(int k=0;k<6;k++){
        const auto v=g.source[(k+2)*g.nodes+i];
        fields[6*i+k]=F{v.x,v.y}*area;
        fields[6*(i+g.nodes)+k]=F{v.z,v.w}*area;
    }
}
__global__ void unpack_fft(Layout g,const F* fields,F* out) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=g.nodes)return;
    for(int h=0;h<2;h++)for(int k=0;k<4;k++){
        int j=i+h*g.nodes;
        out[4*j+k]=g.plane[i].test(k%2,fields+6*j+3*(k/2));
    }
}
#endif

#ifdef PRISM_MLFMA
#include "../experiments/mlfma/waves.cuh"
#endif

struct Operator {
#ifdef PRISM_MLFMA
    std::unique_ptr<wave::Solver> ml_solver;
    bool compact=false;
#endif
#ifdef PRISM_PFFT
    std::unique_ptr<DeviceFFT> fft;
    DeviceBuffer<NativeGrid::Offset> offsets_fft;
    DeviceBuffer<Correction> corrections;
#endif
    Layout view{};
    DeviceBuffer<PointData> sites;
    DeviceBuffer<Plane> planes;
    DeviceBuffer<Range> intervals;
    DeviceBuffer<unsigned> rev;
    DeviceBuffer<int> target_row,source_image;
    DeviceBuffer<float4> source;
    bool fast=false;
    DeviceBuffer<float2> saved;
    // Each band owns entire targets. Slot indices restart at zero per band.
    struct Band {int first,end;size_t offset,items;};
    std::vector<Band> bands;
    std::unique_ptr<float2[]> host;
    size_t resident=0,tables=0;
    KrylovStats& stats;

    Operator(const Products& g,const KrylovOptions& opts,QuadratureStats& info,KrylovStats& stats)
        : stats(stats) {
        const double tic=seconds();
        const int np=int(g.points.size());
        if(!supported_patches(g)||np<=0||np>10000000)
            throw std::invalid_argument("unsupported GPU patch geometry for GMRES");
        const auto& m=g.material;
        const auto jump=.5*(Z(1.)+m.eps),scale=1./jump;
        auto pair=[](Z z)->F{return {float(z.real()),float(z.imag())};};
        mapped::Medium mat{{m.m.real(),m.m.imag()},{m.eps.real(),m.eps.imag()},m.scale};
        if(opts.parent.size()!=g.triangles.size())
            throw std::invalid_argument("missing planar parents");
        std::vector<int> parent(np);
        for(size_t j=0;j<g.triangles.size();++j) {
            const auto& s=g.triangles[j];
            std::fill_n(parent.data()+s.first,s.count,opts.parent[j]);
        }
        std::vector<std::vector<mapped::JobPair>> near(np);
        std::vector<V> center;
        std::vector<double> bound;
        for(const auto& s:g.triangles) {
            const V a=(s.a+s.b+s.c)*(1./3.);
            center.push_back(a);
            bound.push_back(sq(g.reach+std::max({length(s.a-a),length(s.b-a),length(s.c-a)})+1.e-10));
        }
        #pragma omp parallel for schedule(dynamic,32)
        for(int i=0;i<np;++i) {
            const auto r=g.points[i].r;
            for(int j=0;j<int(g.triangles.size());++j) {
                const auto& s=g.triangles[j];
                if((r-center[j]).norm2()>bound[j])continue;
                const bool self=i>=s.first && i<s.first+s.count;
                V x=s.f.local(r-s.a);
                if(self)x.z=0.;
                const V foot=self?x:s.closest(x);
                if(self || (x-foot).norm2()<sq(g.reach))near[i].push_back({x,foot,i,j,self});
            }
        }
#ifdef PRISM_MLFMA
        compact=opts.compact_waves;
        ml::Tree tree(g,near,compact);
#endif
        // Once the intervals are known, build bands from the same byte
        // counts as the external planner. Keeping whole targets in one
        // band preserves both the accumulation order and diagonal term.
        constexpr size_t unit=4*sizeof(float2);
        std::vector<size_t> lengths(np);
        size_t used=0,nranges=0,maps=0;
        for(const auto& tri:g.triangles) {
            maps+=sizeof(mapped::Details)+sizeof(mapped::Node)*tri.width;
            for(const auto& row:tri.transfer)maps+=sizeof(double)*row.size();
        }
        for(int i=0;i<np;++i) {
            nranges+=near[i].size();
            for(const auto& k:near[i]) {
                const auto& s=g.triangles[k.patch];
                const bool flat=parent[i]==opts.parent[k.patch];
                lengths[i]+=(flat?1:3)*s.count;
                stats.near+=s.count;
                if(flat)stats.planar+=s.count;
            }
            used+=lengths[i];
        }
        if(nranges>2147483647ULL)
            throw std::runtime_error("too many near intervals for GMRES");
        NearOrbit orbit;
        const bool shared=opts.near_orbits;
        if(shared) {
            const size_t uncompressed=used;
            used=orbit.build(g,opts.parent,near,uncompressed,opts.correction_orbits);
            std::cerr<<"D6h near "<<uncompressed*unit<<" -> "<<used*unit<<" + "
                <<orbit.reverse.size()*sizeof(unsigned)<<" bytes for maps"<<std::endl;
        }
        stats.storage=used*unit;
        const size_t metadata=size_t(np)*(sizeof(PointData)+sizeof(Plane))+nranges*sizeof(Range)
                             +orbit.reverse.size()*sizeof(unsigned)
                             +(orbit.target_row.size()+orbit.source_image.size())*sizeof(int);
        const size_t arnoldi=(size_t(opts.restart+3)*8*np+opts.restart)*sizeof(float2)+size_t(np)*8*sizeof(float4);
        const size_t scratch=std::max(arnoldi,(size_t(256)<<20)+maps);
        size_t available,total;
        checked(cudaMemGetInfo(&available,&total),"query GMRES memory");
        // Account for the angular tree BEFORE choosing the resident prefix.
        // Otherwise a host window can fill the budget and crowd out MLFMA.
#ifdef PRISM_MLFMA
        constexpr size_t reserve=128ULL<<20;
        const size_t cap=std::min(opts.budget,available>reserve?available-reserve:0);
        if(cap<=metadata+scratch)throw std::runtime_error("insufficient memory for MLFMA");
        ml_solver=std::make_unique<wave::Solver>(g,tree,cap-metadata-scratch);
        stats.ml_levels=int(tree.levels.size());
        stats.ml_bytes=ml_solver->bytes;
        stats.ml_direct=tree.direct;
        std::cerr<<"MLFMA "<<stats.ml_levels<<" levels, "<<stats.ml_bytes
                 <<" bytes, "<<tree.direct<<" local pairs\n";
#endif
        // The pFFT grid is allocated after near assembly. Leave its planned
        // space free now. Count the measured allocation only once in peak.
        const size_t fixed=metadata+scratch+stats.ml_bytes;
        if(opts.fft_reserve>=opts.budget)throw std::runtime_error("insufficient memory for pFFT");
        const size_t near_budget=opts.budget-opts.fft_reserve;
        size_t limit=used;
        if(opts.window && fixed+stats.storage>near_budget) {
            limit=near_budget>fixed+opts.window?(near_budget-fixed-opts.window)/unit:0;
        }
        int first=0;
        if(shared) {
            if(used>limit)throw std::runtime_error("D6h near corrections must fit GPU budget");
            first=np;resident=used;
        } else while(first<np && resident+lengths[first]<=limit)resident+=lengths[first++];
        if(resident)bands.push_back({0,first,0,resident});
        size_t offset=resident;
        while(first<np) {
            const int begin=first;
            size_t items=0;
            while(first<np && items+lengths[first]<=opts.window/unit)items+=lengths[first++];
            if(!items)throw std::runtime_error("a GMRES near target exceeds the window");
            bands.push_back({begin,first,offset,items});
            offset+=items;
            stats.window=std::max(stats.window,items*unit);
            ++stats.windows;
        }
        stats.host=stats.storage-resident*unit;
        tables=metadata+resident*unit+stats.window+stats.ml_bytes;
        const size_t need=tables+scratch;
        std::cerr<<"packed "<<stats.near<<" corrected pairs, "<<stats.storage<<" bytes, "
                 <<stats.host<<" on host, "<<need<<" total required on GPU\n";
        if(need>near_budget || need+opts.fft_reserve+(128ULL<<20)>available)
            throw std::runtime_error("insufficient GPU memory for near interactions and GMRES basis");
        std::vector<Range> offsets;
        std::vector<PointData> coordinates;
        std::vector<Plane> frames;
        coordinates.reserve(np);frames.reserve(np);offsets.reserve(nranges);
        for(const auto& band:bands) {
            if(band.items>2147483647ULL)throw std::runtime_error("GMRES band exceeds packed indexing limit");
            size_t slot=0;
            for(int i=band.first;i<band.end;++i) {
                const auto& p=g.points[i];
                const int start=int(offsets.size());
                bool diagonal=false;
                for(auto& k:near[i]) {
                    const auto& s=g.triangles[k.patch];
                    const bool flat=parent[i]==opts.parent[k.patch];
                    if(!shared)k.slot=flat?-1-int(slot):int(slot);
                    diagonal|=k.self;
                    offsets.push_back({s.first,s.first+s.count,k.slot});
                    if(!shared||orbit.owner[i])slot+=(flat?1:3)*s.count;
                }
                if(!diagonal)throw std::runtime_error("missing self interaction");
                coordinates.push_back({p.r.x,p.r.y,p.r.z,float(p.area/(4*pi)),start,int(offsets.size())});
                const auto a=p.f.a,b=p.f.b;
                frames.push_back({{float(a.x),float(a.y),float(a.z)},{float(b.x),float(b.y),float(b.z)}});
            }
            if(slot!=band.items)throw std::logic_error("inconsistent GMRES near band");
        }
        if(shared)rev.put(orbit.reverse.data(),orbit.reverse.size());
        mapped::upload(sites,coordinates);mapped::upload(planes,frames);mapped::upload(intervals,offsets);
        std::vector<Range>().swap(offsets);
        std::vector<Plane>().swap(frames);
        std::vector<PointData>().swap(coordinates);
        saved.reserve(4*resident+stats.window/sizeof(float2));
        if(stats.host)host.reset(new float2[stats.host/sizeof(float2)]);
        mapped::Engine engine;
        engine.setup(g);
        std::vector<mapped::JobPair> jobs;
        for(const auto& band:bands) {
            const bool streamed=band.offset>=resident;
            float2* dst=saved.ptr+(streamed?4*resident:0);
            auto flush=[&]() {
                engine.near<float>(g,nullptr,mat,jobs,info,0,np,dst);
                jobs.clear();
            };
            for(int i=band.first;i<band.end;++i) {
                if(!shared || orbit.owner[i]) {
                    for(const auto& job:near[i]) {
                        jobs.push_back(job);
                        if(jobs.size()>=2048)flush();
                    }
                }
                std::vector<mapped::JobPair>().swap(near[i]);
            }
            if(!jobs.empty())flush();
            if(streamed)saved.get(host.get()+4*(band.offset-resident),4*band.items,4*resident);
        }
        stats.peak=tables+std::max(info.temporary_bytes,arnoldi);
        if(stats.peak>opts.budget)throw std::runtime_error("GMRES arrays exceed budget");
#ifdef PRISM_PFFT
        const size_t fft_cap=std::min<size_t>(opts.budget,available-(128ULL<<20));
        if(stats.peak>=fft_cap)throw std::runtime_error("insufficient GPU memory for pFFT");
        if(opts.correction_orbits) {
            target_row.put(orbit.target_row.data(),orbit.target_row.size());
            source_image.put(orbit.source_image.data(),orbit.source_image.size());
            std::vector<int>().swap(orbit.source_image);
        }
        NativeGrid grid(g,fft_cap-stats.peak,opts.correction_orbits?orbit.owner.data():nullptr);
        if(opts.correction_orbits)std::cerr<<"D6h pFFT stored "<<grid.pairs.size()<<" corrections"<<std::endl;
        fft=std::move(grid.fft);
        offsets_fft.put(grid.offsets.data(),grid.offsets.size());
        if(!grid.pairs.empty())corrections.put(grid.pairs.data(),grid.pairs.size());
        stats.fft_pairs=grid.pairs.size();
        stats.fft_bytes=fft->bytes()+grid.pairs.size()*sizeof(Correction)+grid.offsets.size()*sizeof(NativeGrid::Offset);
        stats.peak+=stats.fft_bytes;
        tables+=stats.fft_bytes;
#endif
        stats.assembly=seconds()-tic;
        info.prepare=stats.assembly-info.integrate;
        double bound2=0.;
        for(const auto& p:g.points)bound2=std::max(bound2,p.r.norm2());
        const double step=std::exp2(std::ceil(std::log2(std::max(1.,std::sqrt(bound2))/2046.)));
        fast=step<=.5 && g.reach>=std::max(.5,2.*step) && m.scale<=3.;
        stats.fast=fast;
        view={np,sites.ptr,planes.ptr,intervals.ptr,reinterpret_cast<F*>(saved.ptr),nullptr,
              {pair(m.m),pair(m.eps),pair(scale),m.m.real(),float(m.m.real()-float(m.m.real())),float(step)}};
    }
    void direct_field(F* b){
        const int n=view.nodes;
        // Bound each launch on display GPUs. Every stripe owns all
        // source contributions for its targets, with no cross-launch sum.
        constexpr int warps=8;
        const int tile=std::max(warps,int(std::min<size_t>(n+warps-1,(size_t(1)<<32)/n)) & ~(warps-1));
        for(int first=0;first<n;first+=tile) {
            const int blocks=(std::min(n-first,tile)+warps-1)/warps;
            if(fast)distant_field<true><<<blocks,dim3(32,warps)>>>(view,b,first);
            else distant_field<false><<<blocks,dim3(32,warps)>>>(view,b,first);
        }
    }
#ifdef PRISM_MLFMA
    void wave_field(F* b) {
        const int n=view.nodes;
        auto& ml=*ml_solver;
        auto owner=ml.layers[0][0]->owner.ptr;
        auto order=ml.layers[0][0]->a.ids;
        const dim3 threads(32,4);
        if(fast)distant_field<true,false,true><<<(n+3)/4,threads>>>(view,b,0,ml.offset.ptr,nullptr,ml.local.ptr,owner,order);
        else distant_field<false,false,true><<<(n+3)/4,threads>>>(view,b,0,ml.offset.ptr,nullptr,ml.local.ptr,owner,order);
        ml.apply(view,b);
    }

    // On entry b holds the first wave product. A compulsory direct audit also
    // warms both paths before timing. Neither transfer nor the common singular
    // quadrature is part of the comparison. Leave the selected product in b.
    void check_wave_field(F* b) {
        std::vector<C> trial(size_t(8)*view.nodes),ref(trial.size());
        const size_t bytes=trial.size()*sizeof(C);
        checked(cudaMemcpy(trial.data(),b,bytes,cudaMemcpyDeviceToHost),"MLFMA audit");
        direct_field(b);
        checked(cudaMemcpy(ref.data(),b,bytes,cudaMemcpyDeviceToHost),"MLFMA reference");
        double err=0.,scale=0.;
        for(size_t j=0;j<trial.size();j++){
            err+=std::norm(Z(trial[j])-Z(ref[j]));
            scale+=std::norm(Z(ref[j]));
        }
        stats.ml_gap=std::sqrt(err/std::max(scale,1.e-300));
        if(!std::isfinite(stats.ml_gap))throw std::runtime_error("nonfinite MLFMA audit");
        stats.ml_rejected=compact && stats.ml_gap>1.e-4;
        if(compact && !stats.ml_rejected) {
            double wave[3],direct[3];
            for(int i=0;i<3;i++) {
                const double t=seconds();
                wave_field(b);
                checked(cudaDeviceSynchronize(),"time wave product");
                const double mid=seconds();
                direct_field(b);
                checked(cudaDeviceSynchronize(),"time direct product");
                wave[i]=mid-t;direct[i]=seconds()-mid;
                stats.probe_pairs=i+1;
                // Avoid spending several expensive direct products in a
                // regime with a decisive win already on the warm measurements.
                if(!i && direct[0]>.05 && wave[0]<.65*direct[0])break;
            }
            std::sort(wave,wave+stats.probe_pairs);
            std::sort(direct,direct+stats.probe_pairs);
            stats.ml_probe=wave[stats.probe_pairs/2];
            stats.direct_probe=direct[stats.probe_pairs/2];
            stats.ml_slower=stats.ml_probe>=.98*stats.direct_probe;
            std::cerr<<"MLFMA probe "<<stats.ml_probe<<" s, direct "<<stats.direct_probe
                     <<" s ("<<stats.probe_pairs<<" warm pairs)\n";
        }
        if(!stats.ml_rejected && !stats.ml_slower)
            checked(cudaMemcpy(b,trial.data(),bytes,cudaMemcpyHostToDevice),"restore MLFMA");
        std::cerr<<"MLFMA first relative difference "<<stats.ml_gap
                 <<(stats.ml_rejected?", accuracy fallback":stats.ml_slower?", time fallback":"")<<"\n";
    }
#endif
    void apply(const float2* x,float2* y,bool exact=false) {
        const double tic=seconds();
        const int n=view.nodes;
        source.reserve(size_t(n)*8);view.source=source.ptr;
        const auto a=reinterpret_cast<const F*>(x);
        auto b=reinterpret_cast<F*>(y);
        expand_currents<<<(n+127)/128,128>>>(view,a);
#ifdef PRISM_MLFMA
        if(!exact && !stats.ml_rejected && !stats.ml_slower) {
            wave_field(b);
            if(!stats.ml_applications && (compact || std::getenv("BEM_MLFMA_AUDIT")))
                check_wave_field(b);
            ++stats.ml_applications;
        } else
#endif
#ifdef PRISM_PFFT
        if(!exact){
            auto fields=static_cast<F*>(fft->device_fields());
            pack_fft<<<(n+127)/128,128>>>(view,fields);
            checked(cudaGetLastError(),"pack pFFT");
            fft->convolve();
            unpack_fft<<<(n+127)/128,128>>>(view,fields,b);
            const dim3 threads(32,4);
            if(target_row.ptr) {
                if(fast)distant_field<true,true,false,NativeGrid::Offset,true><<<(n+3)/4,threads>>>(view,b,0,offsets_fft.ptr,corrections.ptr,source_image.ptr,target_row.ptr);
                else distant_field<false,true,false,NativeGrid::Offset,true><<<(n+3)/4,threads>>>(view,b,0,offsets_fft.ptr,corrections.ptr,source_image.ptr,target_row.ptr);
            } else if(fast)distant_field<true,true><<<(n+3)/4,threads>>>(view,b,0,offsets_fft.ptr,corrections.ptr);
            else distant_field<false,true><<<(n+3)/4,threads>>>(view,b,0,offsets_fft.ptr,corrections.ptr);
            ++stats.fft_applications;
        } else
#endif
        {
            direct_field(b);
        }
        for(const auto& band:bands) {
            Layout local=view;
            if(band.offset>=resident) {
                float2* dst=saved.ptr+4*resident;
                const auto* src=host.get()+4*(band.offset-resident);
                const size_t bytes=band.items*4*sizeof(float2);
                // Copy and kernel use the same default stream. Reuse this
                // staging memory only after its previous targets are done.
                checked(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice),"upload GMRES near band");
                stats.uploaded+=bytes;
                local.saved=reinterpret_cast<F*>(dst);
            }
            const int blocks=(band.end-band.first+3)/4;
            if(rev.ptr)corrected_field<true><<<blocks,dim3(32,4)>>>(local,a,b,band.first,band.end,rev.ptr);
            else corrected_field<false><<<blocks,dim3(32,4)>>>(local,a,b,band.first,band.end);
        }
        checked(cudaGetLastError(),"matrix-free surface operator");
        checked(cudaDeviceSynchronize(),"matrix-free evaluation");
        stats.apply+=seconds()-tic;
        ++stats.applications;
    }
};

// Restarted global GMRES with two-pass classical Gram-Schmidt. The short
// Hessenberg system and complex Givens rotations are kept in FP64 on host.
// Always evaluate the true residual with a fresh application before exit.
struct Rotation {
    double c;
    Z s;
    void apply(Z& u,Z& v)const {
        const Z a=c*u+s*v;
        v=c*v-std::conj(s)*u;u=a;
    }
    static Rotation make(Z a,Z b) {
        const double x=std::abs(a),y=std::abs(b),r=std::hypot(x,y);
        if(!r)return {1.,0.};
        return {x/r,(x?a/x:Z(1.))*std::conj(b)/r};
    }
};
inline void solve(Operator& op,cublasHandle_t handle,C* data,const KrylovOptions& opts) {
    auto& stats=op.stats;
    const int n=8*op.view.nodes,steps=opts.restart;
    DeviceBuffer<float2> rhs,x,basis,coef;
    rhs.put(reinterpret_cast<float2*>(data),n);
    scale_input<<<(n+127)/128,128>>>(n,op.view.mat.scale,reinterpret_cast<F*>(rhs.ptr));
    checked(cudaGetLastError(),"scale incident fields");
    x.reserve(n);
    checked(cudaMemset(x.ptr,0,n*sizeof(float2)),"initial GMRES guess");
    basis.reserve(size_t(n)*(steps+1));coef.reserve(steps);
    const float2 one{1.f,0.f},minus{-1.f,0.f},zero{};
    auto norm=[&](float2* a) {
        float value;
        checked(cublasScnrm2(handle,n,a,1,&value),"GMRES norm");
        if(!std::isfinite(value))throw std::runtime_error("nonfinite GMRES norm");
        return double(value);
    };
    auto scale=[&](float2* a,double v) {
        if(!(v>0.))throw std::runtime_error("GMRES zero vector");
        const float factor=float(1./v);
        checked(cublasCsscal(handle,n,&factor,a,1),"scale GMRES vector");
    };
    const double bnorm=norm(rhs.ptr);
    if(!(bnorm>0.))throw std::runtime_error("GMRES received empty incident field");
    checked(cublasCcopy(handle,n,rhs.ptr,1,basis.ptr,1),"initial residual");
    double rnorm=bnorm;
    bool direct=false;
    std::vector<float2> host(steps);
    std::vector<Rotation> rot(steps);
    Matrix<Z> h(steps+1,steps);
    while(true) {
        ++stats.cycles;
        scale(basis.ptr,rnorm);
        std::vector<Z> b(steps+1);
        b[0]=rnorm;
        int k=0;
        for(int j=0;j<steps && stats.iterations<opts.limit;++j) {
            ++stats.iterations;
            float2* u=basis.ptr+size_t(j)*n;
            float2* w=u+n;
            op.apply(u,w,direct);
            std::fill_n(h.col(j),j+2,Z{});
            for(int rep=0;rep<2;++rep) {
                checked(cublasCgemv(handle,CUBLAS_OP_C,n,j+1,&one,basis.ptr,n,w,1,&zero,coef.ptr,1),
                        "GMRES inner products");
                checked(cublasCgemv(handle,CUBLAS_OP_N,n,j+1,&minus,basis.ptr,n,coef.ptr,1,&one,w,1),
                        "GMRES projection");
                coef.get(host.data(),j+1);
                for(int l=0;l<=j;++l)h(l,j)+=Z(host[l].x,host[l].y);
            }
            const double length=norm(w);
            h(j+1,j)=length;
            for(int l=0;l<j;++l)rot[l].apply(h(l,j),h(l+1,j));
            rot[j]=Rotation::make(h(j,j),h(j+1,j));
            rot[j].apply(h(j,j),h(j+1,j));rot[j].apply(b[j],b[j+1]);
            k=j+1;
            if(length<1.e-12 || std::abs(b[k])<=opts.tolerance*bnorm*.8)break;
            scale(w,length);
        }
        for(int j=k-1;j>=0;--j) {
            Z y=b[j];
            for(int l=j+1;l<k;++l)y-=h(j,l)*b[l];
            if(!(std::abs(h(j,j))>1.e-25))throw std::runtime_error("GMRES breakdown");
            b[j]=y/h(j,j);host[j]={float(b[j].real()),float(b[j].imag())};
        }
        coef.put(host.data(),k);
        checked(cublasCgemv(handle,CUBLAS_OP_N,n,k,&one,basis.ptr,n,coef.ptr,1,&one,x.ptr,1),
                "GMRES solution");
        op.apply(x.ptr,basis.ptr,true);
        checked(cublasCscal(handle,n,&minus,basis.ptr,1),"negative product");
        checked(cublasCaxpy(handle,n,&one,rhs.ptr,1,basis.ptr,1),"GMRES residual");
        const double previous=rnorm;
        rnorm=norm(basis.ptr);
        // Keep the solution but fall back to the exact operator on stagnation.
        if(rnorm>=.8*previous)direct=true;
        stats.residual=rnorm/bnorm;
        std::cerr<<"GMRES "<<stats.iterations<<" relative residual "<<stats.residual
                 <<", operator "<<stats.apply<<" s\n";
        if(stats.residual<=opts.tolerance)break;
        if(stats.iterations>=opts.limit)throw std::runtime_error("GMRES iteration limit reached");
    }
    x.get(reinterpret_cast<float2*>(data),n);
}
} // namespace mfree

KrylovStats krylov_solve(const Products& g,C* field,const KrylovOptions& opts,void* blas,
                         QuadratureStats& info,int rays,const KrylovRay* stream) {
    KrylovStats result;
    mfree::Operator op(g,opts,info,result);
    int total=0;
    double worst=0.;
    for(int i=0;i<rays;++i) {
        result.iterations=0;
        if(stream)stream->incident(i);
        C* data=stream?field:field+8ULL*g.points.size()*i;
        mfree::solve(op,static_cast<cublasHandle_t>(blas),data,opts);
        if(stream) {
            const size_t projection=stream->observe(i);
            result.peak=std::max(result.peak,op.tables+sizeof(float4)*op.source.capacity+projection);
            if(result.peak>opts.budget)throw std::runtime_error("GMRES arrays exceed budget in radiation");
        }
        total+=result.iterations;
        worst=std::max(worst,result.residual);
    }
    result.iterations=total;
    result.residual=worst;
    return result;
}
