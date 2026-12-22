// Matrix-free application of the same four-current Müller discretization.
// This file is included inside prism::facets, after the mapped quadrature.
// A single residual polynomial acts on both polarizations. Their common
// geometry and Green functions are evaluated once per source/target pair.
#pragma once
namespace mfree {

struct F {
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
struct Range {int begin,end,slot;}; // negative slot for self (-slot-1)
struct Currents {F j[2][3],k[2][3];};
struct Medium {F m,eps,jump,scale;double real;};
struct Layout {
    int nodes;
    const PointData* sites;
    const Plane* plane;
    const Range* intervals;
    const F* saved;
    Currents* source;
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
    g.source[i]=z;
}

// One warp per target. Each thread carries its own position in the short
// sorted list of corrected source intervals. There is no dense mask.
__global__ void distant_field(Layout g,F* result) {
    const int i=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    if(i>=g.nodes)return;
    const auto t=g.sites[i];
    const auto mat=g.mat;
    int pos=t.start;
    Range next=g.intervals[pos];
    Currents sum_field{};
    for(int j=lane;j<g.nodes;j+=32) {
        while(j>=next.end) {
            if(++pos<t.end)next=g.intervals[pos];
            else next={g.nodes,g.nodes,0};
        }
        if(j>=next.begin)continue;
        const auto src=g.sites[j];
        const double x=t.x-src.x,y=t.y-src.y,z=t.z-src.z;
        const double r2=x*x+y*y+z*z;
        // One Newton step gives about 14 significant digits at FP32 rsqrt cost.
        const float ri=rsqrtf(float(r2));
        const double r=r2*ri*(1.5-.5*r2*double(ri)*ri);
        const float d[]={float(x),float(y),float(z)};
        const float w=src.area*ri*ri*ri;
        F u=phase(r),v=phase(r*mat.real);
        if(mat.m.y!=0.f)v=v*__expf(-float(r)*mat.m.y);
        const auto c0=F{-1.f,float(r)}*u,cm=F{-1.f-float(r)*mat.m.y,float(r)*mat.m.x}*v;
        const F c=(c0-cm)*w,cc=(c0-mat.eps*cm)*w;
        const F a=(u-mat.eps*v)*(float(r2)*w)+c;
        const F b=(a+c*2.f)*(-ri*ri);
        const auto cur=g.source[j];
        #pragma unroll
        for(int h=0;h<2;++h) {
            const F* J=cur.j[h];const F* K=cur.k[h];
            const F bj=b*(J[0]*d[0]+J[1]*d[1]+J[2]*d[2]);
            const F bk=b*(K[0]*d[0]+K[1]*d[1]+K[2]*d[2]);
            #pragma unroll
            for(int p=0;p<3;++p) {
                const int l=(p+1)%3,k=(p+2)%3;
                const F curl_j=J[k]*d[l]-J[l]*d[k],curl_k=K[k]*d[l]-K[l]*d[k];
                sum_field.j[h][p]=sum_field.j[h][p]-c*curl_j-(K[p]*a+bk*d[p]).times_i();
                sum_field.k[h][p]=sum_field.k[h][p]-cc*curl_k+(J[p]*a+bj*d[p]).times_i();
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
            if(!lane){out[u]=sj;out[u+2]=sk;}
        }
    }
}

__global__ void corrected_field(Layout g,const F* in,F* out) {
    const int i=blockDim.y*blockIdx.x+threadIdx.y,lane=threadIdx.x;
    if(i>=g.nodes)return;
    const auto t=g.sites[i];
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
                        const F* input=in+4*(j+h*g.nodes);
                        val[h][u]=val[h][u]-c*input[v]-a*input[v+2];
                        val[h][u+2]=val[h][u+2]-cc*input[v+2]+a*input[v];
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
                const auto f=out[addr+u]+total;
                out[addr+u]=in[addr+u]+(u>=2?g.mat.scale*f:f);
            }
        }
    }
}
__global__ void scale_input(int n,F factor,F* b) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n && (i&2))b[i]=b[i]*factor;
}

struct Operator {
    Layout view{};
    DeviceBuffer<PointData> sites;
    DeviceBuffer<Plane> planes;
    DeviceBuffer<Range> intervals;
    DeviceBuffer<Currents> source;
    DeviceBuffer<float2> saved;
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
        std::vector<Range> offsets;
        std::vector<PointData> coordinates;
        std::vector<Plane> frames;
        size_t used=0;
        for(int i=0;i<np;++i) {
            const auto& p=g.points[i];
            const int start=int(offsets.size());
            bool diagonal=false;
            for(auto& k:near[i]) {
                const auto& s=g.triangles[k.patch];
                if(used+3ULL*s.count>2147483647ULL)
                    throw std::runtime_error("near field exceeds packed indexing limit");
                k.slot=int(used);
                diagonal|=k.self;
                offsets.push_back({s.first,s.first+s.count,k.self?-1-k.slot:k.slot});
                used+=(k.self?1:3)*s.count;
                stats.near+=s.count;
            }
            if(!diagonal)throw std::runtime_error("missing self interaction");
            coordinates.push_back({p.r.x,p.r.y,p.r.z,float(p.area/(4*pi)),start,int(offsets.size())});
            const auto a=p.f.a,b=p.f.b;
            frames.push_back({{float(a.x),float(a.y),float(a.z)},{float(b.x),float(b.y),float(b.z)}});
        }
        stats.storage=used*4*sizeof(float2);
        const size_t tables=stats.storage+coordinates.size()*sizeof(PointData)+frames.size()*sizeof(Plane)
                           +offsets.size()*sizeof(Range);
        const size_t arnoldi=(size_t(opts.restart+3)*8*np+opts.restart)*sizeof(float2)+np*sizeof(Currents);
        size_t available,total;
        checked(cudaMemGetInfo(&available,&total),"query GMRES memory");
        const size_t need=tables+std::max(arnoldi,size_t(256)<<20);
        std::cerr<<"packed "<<stats.near<<" corrected pairs, "<<stats.storage<<" bytes, "
                 <<need<<" total required\n";
        if(need>opts.budget || need+(128ULL<<20)>available)
            throw std::runtime_error("insufficient GPU memory for near interactions and GMRES basis");
        mapped::upload(sites,coordinates);mapped::upload(planes,frames);mapped::upload(intervals,offsets);
        saved.reserve(used*4);
        mapped::Engine engine;
        engine.setup(g);
        std::vector<mapped::JobPair> jobs;
        auto flush=[&]() {
            engine.near<float>(g,nullptr,mat,jobs,info,0,np,saved.ptr);
            jobs.clear();
        };
        for(auto& list:near) {
            for(const auto& job:list) {
                jobs.push_back(job);
                if(jobs.size()>=2048)flush();
            }
            std::vector<mapped::JobPair>().swap(list);
        }
        if(!jobs.empty())flush();
        stats.peak=tables+std::max(info.temporary_bytes,arnoldi);
        if(stats.peak>opts.budget)throw std::runtime_error("GMRES arrays exceed budget");
        stats.assembly=seconds()-tic;
        info.prepare=stats.assembly-info.integrate;
        view={np,sites.ptr,planes.ptr,intervals.ptr,reinterpret_cast<F*>(saved.ptr),nullptr,
              {pair(m.m),pair(m.eps),pair(jump),pair(scale),m.m.real()}};
    }
    void apply(const float2* x,float2* y) {
        const double tic=seconds();
        const int n=view.nodes;
        source.reserve(n);view.source=source.ptr;
        const auto a=reinterpret_cast<const F*>(x);
        auto b=reinterpret_cast<F*>(y);
        expand_currents<<<(n+127)/128,128>>>(view,a);
        distant_field<<<(n+3)/4,dim3(32,4)>>>(view,b);
        corrected_field<<<(n+3)/4,dim3(32,4)>>>(view,a,b);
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
            op.apply(u,w);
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
        op.apply(x.ptr,basis.ptr);
        checked(cublasCscal(handle,n,&minus,basis.ptr,1),"negative product");
        checked(cublasCaxpy(handle,n,&one,rhs.ptr,1,basis.ptr,1),"GMRES residual");
        rnorm=norm(basis.ptr);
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
                         QuadratureStats& info) {
    KrylovStats result;
    mfree::Operator op(g,opts,info,result);
    mfree::solve(op,static_cast<cublasHandle_t>(blas),field,opts);
    return result;
}
