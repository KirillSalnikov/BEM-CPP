// Nonuniform 2-D Fourier evaluation of the same plane-wave BEM currents.
// The 24 half faces carry constant tangent frames. No volumetric gridding,
// far-field model, or orientation interpolation is involved.
#include "../facets/directions.hpp"
#include "cuda.hpp"
#include "panel_plan.hpp"
#include <cufft.h>
#include <iostream>

namespace prism::directions {
namespace panel {
// z half-periods use the same local coordinates after reflection.
// FFT planes are indexed by (orbit image, side or cap, tangential component).
// pi*sqrt((.75*support)^2-.8) for the two supported window widths.
template<int support>
constexpr double beta_for=support==8?18.638939747698778:23.39379328027853;
struct Plane {V a,b,origin;};
struct Cell {int id;double weight;};
struct Field {double2 j[4];};
static_assert(sizeof(Field)==sizeof(Jones));
static_assert(sizeof(Cell)==16 && sizeof(Plane)==3*sizeof(V));

void check_fft(cufftResult result) {
    if(result!=CUFFT_SUCCESS) throw std::runtime_error("cuFFT error "+std::to_string(int(result)));
}
struct Plan {
    cufftHandle handle=0;
    Plan(int nx,int ny,cufftType kind) {
        int n[]={ny,nx};
        check_fft(cufftPlanMany(&handle,2,n,nullptr,1,nx*ny,nullptr,1,nx*ny,
                                kind,panels*channels));
    }
    ~Plan() {if(handle) cufftDestroy(handle);}
    Plan(const Plan&)=delete;
};

// Fourier transform of I_0(beta sqrt(1-(2x/J)^2))/I_0(beta) on [-J/2,J/2].
template<int support>
PRISM_HD inline double inverse_window(double omega,double scale) {
    constexpr double beta=beta_for<support>;
    const double t=std::sqrt(beta*beta-sq(.5*support*omega));
    return scale*t/std::sinh(t);
}
PRISM_HD inline int periodic(int j,int n) {return j<0?j+n:j;}
struct Layout {
    int nx,ny,rep;
    double scale;
    const Plane* plane;
    const int* offsets;
    const Cell* entries;
    const double* samples;
    PRISM_HD int area() const {return nx*ny;}
};
template<int support> struct Map {
    DeviceBuffer<double> samples;
    DeviceBuffer<Plane> planes;
    DeviceBuffer<Cell> entries;
    DeviceBuffer<int> offsets;
    Layout map{};
    explicit Map(const std::vector<Position>& pts) {
        constexpr double beta=beta_for<support>;
        const int rep=int(pts.size()/panels);
        if(!rep || pts.size()!=size_t(rep)*panels) throw std::invalid_argument("invalid orbit size");
        int cut=0;
        while(cut<rep && pts[cut].b.z==1.) ++cut;
        if(!cut || cut==rep) throw std::invalid_argument("expected both side and cap");
        int nx=0,ny=0;
        std::vector<Plane> frame(panels);
        for(int f=0;f<panels;++f) {
            const int base=f/2*2*rep;
            auto& w=frame[f];
            const auto& p=pts[base+(f%2?cut:0)];
            w.a=p.a;w.b=p.b;
            double lo=1e30,hi=-1e30,ymin=lo,ymax=hi;
            for(int j=0;j<2*rep;++j) if((j%rep>=cut)==bool(f%2)) {
                const auto& s=pts[base+j];const auto diff=s.r-p.r;
                const double x=diff.dot(w.a),y=diff.dot(w.b);
                if((diff-w.a*x-w.b*y).norm2()>1.e-19 || (s.a-w.a).norm2()+(s.b-w.b).norm2()>1.e-24)
                    throw std::invalid_argument("inconsistent planar frame");
                lo=std::min(lo,x);hi=std::max(hi,x);ymin=std::min(ymin,y);ymax=std::max(ymax,y);
            }
            w.origin=p.r+w.a*(.5*(lo+hi))+w.b*(.5*(ymin+ymax));
            nx=std::max(nx,smooth(hi-lo,support));ny=std::max(ny,smooth(ymax-ymin,support));
        }
        if(size_t(nx)*ny>5000000) throw std::runtime_error("panel grid too large");
        const int area=nx*ny;
        const double norm=std::cyl_bessel_i(0.,beta);
        auto value=[&](double x) {
            const double t=2*x/support;
            return std::abs(t)>1.?0.:std::cyl_bessel_i(0.,beta*std::sqrt(std::max(0.,1.-t*t)))/norm;
        };
        std::vector<double> lookup(lut_width+2);
        for(int i=0;i<=lut_width;++i) lookup[i]=double(value(i*(.5*support/lut_width)));
        const double scale=norm/support;
        std::vector<double> den(2*area);
        for(int j=-ny/2;j<ny/2;++j) for(int i=-nx/2;i<nx/2;++i) {
            const int k=periodic(j,ny)*nx+periodic(i,nx);
            if(std::abs(i)*4>nx || std::abs(j)*4>ny) continue;
            den[k]=den[k+area]=inverse_window<support>(2*pi*i/nx,scale)*inverse_window<support>(2*pi*j/ny,scale);
        }
        // Every rotation and horizontal mirror has the same local coordinates.
        // Store a gather list for just the representative side and cap.
        std::vector<int> ptr(2*area+1);
        std::vector<Cell> list(size_t(2*rep)*support*support);
        for(int pass=0;pass<2;++pass) {
            std::vector<int> next=ptr;
            for(int j=0;j<2*rep;++j) {
                int f=int(j%rep>=cut);
                const auto& p=pts[j];
                V v=p.r-frame[f].origin;
                double x=v.dot(frame[f].a)/h,y=v.dot(frame[f].b)/h;
                int a=int(std::floor(x))+1-support/2,b=int(std::floor(y))+1-support/2;
                double wx[support],wy[support];
                if(pass) for(int k=0;k<support;++k) {
                    wx[k]=value(x-a-k);wy[k]=value(y-b-k);
                }
                for(int l=0;l<support;++l) for(int k=0;k<support;++k) {
                    const int dest=f*area+periodic(b+l,ny)*nx+periodic(a+k,nx);
                    if(!pass) ++ptr[dest+1];
                    else {
                        if(!(den[dest]>0.)) throw std::logic_error("panel window exceeds oversampling band");
                        list[next[dest]++]={j,double(p.area*wx[k]*wy[l]*den[dest])};
                    }
                }
            }
            if(!pass) for(int k=1;k<=2*area;++k) ptr[k]+=ptr[k-1];
        }
        samples.put(lookup.data(),lookup.size());
        planes.put(frame.data(),frame.size());
        offsets.put(ptr.data(),ptr.size());
        entries.put(list.data(),list.size());
        map={nx,ny,rep,scale,planes.ptr,offsets.ptr,entries.ptr,samples.ptr};
    }
};
template<class Pair>
__global__ void spread(Layout w,const float2* currents,Pair* dst) {
    // Neighboring lanes process all eight channels of one cell. Each lane
    // sees the same sequence of weights and accumulates its channel in FP64.
    const int index=threadIdx.x+blockIdx.x*blockDim.x;
    const int j=index/channels,u=index%channels;
    if(j>=w.area())return;
    const int f=blockIdx.y,c=(f%2)*w.area()+j;
    const int start=(f/2)*2*w.rep+u/4*panels*w.rep;
    double2 sum{};
    for(int k=w.offsets[c];k<w.offsets[c+1];++k) {
        const Cell v=w.entries[k];
        const float2 z=currents[4*(start+v.id)+u%4];
        sum.x+=z.x*v.weight;sum.y+=z.y*v.weight;
    }
    auto& p=dst[(f*channels+u)*w.area()+j];
    p.x=sum.x;p.y=sum.y;
}

template<int support>
__device__ inline double lookup(const double* table,double x) {
    double arg=fmin(double(lut_width),fabs(x)*(2.0*lut_width/support));
    int j=int(arg);double a=table[j];
    return a+(arg-j)*(table[j+1]-a);
}
// Only the fast path reduces rolls on device. Its intermediate Jones
// buffers can keep whichever axis is denser contiguous through both kernels.
__device__ inline bool contiguous_rolls(int nt,int ng) {return ng>=2*nt;}
template<int support,class Pair>
__global__ void interpolate(Layout w,const Pair* __restrict__ data,Incidence ray,
                            const double* angles,const double* rolls,int nt,int n,Field* output) {
    const int index=threadIdx.x+blockIdx.x*blockDim.x,f=blockIdx.y;
    if(index>=n) return;
    // On a dense roll rule the closest spectral samples normally have
    // adjacent roll indices. Let a warp share the corresponding FFT cache lines.
    const int ng=n/nt;
    const int ith=contiguous_rolls(nt,ng)?index/ng:index%nt;
    const int kroll=contiguous_rolls(nt,ng)?index%ng:index/nt;
    const auto face=w.plane[f];
    double st,ct,s,c;
    sincos(angles[ith],&st,&ct);sincos(rolls[kroll],&s,&c);
    const V a=ray.a*c+ray.b*s,b=ray.b*c-ray.a*s;
    const V det=ray.d*ct+a*st,polar=a*ct-ray.d*st;
    const double wx=h*det.dot(face.a),wy=h*det.dot(face.b);
    const double x=wx*(w.nx/(2*pi)),y=wy*(w.ny/(2*pi));
    int ix=int(floor(x))+1-support/2,iy=int(floor(y))+1-support/2;
    using Real=decltype(Pair::x);
    Real u[support],v[support];
    #pragma unroll
    for(int i=0;i<support;++i) {
        u[i]=lookup<support>(w.samples,x-ix-i);v[i]=lookup<support>(w.samples,y-iy-i);
    }
    Pair z[channels]={};
    #pragma unroll 1
    for(int i=0;i<support;++i) {
        int row=periodic(iy+i,w.ny)*w.nx;
        #pragma unroll 2
        for(int j=0;j<support;++j) {
            int k=row+periodic(ix+j,w.nx);
            const Real aij=v[i]*u[j];
            #pragma unroll
            for(int r=0;r<channels;++r) {
                auto p=data[(f*channels+r)*w.area()+k];
                z[r].x+=p.x*aij;z[r].y+=p.y*aij;
            }
        }
    }
    sincos(det.dot(face.origin),&s,&c);
    const double weight=inverse_window<support>(wx,w.scale)*inverse_window<support>(wy,w.scale);
    const double sn=s*weight,cs=c*weight;
    const double pa=polar.dot(face.a),pb=polar.dot(face.b);
    const double qa=b.dot(face.a),qb=b.dot(face.b);
    Field out;
    #pragma unroll
    for(int k=0;k<2;++k) {
        const auto* t=z+4*k;
        const double ar=pa*t[0].x+pb*t[1].x+qa*t[2].x+qb*t[3].x;
        const double ai=pa*t[0].y+pb*t[1].y+qa*t[2].y+qb*t[3].y;
        const double br=qa*t[0].x+qb*t[1].x-pa*t[2].x-pb*t[3].x;
        const double bi=qa*t[0].y+qb*t[1].y-pa*t[2].y-pb*t[3].y;
        out.j[k]={sn*ar-cs*ai,cs*ar+sn*ai};
        out.j[k+2]={sn*br-cs*bi,cs*br+sn*bi};
    }
    const int offset=std::is_same_v<Pair,float2> ? index : kroll*nt+ith;
    output[f*n+offset]=out;
}
__global__ void combine(int n,const Field* in,Field* out) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    Field t{};
    for(int f=0;f<panels;++f) {
        const auto v=in[f*n+i];
        #pragma unroll
        for(int j=0;j<4;++j) {t.j[j].x+=v.j[j].x;t.j[j].y+=v.j[j].y;}
    }
    out[i]=t;
}
// One warp owns a polar angle. A lane visits one residue class modulo 32,
// so the reductions at strides 4, 2 and 1 are the quarter, half and full
// roll rules. Keep the Jones rotation and all Stokes products in FP64.
__device__ double2 hermitian(double2 a,double2 b) {
    return {a.x*b.x+a.y*b.y,a.y*b.x-a.x*b.y};
}
__device__ void stokes(double* m,int k,double u,double v,double x,double y) {
    m[k]+=.5*(u+v);m[k+4]+=.5*(u-v);m[k+8]+=x;m[k+12]-=y;
}
__global__ void integrate_rolls(const Field* field,const double* roll,int nt,int ng,
                               double scale,double weight,double* out) {
    const int i=blockIdx.x,lane=threadIdx.x;
    double m[16]={};
    for(int k=lane;k<ng;k+=32) {
        double s,c;
        sincos(roll[k],&s,&c);s*=scale;c*=scale;
        const Field p=field[contiguous_rolls(nt,ng)?i*ng+k:k*nt+i];
        double2 q[4];
        #pragma unroll
        for(int j=0;j<4;j+=2) {
            const auto v=p.j[j],w=p.j[j+1];
            q[j]={c*v.x+s*w.x,c*v.y+s*w.y};
            q[j+1]={c*w.x-s*v.x,c*w.y-s*v.y};
        }
        // Same I,Q,U,V convention as directions::accumulate.
        const auto a=q[0],b=q[1],u=q[2],v=q[3];
        const double aa=hermitian(a,a).x,bb=hermitian(b,b).x;
        const double uu=hermitian(u,u).x,vv=hermitian(v,v).x;
        const auto au=hermitian(a,u),bv=hermitian(b,v),av=hermitian(a,v),bu=hermitian(b,u);
        const auto ab=hermitian(a,b),uv=hermitian(u,v);
        stokes(m,0,aa+bb,uu+vv,au.x+bv.x,au.y+bv.y);
        stokes(m,1,aa-bb,uu-vv,au.x-bv.x,au.y-bv.y);
        stokes(m,2,2*ab.x,2*uv.x,av.x+bu.x,av.y+bu.y);
        stokes(m,3,2*ab.y,2*uv.y,av.y-bu.y,bu.x-av.x);
    }
    #pragma unroll
    for(int stride=16;stride;stride/=2) {
        #pragma unroll
        for(int j=0;j<16;j++) {
            m[j]+=__shfl_down_sync(0xffffffff,m[j],stride);
            if(!lane && stride<=4) {
                const int level=stride==1?0:stride==2?1:2;
                out[(nt*level+i)*16+j]=weight*stride*m[j];
            }
        }
    }
}
template<int support,class Pair>
void evaluate(const Grid& grid,const std::vector<Position>& pts,const void* current,
                     double wave,const std::string& dir,LoadCurrent load) {
    constexpr bool fast=std::is_same_v<Pair,float2>;
    const int nr=int(grid.rays.size()),nt=int(grid.angles.size()),ng=int(grid.rolls.size());
    if(!nr || !nt || !ng || grid.amplitudes() || (size_t(nt)*ng)>1000000)
        throw std::invalid_argument("invalid detector grid for panel transform");
    Map<support> transform(pts);
    const Layout w=transform.map;
    size_t free_bytes,total_bytes;
    checked(cudaMemGetInfo(&free_bytes,&total_bytes),"panel FFT memory");
    const size_t field=size_t(w.area())*panels*channels*sizeof(Pair);
    const size_t scratch=size_t(nt)*ng*(panels+1)*sizeof(Field)+pts.size()*8*sizeof(float2);
    if(free_bytes<2*field+scratch+(256ULL<<20))
        throw std::runtime_error("insufficient free VRAM for panel FFT");
    Plan plan(w.nx,w.ny,fast?CUFFT_C2C:CUFFT_Z2Z);
    std::cout<<"panel FFT "<<w.nx<<"x"<<w.ny<<"  "<<panels<<" panels  "<<nr<<" rays"<<std::endl;
    DeviceBuffer<float2> input;
    DeviceBuffer<Pair> mesh;
    DeviceBuffer<double> theta,roll;
    const int n=nt*ng;
    DeviceBuffer<Field> part;
    DeviceBuffer<Field> summed;
    std::vector<Field> host(fast?0:n);
    DeviceBuffer<double> means;
    std::vector<Mueller> reduced(fast?3*nt:0);
    if(fast) means.reserve(3*nt*16);
    const size_t words=8*pts.size();
    mesh.reserve(size_t(w.area())*panels*channels);
    input.reserve(words);
    part.reserve(size_t(panels)*n);summed.reserve(n);
    theta.put(grid.angles.data(),nt);roll.put(grid.rolls.data(),ng);
    std::vector<Mueller> table(grid.bins());
    std::vector<Mueller> half(grid.nested_rolls?grid.bins():0),quarter(half.size());
    const double scale=wave/(8*pi*pi);
    for(int r=0;r<nr;++r) {
        if(load) load(r,input.ptr);
        else input.put(static_cast<const float2*>(current)+size_t(r)*words,words);
        spread<<<dim3((w.area()*channels+127)/128,panels),128>>>(w,input.ptr,mesh.ptr);
        checked(cudaGetLastError(),"spread currents to face grid");
        if constexpr(fast)
            check_fft(cufftExecC2C(plan.handle,mesh.ptr,mesh.ptr,CUFFT_FORWARD));
        else check_fft(cufftExecZ2Z(plan.handle,mesh.ptr,mesh.ptr,CUFFT_FORWARD));
        interpolate<support><<<dim3((n+127)/128,panels),128>>>(w,mesh.ptr,grid.rays[r],theta.ptr,roll.ptr,nt,n,part.ptr);
        checked(cudaGetLastError(),"interpolate outgoing plane waves");
        combine<<<(n+127)/128,128>>>(n,part.ptr,summed.ptr);
        checked(cudaGetLastError(),"sum outgoing plane waves");
        if constexpr(fast) {
            const double weight=grid.rays[r].weight*grid.replicas/ng;
            integrate_rolls<<<nt,32>>>(summed.ptr,roll.ptr,nt,ng,scale,weight,means.ptr);
            checked(cudaGetLastError(),"integrate detector rolls");
            static_assert(sizeof(Mueller)==16*sizeof(double));
            means.get(reduced.data()->data(),3*nt*16);
            const auto start=grid.bin(r,0);
            if(grid.nested_rolls) {
                std::copy_n(reduced.data(),nt,table.data()+start);
                std::copy_n(reduced.data()+nt,nt,half.data()+start);
                std::copy_n(reduced.data()+2*nt,nt,quarter.data()+start);
            } else {
                for(int i=0;i<nt;i++) for(int j=0;j<16;j++) table[start+i][j]+=reduced[i][j];
                if(r==nr/2) {
                    const double mass=grid.rays[r].weight*grid.replicas;
                    if(!(mass>0.)) throw std::invalid_argument("zero weight for panel check");
                    for(int i=0;i<nt;i++) for(double& v:reduced[i]) v/=mass;
                    dump(dir+"/panel-check.bin",reduced.data(),nt);
                }
            }
        } else {
            summed.get(host.data(),n);
            #pragma omp parallel for schedule(static)
            for(int i=0;i<nt;++i) {
                const auto bin=grid.bin(r,i);
                const double weight=grid.rays[r].weight*grid.replicas/ng;
                for(int k=0;k<ng;++k) {
                    const auto& p=host[k*nt+i];
                    Jones q;
                    const double c=std::cos(grid.rolls[k])*scale,s=std::sin(grid.rolls[k])*scale;
                    for(int j=0;j<4;j+=2) {
                        const Z a(p.j[j].x,p.j[j].y),b(p.j[j+1].x,p.j[j+1].y);
                        q[j]=c*a+s*b;q[j+1]=c*b-s*a;
                    }
                    accumulate(table[bin],q,weight);
                    if(grid.nested_rolls) {
                        if(k%2==0)accumulate(half[bin],q,2*weight);
                        if(k%4==0)accumulate(quarter[bin],q,4*weight);
                    }
                }
            }
        }
        if((r+1)%64==0 || r==nr-1)std::cout<<"panel radiation "<<r+1<<"/"<<nr<<std::endl;
    }
    if(grid.nested_rolls) {
        dump(dir+"/half.bin",half.data(),half.size());dump(dir+"/quarter.bin",quarter.data(),quarter.size());
    }
    dump(dir+"/mean.bin",table.data(),table.size());
}
} // namespace panel
void panel_radiation(const Grid& grid,const std::vector<Position>& pts,const void* current,
                     double wave,const std::string& dir,LoadCurrent load,bool fast) {
    if(fast) {
        if(grid.nested_rolls && grid.replicas!=int(grid.rays.size()))
            throw std::invalid_argument("fast panel FFT requires one nested mean per incident direction");
        panel::evaluate<8,float2>(grid,pts,current,wave,dir,load);
    } else panel::evaluate<10,double2>(grid,pts,current,wave,dir,load);
}
} // namespace prism::directions
