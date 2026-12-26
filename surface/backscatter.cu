// Independent check at theta=pi. Excite actual plane waves on a polar
// and azimuthal quadrature, solve for surface currents, and evaluate
// radiation at -d. No spherical waves, T blocks, or Wigner matrices.
#include "solver.hpp"
#include "flat.hpp"
#include <iostream>
#ifdef PRISM_CUDA
#include "direct_weights.hpp"
#endif

namespace prism::back {
using F=ComplexPair<float>;
static_assert(sizeof(F)==sizeof(C));
using Pair=ComplexPair<double>;
struct Direction {V d,e,f; double weight;};
struct Jones {Pair a[4];};
struct Geometry {
    const DeviceSite* point;
    int n;
    const Direction* dir;
    V cap_tangent;
};

// A backscattered amplitude contains two incident-direction exponentials
// and two polarization factors. In an intensity the transverse phase
// radius is at most 4 R sin(beta), with azimuthal shifts of at most 4.
// The first alias of the reflected D6 quadrature is harmonic 12*n.
// Bound each Jacobi-Anger coefficient by shifting its integration contour.
int azimuth_count(double r,double tol) {
    if(!r) return 1;
    for(int n=1;n<=1024;++n) {
        const double k=12.*n-4;
        if(k<=r) continue;
        const double a=std::acosh(k/r);
        // The contour giving the first bound also bounds later aliases
        // in a geometric progression. Include both signs of the harmonic.
        const double log_bound=std::sqrt(k*k-r*r)-k*a+std::log(2.)-std::log(-std::expm1(-12*a));
        if(log_bound<=std::log(tol)) return n;
    }
    throw std::invalid_argument("excessive azimuthal grid");
}

std::vector<Direction> directions(int nz,int na,double radius,double tail,int& min_na,int& max_na) {
    // The azimuth and the sign of z are reduced by D6h. The uniform
    // axial roll of the polarization basis is integrated algebraically.
    const auto& g=gauss(2*nz);
    std::vector<Direction> out;
    for(int j=nz;j<2*nz;++j) {
        const double z=g.x[j],t=std::sqrt(1-z*z);
        const int count=tail>0?azimuth_count(4*radius*t,tail):na;
        min_na=std::min(min_na,count);max_na=std::max(max_na,count);
        for(int i=0;i<count;++i) {
            double phi=(i+.5)*pi/(6*count),c=std::cos(phi),s=std::sin(phi);
            out.push_back({{t*c,t*s,z},{z*c,z*s,-t},{-s,c,0},g.w[j]/count});
        }
    }
    return out;
}

PRISM_HD inline Pair cx(double a) {return {std::cos(a),std::sin(a)};}
PRISM_HD inline Pair times(Pair a,Pair b) {
    return {a.r*b.r-a.i*b.i,a.r*b.i+a.i*b.r};
}
PRISM_HD inline void add(Pair& a,Pair b,double s) {
    a.r+=s*b.r; a.i+=s*b.i;
}

// Fourier coefficients in the rotation and horizontal-reflection group.
// b=(-h_b, h_a, E_b, -E_a), for E=e,f and h=f,-e respectively.
// For s=1,2 we also excite the opposite sector, reflected into the same LU.
PRISM_HD inline void excite(Geometry v,int s,int h,int mirror,int index,int i,F* rhs) {
    const auto ray=v.dir[index];
    const auto p=v.point[i];
    const int n=v.n,ld=(mirror?4:8)*n;
    const int eta=h?1:-1;
    const Pair z=cx(ray.d.z*p.r.z);
    const Pair plus={(1+eta)*z.r,(1-eta)*z.i},minus={(1-eta)*z.r,(1+eta)*z.i};
    Pair folded[8]={};
    for(int flip=0;flip<2;++flip) {
        const double x=flip?-p.r.x:p.r.x;
        Pair a[2][8]={};
        for(int g=0;g<6;++g) {
            const double c=g==0?1.:g==3?-1.:(g==1||g==5?.5:-.5);
            const double b=g==0||g==3?0.:(g<=2?.5*sqrt3:-.5*sqrt3);
            const double cos_t=v.cap_tangent.y;
            const V ea={c,b,0},eb=p.cap?V{-b*cos_t,c*cos_t,0}:V{0,0,1};
            const double phase=ray.d.x*(c*x-b*p.r.y)+ray.d.y*(b*x+c*p.r.y);
            const Pair q=cx(phase);
            const int j=(g*s)%6;
            const double re=j==0?1.:j==3?-1.:(j==1||j==5?.5:-.5);
            const double im=j==0||j==3?0.:(j<=2?.5*sqrt3:-.5*sqrt3);
            const double coeff[8]={-ray.f.dot(eb),ray.f.dot(ea),ray.e.dot(eb),-ray.e.dot(ea),
                                   ray.e.dot(eb),-ray.e.dot(ea),ray.f.dot(eb),-ray.f.dot(ea)};
            for(int side=0;side<(mirror?1:2);++side) {
                const auto t=times(q,{re,side?im:-im});
                const auto up=times(t,plus),down=times(t,minus);
                for(int k=0;k<8;++k) {
                    const int u=k%4;
                    const bool even=u==3||u==(p.cap?2:0);
                    add(a[side][k],even?up:down,coeff[k]);
                }
                // Reflection reverses only the vertical part of this tangent.
                // Its excitation thus belongs to the opposite z-parity.
                if(p.cap && v.cap_tangent.z!=0.) {
                    const double dz=v.cap_tangent.z;
                    add(a[side][0],up,  -dz*ray.f.z);
                    add(a[side][2],down, dz*ray.e.z);
                    add(a[side][4],up,   dz*ray.e.z);
                    add(a[side][6],down, dz*ray.f.z);
                }
            }
        }
        for(int k=0;k<8;++k) {
            const int u=k%4,pol=k/4;
            if(mirror) {
                add(folded[k],a[0][k],(flip?mirror*mirror_factor(u):1)/24.);
            } else {
                for(int side=0;side<2;++side) {
                    const int site=i+(side!=flip?n:0);
                    const int col=4*index+side*2+pol;
                    const double f=(side?mirror_factor(u):1)/12.;
                    rhs[size_t(col)*ld+4*site+u]={float(f*a[side][k].r),float(f*a[side][k].i)};
                }
            }
        }
    }
    if(mirror) for(int k=0;k<8;++k) {
        rhs[size_t(2*index+k/4)*ld+4*i+k%4]={float(folded[k].r),float(folded[k].i)};
    }
}

// At observation -d the radiation test vector is (-b3,b2,-b1,b0).
// The bilinear pairing has no complex conjugate. Its Fourier index is
// the opposite of that of the current. For a split sector the two indices
// coincide. A common factor i/(4 pi k0) is applied when forming powers.
PRISM_HD inline Jones observe(Geometry v,int mirror,int index,int start,int stride,
                             const F* incident,const F* currents) {
    const int n=v.n,ld=(mirror?4:8)*n;
    Jones total{};
    for(int i=start;i<ld/4;i+=stride) {
        const int flipped=mirror?i:(i<n?i+n:i-n);
        const double weight=(mirror?24.:12.)*v.point[i%n].area;
        for(int side=0;side<(mirror?1:2);++side) {
            const int first=(mirror?2:4)*index;
            const int c=first+2*side,r=first+(mirror?0:2*(1-side));
            for(int k=0;k<4;++k) {
                const double factor=weight*((k&1)?1.:-1.)*(mirror?1:mirror_factor(k));
                for(int out=0;out<2;++out) {
                    const auto a=incident[size_t(r+out)*ld+4*flipped+3-k];
                    for(int in=0;in<2;++in) {
                        const auto b=currents[size_t(c+in)*ld+4*i+k];
                        add(total.a[2*out+in],times({a.r,a.i},{b.r,b.i}),factor);
                    }
                }
            }
        }
    }
    return total;
}

#ifdef PRISM_CUDA
__global__ void right_sides(Geometry v,int s,int h,int mirror,F* rhs) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<v.n) excite(v,s,h,mirror,blockIdx.y,i,rhs);
}
constexpr int width=128;
__global__ void back_field(Geometry v,int mirror,const F* rhs,const F* solution,Jones* response) {
    const int k=threadIdx.x,j=blockIdx.x;
    const auto value=observe(v,mirror,j,k,width,rhs,solution);
    __shared__ double sums[8][width];
    for(int i=0;i<4;++i) {
        sums[2*i][k]=value.a[i].r;
        sums[2*i+1][k]=value.a[i].i;
    }
    for(int step=width/2;step;step/=2) {
        __syncthreads();
        if(k<step) for(int p=0;p<8;++p) sums[p][k]+=sums[p][k+step];
    }
    if(k==0) for(int i=0;i<4;++i)
        add(response[j].a[i],{sums[2*i][0],sums[2*i+1][0]},1.);
}
#endif

struct Result {double m11,m22,m44,ldr,reciprocity;};
Result average(const std::vector<Direction>& rays,const std::vector<Jones>& values,double wave) {
    double m11=0,m22=0,m44=0,gap=0;
    for(size_t j=0;j<rays.size();++j) {
        const double w=rays[j].weight;
        const auto *v=values[j].a;
        const Z a(v[0].r,v[0].i),b(v[1].r,v[1].i),c(v[2].r,v[2].i),d(v[3].r,v[3].i);
        m11+=w*.5*(std::norm(a)+std::norm(b)+std::norm(c)+std::norm(d));
        m22+=w*.25*(std::norm(a+d)-std::norm(b-c));
        m44-=w*std::real(a*std::conj(d)-b*std::conj(c));
        gap+=w*std::norm(b-c);
    }
    const double scale=sq(wave/(8*pi*pi));
    if(!(m11>0.) || !std::isfinite(m11)) throw std::runtime_error("invalid backscatter integral");
    return {scale*m11,scale*m22,scale*m44,(m11-m22)/(m11+m22),std::sqrt(gap/m11)};
}

void run(int argc,char** argv) {
    if(argc!=14 && argc!=16 && argc!=17) throw std::invalid_argument(
        "usage: backscatter ka index aspect wave step edge near margin nz na batch threads output.json [tail flags [cavity-mu]]");
    const double ka=std::stod(argv[1]),m=std::stod(argv[2]),aspect=std::stod(argv[3]),
                 wave=std::stod(argv[4]),step=std::stod(argv[5]),edge=std::stod(argv[6]),
                 near=std::stod(argv[7]);
    const int margin=std::stoi(argv[8]),nz=std::stoi(argv[9]),na=std::stoi(argv[10]),
              batch=std::stoi(argv[11]),threads=std::stoi(argv[12]);
    const double cavity_mu=argc==17 ? std::stod(argv[16]) : 0.;
    const double tail=argc>=16?std::stod(argv[14]):0.;
    const bool plan=std::string(argv[13])=="--plan-json";
    const int flags=argc>=16 ? std::stoi(argv[15]) : 0;
    const bool paired=flags&1, gpu_weights=flags&2;
#ifndef PRISM_CUDA
    if((paired || gpu_weights) && !(plan && (flags&4))) throw std::invalid_argument("GPU assembly requires CUDA");
#endif
    if(!(tail>=0. && tail<1. && ka>0. && ka<500 && m>0 && m!=1 && aspect>0 && wave>0 && step>0 && edge>0 && near>=0 &&
         margin>=2 && margin<=300 && nz>=1 && nz<=1024 && na>=1 && na<=1024 &&
         batch>=1 && batch<=2048 && threads>=1 && threads<=1024))
        throw std::invalid_argument("invalid backscatter parameters");
    omp_set_num_threads(threads);
    const double start=seconds();
    Mesh mesh(ka,aspect,step,edge,6,1.,cavity_mu);
    const V tangent=mesh.patches[1].source_frame().b;
    int min_na=1024,max_na=0;
    auto rays=directions(nz,na,mesh.width/sqrt3,tail,min_na,max_na);
    const int count=rays.size();
#ifdef PRISM_CUDA
    constexpr bool host=false;
#else
    const bool host=!(plan && (flags&4));
#endif
    Near tables(mesh,m);
    // At most one parity, two RHS panels and one LU factor are live.
    const size_t n=size_t(8)*mesh.n;
    const size_t lu=sizeof(C)*n*n, rhs=sizeof(C)*n*8*std::min(count,batch);
    const size_t weights=tables.estimate(near)/(paired?2:1);
    const size_t data=size_t(count)*(sizeof(Direction)+sizeof(Jones));
    const size_t cpu=data+mesh.points.size()*sizeof(DeviceSite)
        +(host?weights+lu+rhs:2*weights+(gpu_weights?256ULL<<20:0));
    const size_t gpu=host?0:weights+std::max<size_t>(lu+rhs+data,gpu_weights?448ULL<<20:0);
    if(plan) {
        std::cout<<"{\"points\":"<<mesh.n*24<<",\"unknowns\":"<<mesh.n*96
                 <<",\"largest_block\":"<<n<<",\"rays\":"<<count
                 <<",\"near_bytes\":"<<weights<<",\"array_bytes\":"<<cpu
                 <<",\"rhs_bytes\":"<<rhs<<",\"gpu_solver_bytes_min\":"<<gpu<<"}\n";
        return;
    }
    std::vector<Jones> response(count,Jones{});
#ifdef PRISM_CUDA
    CudaSolver<C> device;
    device.paired=device.split_pairs=paired;
    if(gpu+(128ULL<<20)>device.available_bytes())
        throw std::runtime_error("insufficient free GPU memory for backscatter, reduce --batch");
#endif
#ifdef PRISM_CUDA
    direct_weights(device,tables,near,margin,paired,gpu_weights);
    DeviceBuffer<Direction> directions;
    DeviceBuffer<Jones> results;
    directions.put(rays.data(),rays.size());
    results.put(response.data(),response.size());
#else
    tables.prepare(near,margin,paired);
    std::vector<DeviceSite> points;
    for(const auto& site:mesh.points)
        points.push_back({site.r,site.weight,{0,0,0,0},int(site.cap)});
#endif
    const double init=seconds()-start;
    double factors=0.,assembly=0.;
    for(int s=0;s<4;++s) for(int h=0;h<2;++h) {
        double before=seconds();
        auto systems=assemble<C>(tables,s,h,h,host);
        assembly+=seconds()-before;
        for(auto& sys:systems) {
            const int mirror=sys.mirror;
            int n=mesh.n*(mirror?4:8);
            before=seconds();
#ifdef PRISM_CUDA
            device.assemble(s,h,mirror,sys.a,paired);
            assembly+=seconds()-before;
            before=seconds();
            device.decompose(n);
#else
            int info=0;
            std::vector<int> pivots(n);
            cgetrf_(&n,&n,sys.a.raw(),&n,pivots.data(),&info);
            if(info) throw std::runtime_error("getrf backscatter failed");
#endif
            factors+=seconds()-before;
            for(int offset=0;offset<count;offset+=batch) {
                const int size=std::min(batch,count-offset);
                int cols=(mirror?2:4)*size;
                const size_t words=size_t(cols)*n;
#ifdef PRISM_CUDA
                Geometry v{device.points.ptr,mesh.n,directions.ptr+offset,tangent};
                device.b.reserve(words); device.obs.reserve(words);
                auto* inc=reinterpret_cast<F*>(device.obs.ptr);
                auto* cur=reinterpret_cast<F*>(device.b.ptr);
                right_sides<<<dim3((mesh.n+127)/128,size),128>>>(v,s,h,mirror,inc);
                checked(cudaGetLastError(),"plane wave batch");
                checked(cudaMemcpy(cur,inc,words*sizeof(F),cudaMemcpyDeviceToDevice),"copy boundary traces");
                device.substitute(n,cols);
                back_field<<<size,width>>>(v,mirror,inc,cur,results.ptr+offset);
                checked(cudaGetLastError(),"backscattering amplitudes");
#else
                Geometry v{points.data(),mesh.n,rays.data()+offset,tangent};
                std::vector<F> inc(words);
                #pragma omp parallel for schedule(static)
                for(int j=0;j<size;++j)
                    for(int i=0;i<mesh.n;++i) excite(v,s,h,mirror,j,i,inc.data());
                std::vector<F> cur(inc);
                cgetrs_("N",&n,&cols,sys.a.raw(),&n,pivots.data(),cur.data(),&n,&info,1);
                if(info) throw std::runtime_error("getrs backscatter failed");
                #pragma omp parallel for schedule(static)
                for(int j=0;j<size;++j) {
                    const auto value=observe(v,mirror,j,0,1,inc.data(),cur.data());
                    for(int k=0;k<4;++k) add(response[j+offset].a[k],value.a[k],1.);
                }
#endif
            }
        }
        std::cout<<"plane waves s"<<s<<"p"<<h<<" t="<<seconds()-start<<" s"<<std::endl;
    }
#ifdef PRISM_CUDA
    results.get(response.data(),response.size());
#endif
    auto ans=average(rays,response,wave);
    std::ofstream out(argv[13]);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(16)<<"{\n";
    auto field=[&](const char* key,auto value) {out<<"  \""<<key<<"\": "<<value<<",\n";};
    field("ka",ka);field("index",m);field("aspect",aspect);field("wavelength",wave);
    field("cavity_mu",cavity_mu);
    field("step",step);field("edge",edge);field("near",near);field("margin",margin);
    field("points",mesh.n*24);field("polar",nz);field("azimuth",tail?0:na);
    field("azimuth_min",min_na);field("azimuth_max",max_na);field("azimuth_tail",tail);
    field("paired_assembly",int(paired));field("assembly_s",assembly);field("factor_s",factors);
    field("directions",count);field("batch",batch);field("threads",threads);field("cuda",!host);
    field("gpu_weights",gpu_weights);
    field("M11",ans.m11);field("M22",ans.m22);field("M44",ans.m44);
    field("ldr_180",ans.ldr);field("reciprocity",ans.reciprocity);field("initial_s",init);
    out<<"  \"elapsed_s\": "<<seconds()-start<<"\n}\n";
    std::cout<<std::setprecision(13)<<"direct M11 "<<ans.m11<<" M22 "<<ans.m22
             <<" M44 "<<ans.m44<<" LDR "<<ans.ldr<<std::endl;
}
} // namespace prism::back

int main(int argc,char** argv) {
    try {prism::back::run(argc,argv);}
    catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
