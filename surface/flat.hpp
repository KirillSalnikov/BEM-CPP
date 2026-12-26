#pragma once
#include "weights.hpp"
#include <type_traits>

// The same tile evaluator runs on CUDA and in the host regression test.
// Each thread writes four contiguous entries on each of four columns.
// No global array of unfolded dyadics or host matrix is constructed.
namespace prism {
struct DeviceSite {
    V r;
    double area;
    int id[4],cap;
    double v=0.; // local ordinate on the sloping triangle
};
struct DeviceImage {
    V pos;
    Orientation axes;
    size_t off;
    int stride;
};
struct PackedGeometry {
    std::vector<DeviceSite> points;
    std::vector<DeviceImage> images;
    std::vector<double> weights;
    std::vector<float> reduced;
    size_t entries=0;
    explicit PackedGeometry(const Near& tables,int first=0,int last=-1,bool metadata=false) {
        const auto& mesh=tables.mesh;
        if(last<0) last=mesh.n;
        if(first<0 || first>=last || last>mesh.n)
            throw std::invalid_argument("invalid target band");
        points.reserve(mesh.n);
        images.reserve(size_t(last-first)*18);
        size_t count=0;
        for(int i=first;i<last;++i)
            for(const auto& item:tables.rows[i]) count+=item.weights.values.size()+item.weights.reduced.size();
        if(tables.reduced) reduced.reserve(count);
        else weights.reserve(count);
        for(int i=0;i<mesh.n;++i) {
            const auto& p=mesh.points[i];
            points.push_back({p.r,p.weight,
                {mesh.source_id(i,1,1),mesh.source_id(i,1,-1),
                 mesh.source_id(i,-1,1),mesh.source_id(i,-1,-1)},int(p.cap),p.v});
            if(i<first || i>=last) continue;
            for(const auto& image:tables.rows[i]) {
                images.push_back({image.pos,image.axes,entries,image.weights.stride});
                entries+=size_t(image.weights.stride)*mesh.patches[image.kind].full;
                if(metadata) continue;
                if(tables.reduced) {
                    const auto& v=image.weights.reduced;
                    reduced.insert(reduced.end(),v.begin(),v.end());
                } else {
                    const auto& v=image.weights.values;
                    weights.insert(weights.end(),v.begin(),v.end());
                }
            }
        }
        if(!metadata && entries!=weights.size()+reduced.size())
            throw std::invalid_argument("missing host quadrature data");
    }
};

struct FlatView {
    const DeviceSite* points;
    const DeviceImage* images;
    const double* weights;
    int n;
    double index;
    int first=0,rows=0;
    const float* reduced=nullptr;
    int extra_images=0;
};
// A contiguous group of representative points on one side of the
// vertical mirror. Entries keep the original global orbit numbering.
struct Slab {
    int first=0,count=0,side=0;
    PRISM_HD int offset(int n) const {return first+side*n;}
    PRISM_HD int rows() const {return 4*count;}
};

inline std::vector<Slab> slabs(int n,int mirror,int divisions=2) {
    if(n<1 || divisions<1) throw std::invalid_argument("invalid surface partition");
    const int pieces=std::min(n,divisions);
    std::vector<Slab> list;
    for(int s=0;s<(mirror?1:2);++s) {
        // The global numbering and reflection never change. The larger
        // pieces come first so the first slab bounds every allocation.
        int first=0;
        for(int p=0;p<pieces;++p) {
            const int count=n/pieces+int(p<n%pieces);
            list.push_back({first,count,s});
            first+=count;
        }
    }
    return list;
}
static_assert(std::is_trivially_copyable_v<DeviceImage>);
static_assert(std::is_trivially_copyable_v<DeviceSite>);

template<class T> struct ComplexPair {T r,i;};

PRISM_HD inline void pair_sample(const DeviceImage& image, const double* weights,
        int id,V d,double area,double m,double* re,double* im,const float* =nullptr) {
    if(image.stride==0) kernel<false>(re,m,image.axes,d,area);
    else {
        const double* v=weights+image.off+size_t(id)*image.stride;
        if(image.stride==12) {
            for(int j=0;j<12;++j) re[j]=v[j];
        } else {
            for(int j=0;j<8;++j) re[j]=0.;
            for(int j=0;j<2;++j) {
                re[8+2*j]=image.axes.a[j]*v[0]+image.axes.b[j]*v[1];
                re[9+2*j]=image.axes.a[j]*v[1]+image.axes.b[j]*v[2];
            }
        }
    }
    kernel<true>(im,m,image.axes,d,area);
}

// Mixed-precision kernel for nonabsorbing moderate contrast. Keep distances
// and quadrant reduction in double so the phase error stays small even when
// the source and observer are separated by hundreds of wavelengths.
PRISM_HD inline void phase_pair(double x,float& c,float& s) {
    const double k=std::nearbyint(x*(2/pi));
    const float a=float(x-k*(pi*.5));
    float v,u;
#ifdef __CUDA_ARCH__
    __sincosf(a,&u,&v);
#else
    u=std::sin(a); v=std::cos(a);
#endif
    const int j=int(k)&3;
    c=(j==0||j==3?1.f:-1.f)*(j&1?u:v);
    s=(j<2?1.f:-1.f)*(j&1?v:u);
}

PRISM_HD inline void pair_sample(const DeviceImage& image, const double* weights,
        int id,V d,double area,double m,float* re,float* im,const float* reduced=nullptr) {
    const double r=std::sqrt(d.norm2());
    const float e=float(m*m);
    const float u=float(1./(r<1.e-13?1.:r)),v=u*u;
    const float scale=float(area/(4*pi))*u;
    float c1,c2,a,b,ic1,ic2,ia,ib;
    if(r*(m>1.?m:1.)<.3) {
        // Series remove all subtractions of O(1) terms near the origin.
        const float q=float(r*r),t=q*e,em=float(m*m*m);
        const auto ar=[](float x){return .5f+x*(-.375f+x*(25.f/720-49.f*x/40320));};
        const auto br=[](float x){return .5f+x*(.125f+x*(-15.f/720+35.f*x/40320));};
        const auto cr=[](float x){return -.5f+x*(.125f+x*(-5.f/720+7.f*x/40320));};
        const auto ai=[](float x){return 2.f/3+x*(-2.f/15+x*(1.f/140-x/5670));};
        const auto bi=[](float x){return x*(1.f/15+x*(-1.f/210+x/7560));};
        const auto ci=[](float x){return -1.f/3+x*(1.f/30+x*(-1.f/840+x/45360));};
        const float w=float(area/(4*pi));
        c1=scale*(cr(q)-e*cr(t));
        c2=c1+scale*(e-1)*v*(1-t*cr(t));
        a=scale*(ar(q)-e*ar(t));
        b=scale*(br(q)-e*br(t))*v;
        ic1=w*(ci(q)-em*ci(t));
        ic2=w*(ci(q)-em*e*ci(t));
        ia=w*(ai(q)-em*ai(t));
        ib=w*(bi(q)-em*bi(t))*v;
    } else {
        const double y=m*r;
        float g,h,j,k;
        phase_pair(r,g,h);
        phase_pair(y,j,k);
        const float p=-float(r)*h-g, q=-float(y)*k-j;
        const float ip=float(r)*g-h,iq=float(y)*j-k;
        c1=scale*v*(p-q);
        c2=scale*v*(p-e*q);
        a=scale*(g-e*j)+c1;
        b=(-a-2*c1)*v;
        ic1=scale*v*(ip-iq);
        ic2=scale*v*(ip-e*iq);
        ia=scale*(h-e*k)+ic1;
        ib=(-ia-2*ic1)*v;
    }
    const float x=float(d.x),y=float(d.y),z=float(d.z);
    const size_t off=image.off+size_t(id)*image.stride;
    auto read=[&](int k) {return reduced?reduced[off+k]:float(weights[off+k]);};
    for(int i=0;i<2;++i) {
        const float l=float(image.axes.a[i]),h=float(image.axes.b[i]),n=float(image.axes.n[i]);
        const float g=h*z-n*y, f=n*x-l*z, t=l*x+h*y+n*z;
        const int o=2*i;
        im[o]=ic1*g; im[o+1]=ic1*f;
        im[o+4]=ic2*g; im[o+5]=ic2*f;
        im[o+8]=ia*l+ib*(x*t); im[o+9]=ia*h+ib*(y*t);
        if(!image.stride) {
            re[o]=c1*g; re[o+1]=c1*f;
            re[o+4]=c2*g; re[o+5]=c2*f;
            re[o+8]=a*l+b*(x*t); re[o+9]=a*h+b*(y*t);
        } else if(image.stride==3) {
            re[o]=re[o+1]=re[o+4]=re[o+5]=0.f;
            re[o+8]=l*read(0)+h*read(1);
            re[o+9]=l*read(1)+h*read(2);
        } else {
            for(int j=0;j<12;j+=4) {
                re[o+j]=read(o+j); re[o+j+1]=read(o+j+1);
            }
        }
    }
}

PRISM_HD inline int mirror_factor(int column) {
    return column==0 || column==3 ? -1 : 1;
}

// The sector is a runtime parameter and the split sectors have real C6 characters.
// W controls accumulation precision independently of the output type T.
template<bool split, class W=double, bool dual=false, bool quarter=false, bool sliced=false, class T>
PRISM_HD inline void matrix_tile(FlatView view,int sector,int eta,int mirror,int i,int j,
                                  ComplexPair<T>* destination,ComplexPair<T>* companion=nullptr,
                                  Slab rows={},Slab cols={}) {
    static_assert(!quarter || (!split && !dual));
    static_assert(!sliced || (!quarter && !dual));
    const int n=view.n;
    const bool reflected=!split && i>=n;
    const auto* row=view.images+18*((i>=n?i-n:i)-view.first);
    const DeviceSite src=view.points[j>=n?j-n:j];
    W r[16]={},q[16]={},dr[dual?16:1]={},dq[dual?16:1]={};
    for(int kx=0;kx<(split?2:1);++kx) {
        const bool flip=split ? kx!=0 : (reflected!=(j>=n));
        for(int kz=0;kz<2;++kz) {
            const int sz=kz ? -1:1;
            const int id=src.id[2*int(flip)+kz];
            const int type=src.cap ? kz+1 : 0;
            const int zs=kz ? eta:1;
            const double x=flip ? -src.r.x : src.r.x;
            const double y=src.cap ? src.v : sz*src.r.z;
            for(int g=0;g<6;++g) {
                const auto& image=row[3*g+type+(sliced && split && flip ? view.extra_images:0)];
                W re[12],im[12];
                pair_sample(image,view.weights,id,{image.pos.x-x,image.pos.y-y,image.pos.z},
                            src.area,view.index,re,im,view.reduced);
                const int t=(g*sector)%6;
                const W c=t==0 ? 1. : t==3 ? -1. : t==1||t==5 ? .5 : -.5;
                const W s=split||t==0||t==3 ? 0. : ((t<3)!=reflected ? sqrt3*.5 : -sqrt3*.5);
                // In the two mirror subspaces the reflected sources change
                // sign. In a complex sector the reflected target changes
                // the sign of the sine component of the C6 transform.
                const W rc=dual&&split&&flip?0:c,rs=dual?0:s;
                const W dc=split&&flip?c:0;
                for(int u=0;u<2;++u) for(int v=0;v<2;++v) {
                    const int k=2*u+v;
                    const int d=u+4*v;
                    const W f=zs*(v&&!src.cap ? sz : 1)*(split&&flip ? mirror*mirror_factor(v) : 1);
                    const W h=f*sz*(split&&flip ? -1 : 1);
                    const W ar=rc*re[k]-rs*im[k], ai=rc*im[k]+rs*re[k];
                    const W br=rc*re[4+k]-rs*im[4+k], bi=rc*im[4+k]+rs*re[4+k];
                    const W cr=rc*re[8+k]-rs*im[8+k], ci=rc*im[8+k]+rs*re[8+k];
                    r[d]-=f*ar; q[d]-=f*ai;
                    r[d+10]-=h*br; q[d+10]-=h*bi;
                    r[d+2]-=f*ci; q[d+2]+=f*cr;
                    r[d+8]+=h*ci; q[d+8]-=h*cr;
                    if constexpr(dual) {
                        const W x=dc*re[k]-s*im[k], y=dc*im[k]+s*re[k];
                        const W e=dc*re[4+k]-s*im[4+k], o=dc*im[4+k]+s*re[4+k];
                        const W w=dc*re[8+k]-s*im[8+k], z=dc*im[8+k]+s*re[8+k];
                        dr[d]-=f*x; dq[d]-=f*y;
                        dr[d+10]-=h*e; dq[d+10]-=h*o;
                        dr[d+2]-=f*z; dq[d+2]+=f*w;
                        dr[d+8]+=h*z; dq[d+8]-=h*w;
                    }
                }
            }
        }
    }
    if(i==j) {
        r[0]+=1.; r[5]+=1.;
        r[10]+=.5*(1+view.index*view.index);
        r[15]+=.5*(1+view.index*view.index);
    }
    const size_t ld=sliced?rows.rows():(split||quarter?4:8)*n;
    for(int v=0;v<4;++v) for(int u=0;u<4;++u) {
        const int t=u+4*v;
        const double f=reflected ? mirror_factor(u)*mirror_factor(v) : 1;
        if constexpr(dual) {
            const int ii=split?i:i+n,jj=split?j:(j>=n?j-n:j+n);
            const int sign=split?1:mirror_factor(u)*mirror_factor(v);
            destination[4*i+u+ld*(4*j+v)]={T(r[t]+dr[t]),T(q[t]+dq[t])};
            companion[4*ii+u+ld*(4*jj+v)]={T(sign*(r[t]-dr[t])),T(sign*(q[t]-dq[t]))};
        } else {
            // A Schur quadrant uses the global orbit indices for physics
            // and diagonal jumps, then local indices for dense storage.
            int row=quarter && i>=n?i-n:i,col=quarter && j>=n?j-n:j;
            if constexpr(sliced) { row-=rows.offset(n); col-=cols.offset(n); }
            destination[4*row+u+ld*(4*col+v)]={T(f*r[t]),T(f*q[t])};
        }
    }
}

#ifdef PRISM_CUDA
void launch_matrix(FlatView,int,int,int,ComplexPair<float>*,bool);
void launch_matrix(FlatView,int,int,int,ComplexPair<double>*,bool);
void launch_dual_matrix(FlatView,int,int,int,ComplexPair<float>*,ComplexPair<float>*);
#endif
} // namespace prism
