#pragma once
#include "waves.hpp"
#include "weights.hpp"
#include <omp.h>

namespace prism {
// Each pair of fundamental sites has 24 images. Evaluate the dyadics
// once for the two z parities and for both vertical mirror eigenspaces.
// Non-real characters need both Fourier signs, obtained from the same
// six samples. Matrices stay column-major throughout the solve.
constexpr int mirror_sign[4]={-1,1,1,-1};

// Host quadrature without a close-panel correction. Evaluate the two
// wavenumbers once and reuse both sine/cosine pairs for the complex kernel.
// Retain the scalar series and self term for short separations.
inline void kernel_pair(double *re,double *im,double m,const Orientation& axes,V d,double area) {
    const double r2=d.norm2(), r=std::sqrt(r2), s=m*r;
    if(m==1. || r<.035) {
        kernel<false>(re,m,axes,d,area);
        kernel<true>(im,m,axes,d,area);
        return;
    }
    const double e=m*m, w=area*(1./(4*pi))/(r2*r);
    const double cr=std::cos(r),sr=std::sin(r),cs=std::cos(s),ss=std::sin(s);
    auto emit=[&](double* out,double u,double v,double g,double h) {
        const double c1=g-h,c2=g-e*h;
        const double a=r2*(u-e*v)+c1, b=-a-2*c1;
        axes.project(out,w*c1,w*c2,w*a,w*b/r2,d.x,d.y,d.z);
    };
    emit(re,cr,cs,-r*sr-cr,-s*ss-cs);
    emit(im,sr,ss, r*cr-sr, s*cs-ss);
}

struct Samples {
    alignas(64) double r[6][12],q[6][12];
    void evaluate(const std::vector<Image>& images,const Site& point,int id,
                  int sx,int sz,double m) {
        const double u=sx*point.r.x, v=point.cap ? point.v : sz*point.r.z;
        const int type=point.cap ? (sz>0 ? 1 : 2) : 0;
        for(int g=0;g<6;++g) {
            const auto &image=images[type+3*g];
            const V d={image.pos.x-u,image.pos.y-v,image.pos.z};
            if(image.weights.corrected()) {
                image.weights.get(r[g],id,image.axes);
                kernel<true>(q[g],m,image.axes,d,point.weight);
            } else kernel_pair(r[g],q[g],m,image.axes,d,point.weight);
        }
    }
    template<int s>
    inline void transform(Z *positive,Z *negative) const {
        constexpr double sign=s==0||s==2 ? 1. : -1.;
        for(int k=0;k<12;++k) {
            const double a=r[0][k]+sign*r[3][k], b=r[1][k]+sign*r[4][k], c=r[2][k]+sign*r[5][k];
            const double d=q[0][k]+sign*q[3][k], e=q[1][k]+sign*q[4][k], f=q[2][k]+sign*q[5][k];
            if constexpr(s==0 || s==3) {
                positive[k]={a+sign*b+c,d+sign*e+f};
            } else {
                const double x=a-.5*(sign*b+c),y=d-.5*(sign*e+f);
                const double u=(sqrt3*.5)*(b-sign*c),v=(sqrt3*.5)*(e-sign*f);
                positive[k]={x-v,y+u};
                negative[k]={x+v,y-u};
            }
        }
    }
};

// +/- z contributions. After this combination, the N D kernels enter
// the two off-diagonal positions with opposite parity.
struct Pair {
    Z top[12],bottom[12];
    template<bool reflected,bool split,class T>
    inline void place(Matrix<T>& a,int row,int col,int sx,int eta,int mirror,bool cap) const {
        for(int u=0;u<2;++u) for(int v=0;v<2;++v) {
            auto write=[&](int i,int j,Z z) {
                if constexpr(reflected) z*=double(mirror_sign[i]*mirror_sign[j]);
                if constexpr(split) {
                    if(sx<0) {
                        a(row+i,col+j)+=T(z*double(mirror*mirror_sign[j]));
                        return;
                    }
                }
                a(row+i,col+j)=T(z);
            };
            const int k=2*u+v;
            const double t=(!cap && v) ? -eta : eta;
            write(u,v,-(top[k]+t*bottom[k]));
            write(u+2,v+2,-(top[4+k]-t*bottom[4+k]));
            const Z x=top[8+k]+t*bottom[8+k],y=top[8+k]-t*bottom[8+k];
            write(u+2,v,{-x.imag(),x.real()});
            write(u,v+2,{y.imag(),-y.real()});
        }
    }
};

template<class T> struct System {
    int parity_z,mirror;
    Matrix<T> a;
    System(int n,int h,int flip):parity_z(h),mirror(flip),a((flip?4:8)*n,(flip?4:8)*n) {}
};

template<int s,class T>
inline void assemble_sector(const Near& tables,std::vector<System<T>>& systems) {
    constexpr bool split=s==0||s==3;
    const Mesh& mesh=tables.mesh;
    const int n=mesh.n;
    const double m=tables.m;
    const double add[4]={1.,1.,.5*(1+m*m),.5*(1+m*m)};
    #pragma omp parallel for schedule(dynamic,8)
    for(int i=0;i<n;++i) {
        const auto &images=tables.rows[i];
        Samples work;
        for(int j=0;j<n;++j) {
            const auto &point=mesh.points[j];
            for(int sx:{1,-1}) {
                Pair base,partner;
                work.evaluate(images,point,mesh.source_id(j,sx,1),sx,1,m);
                work.transform<s>(base.top,partner.top);
                work.evaluate(images,point,mesh.source_id(j,sx,-1),sx,-1,m);
                work.transform<s>(base.bottom,partner.bottom);
                for(auto& sys:systems) {
                    const int eta=-parity(sys.parity_z);
                    if constexpr(split) {
                        base.place<false,true>(sys.a,4*i,4*j,sx,eta,sys.mirror,point.cap);
                    } else {
                        base.place<false,false>(sys.a,4*i,4*(j+(sx<0?n:0)),sx,eta,0,point.cap);
                        partner.place<true,false>(sys.a,4*(n+i),4*(j+(sx>0?n:0)),sx,eta,0,point.cap);
                    }
                }
            }
        }
        for(auto& sys:systems) for(int t=0;t<4;++t) {
            int k=4*i+t;
            sys.a(k,k)+=T(add[t]);
            if constexpr(!split) sys.a(k+4*n,k+4*n)+=T(add[t]);
        }
    }
}

template<class T>
inline std::vector<System<T>> assemble(const Near& tables,int sector,int first,int last,bool host=true) {
    std::vector<System<T>> systems;
    const int n=host ? tables.mesh.n : 0;
    for(int h=first;h<=last;++h) {
        if(sector==0 || sector==3) {
            systems.emplace_back(n,h,1);
            systems.emplace_back(n,h,-1);
        } else systems.emplace_back(n,h,0);
    }
    if(!host) return systems;
    switch(sector) {
        case 0: assemble_sector<0>(tables,systems); break;
        case 1: assemble_sector<1>(tables,systems); break;
        case 2: assemble_sector<2>(tables,systems); break;
        case 3: assemble_sector<3>(tables,systems); break;
        default: throw std::invalid_argument("invalid sector");
    }
    return systems;
}
} // namespace prism
