#pragma once
#include "geometry.hpp"
#include <iostream>

namespace prism {
// The horizontal kernel assigns one lane per node. The vertical recurrence
// is strided and has no warp-size restriction. Bound both at plan time too.
inline void check_product_size(const Patch& panel) {
    if(panel.max_u>256 || panel.v.n>1024)
        throw std::invalid_argument("GPU quadrature needs <=256 x 1024 nodes per patch");
}
// Three two-by-two tangential tensors. First two are N curl(S1-aSm).
// The third is N ((I+grad grad)S1 - (m^2 I+grad grad)Sm).
// N is left cross multiplication by the normal of the observation face.
template<typename T> using Kernels = std::array<T,12>;
struct Orientation {
    double a[2], b[2], n[2];
    PRISM_HD Orientation(Frame target, Frame source) {
        const V v[2]={target.b*(-1.),target.a};
        for(int i=0;i<2;++i) {
            a[i]=v[i].dot(source.a); b[i]=v[i].dot(source.b); n[i]=v[i].dot(source.n);
        }
    }
    template<typename T>
    PRISM_HD inline void project(T *out, T c1,T c2,T diag,T radial,double x,double y,double z) const {
        for(int i=0;i<2;++i) {
            const double p=b[i]*z-n[i]*y, q=n[i]*x-a[i]*z;
            out[2*i]=c1*p; out[2*i+1]=c1*q;
            out[4+2*i]=c2*p; out[4+2*i+1]=c2*q;
            const double t=a[i]*x+b[i]*y+n[i]*z;
            out[8+2*i]=diag*a[i]+radial*(x*t);
            out[8+2*i+1]=diag*b[i]+radial*(y*t);
        }
    }
};

// All non-smooth terms are real when the indices are real. Use the
// difference before quadrature, including the 1/r^3 cancellation analytically.
template<bool imag, bool planar=false>
PRISM_HD inline void kernel(double *out,double m,const Orientation& axes,V d,double area) {
    if(m==1.) {
        for(int i=0;i<(planar?3:12);++i) out[i]=0.;
        return;
    }
    constexpr double inv4pi=1./(4*pi);
    const double r2=d.norm2(), r=std::sqrt(r2), s=m*r, e=m*m;
    double a,b,c1,c2;
    if (r<1.e-13) {
        const double self = imag ? area*(1-e*m)/(6*pi) : 0.;
        if constexpr(planar) {
            out[0]=out[2]=self;
            out[1]=0.;
        } else {
            axes.project(out,0.,0.,self,0.,0.,0.,0.);
        }
        return;
    }
    if (r<.035 && s<.035) {
        const double t=s*s;
        if constexpr(imag) {
            // Im(A), Im(B) and Im(r^2 dG/dr) through order seven.
            auto aa=[](double z) { return 2./3+z*(-2./15+z/140); };
            auto bb=[](double z) { return z*(1./15-z/210); };
            auto cc=[](double z) { return -1./3+z*(1./30-z/840); };
            a=r*r2*(aa(r2)-e*m*aa(t));
            b=r*r2*(bb(r2)-e*m*bb(t));
            c1=r*r2*(cc(r2)-e*m*cc(t));
            c2=r*r2*(cc(r2)-e*e*m*cc(t));
        } else {
            auto aa=[](double z) { return z*(.5+z*(-.375+z*(25./720-49*z/40320))); };
            auto bb=[](double z) { return z*(.5+z*(.125+z*(-15./720+35*z/40320))); };
            auto cc=[](double z) { return z*(-.5+z*(.125+z*(-5./720+7*z/40320))); };
            a=aa(r2)-aa(t);
            b=bb(r2)-bb(t);
            c1=cc(r2)-cc(t);
            c2=c1+(e-1)*(1-cc(t));
        }
    } else {
        const double u=imag ? std::sin(r) : std::cos(r);
        const double v=imag ? std::sin(s) : std::cos(s);
        const double g=imag ? r*std::cos(r)-u : -r*std::sin(r)-u;
        const double h=imag ? s*std::cos(s)-v : -s*std::sin(s)-v;
        c1=g-h;
        c2=g-e*h;
        a=r2*(u-e*v)+c1;
        b=-a-2*c1;
    }
    const double w=area*inv4pi/(r2*r);
    if constexpr(planar) {
        out[0]=w*(a+b*d.x*d.x/r2);
        out[1]=w*b*d.x*d.y/r2;
        out[2]=w*(a+b*d.y*d.y/r2);
    } else {
        axes.project(out,w*c1,w*c2,w*a,w*b/r2,d.x,d.y,d.z);
    }
}

// Target-dependent cardinal product quadrature. The outer integral has
// at worst a logarithm on the target row, hence the power map there.
struct Segment {
    double a,b;
    int n;
    bool power;
};
template<class Emit>
inline void segments(const Axis& axis,double lo,double half,double target,
                     double dist,double k,int margin,bool outer,Emit emit) {
    const double hi=lo+2*half, c=clamp(target,lo,hi);
    double delta=std::hypot(target-c,dist);
    double tol=std::max(1.,half)*2.e-13;
    for(int sign: {-1,1}) {
        const double stop=sign==1 ? hi : lo;
        double a=c;
        double step=std::max(tol,delta*3.2);
        bool power=(outer && delta<tol);
        if (power) step=std::min(half,1.3);
        for(int j=0; j<80 && std::abs(stop-a)>tol; ++j) {
            const double b=std::abs(stop-a)<1.12*step ? stop : a+sign*step;
            auto arg=[&](double v){return std::acos(clamp(axis.param((v-lo-half)/half),-1.,1.));};
            const double range=std::abs(arg(a)-arg(b))*axis.n+k*std::abs(b-a);
            int n=margin+int(std::ceil((power?.79:.365)*range));
            emit(Segment{a,b,n,power});
            a=b;
            step*=4.2;
            power=false;
        }
    }
}

inline std::vector<Segment> split(const Axis &axis,double lo,double half,
                                  double target,double dist,double k,int margin,bool outer) {
    std::vector<Segment> out;
    segments(axis,lo,half,target,dist,k,margin,outer,[&](Segment s){out.push_back(s);});
    return out;
}

template<class Func>
inline void visit(const Segment& piece,Func f) {
    const auto [a,b,n,power]=piece;
    const auto &g=gauss(n);
    for(int i=0;i<n;++i) {
        double t=.5*(1+g.x[i]),w=.5*g.w[i]*std::abs(b-a);
        if(power) {
            w*=5*sq(sq(t));
            t*=sq(sq(t));
        }
        f(a+t*(b-a),w);
    }
}
template<class Func>
inline void visit(const std::vector<Segment>& pieces,Func f) {
    for(const auto& piece:pieces) visit(piece,f);
}

struct PanelWeights {
    // A coplanar target only requires the three independent in-plane
    // entries before taking N. All others need the three 2x2 tensors.
    int stride=0;
    std::vector<double> values;
    std::vector<float> reduced;
    size_t bytes() const {return values.size()*sizeof(double)+reduced.size()*sizeof(float);}
    // The CUDA mixed kernel consumes float weights. Round once after
    // double-precision integration, before sending these arrays repeatedly.
    void condense() {
        if(values.empty()) return;
        reduced.assign(values.begin(),values.end());
        std::vector<double>().swap(values);
    }
    bool corrected() const { return stride!=0; }
    inline void get(double* z,int i,const Orientation &axes) const {
        const double *entry=values.data()+i*stride;
        if(stride==12) {
            for(int j=0;j<12;++j) z[j]=entry[j];
        } else {
            std::fill_n(z,8,0.);
            for(int j=0;j<2;++j) {
                z[8+2*j]=axes.a[j]*entry[0]+axes.b[j]*entry[1];
                z[9+2*j]=axes.a[j]*entry[1]+axes.b[j]*entry[2];
            }
        }
    }
    template<int stride_>
    void compute(const Patch& panel,V x,double m,const Orientation& axes,int margin) {
        constexpr int nf=stride_;
        stride=nf;
        const int nv=panel.v.n, nu=panel.max_u;
        const auto &ux=panel.rows.front().x;
        const double k=std::max(1.,m);
        const double lower=panel.mid-panel.half, height=2*panel.half;
        const double outside=std::max(0.,std::abs(x.x)-panel.length/2);
        const auto outer=split(panel.v,lower,panel.half,x.y,std::hypot(outside,x.z),
                               k*panel.vertical_scale(),margin,true);
        const int stride_all=nu*nf;
        std::vector<double> matrix(nv*stride_all,0.);
        std::vector<double> ly(nv),lx(nu),weight(stride_all);
        // On a rectangle, all full segments from the clamped target
        // abscissa to one of the two ends have identical Gauss nodes.
        // Reuse only their cardinal values. A triangle changes width.
        std::vector<double> fixed[2];
        visit(outer,[&](double v,double w) {
            const double half=panel.width(v);
            if(half<height*1.e-15) return;
            panel.v.interpolate((v-panel.mid)/panel.half,ly.data());
            std::fill(weight.begin(),weight.end(),0.);
            const double dv=x.y-v;
            const double dist=std::hypot(dv,x.z);
            const auto inner=split(ux,-half,half,x.x,dist,k,margin,false);
            for(const auto &seg:inner) {
                const bool cache=!panel.cap && seg.a==clamp(x.x,-half,half) && std::abs(seg.b)==half;
                auto& table=fixed[seg.b>0];
                const bool ready=cache && table.size()==size_t(seg.n)*nu;
                if(cache && !ready) table.resize(size_t(seg.n)*nu);
                int node=0;
                visit(seg,[&](double u,double q) {
                    double f[12];
                    kernel<false,nf==3>(f,m,axes,{x.x-u,dv,x.z},q*w);
                    double* interp=cache?table.data()+size_t(node++)*nu:lx.data();
                    if(!ready) ux.interpolate(u/half,interp);
                    for(int h=0;h<nf; ++h) {
                        double *cur=weight.data()+h*nu;
                        const double z=f[h];
                        #pragma omp simd
                        for(int i=0; i<nu; ++i) cur[i]+=z*interp[i];
                    }
                });
            }
            for(int j=0; j<nv; ++j) {
                double *row=matrix.data()+j*stride_all;
                const double c=ly[j];
                #pragma omp simd
                for(int i=0; i<stride_all; ++i) row[i]+=c*weight[i];
            }
        });
        values.resize(panel.full*nf);
        // A triangular patch has shorter horizontal rows near its apex.
        // Resample each mapped row on the widest row before the outer interpolation.
        for(int j=0; j<nv; ++j) {
            const auto &row=panel.rows[j];
            const int n=row.x.n;
            const double *src=matrix.data()+j*stride_all;
            double *dest=values.data()+nf*row.offset;
            if (n==nu) {
                for(int i=0;i<n;++i)
                    for(int h=0;h<nf;++h) dest[nf*i+h]=src[h*nu+i];
            } else {
                std::vector<double> tmp(n*nf,0.);
                for(int i=0; i<nu; ++i) {
                    row.x.interpolate(ux.x[i],lx.data());
                    for(int h=0;h<nf;++h) {
                        const double c=src[h*nu+i];
                        for(int a=0;a<n;++a) tmp[h*n+a]+=c*lx[a];
                    }
                }
                for(int i=0;i<n;++i)
                    for(int h=0;h<nf;++h) dest[nf*i+h]=tmp[h*n+i];
            }
        }
    }
};

struct Image {
    int rot,side,kind;
    Frame basis;
    Orientation axes;
    V pos;
    PanelWeights weights;
    Image(const Site& target,const Patch& p,int rot,int sign) :
        rot(rot),side(sign),kind(p.cap),basis(p.source_frame(rot,sign)),
        axes(target.axes,basis),pos(basis.local(p.cap ? target.r-ez*(sign*p.normal) : target.r)) {
        if(!p.cap) pos.z-=p.normal;
        if(std::abs(pos.z)<1.e-12) pos.z=0;
    }
    int correction_size(const Patch& p,double reach) const {
        V local=pos;
        local.z+=p.normal;
        if(p.dist2(local)>sq(reach)) return 0;
        return std::abs(pos.z)<1.e-12 ? 3 : 12;
    }
    void correct(const Patch& p,double m,double reach,int margin) {
        const int stride=correction_size(p,reach);
        if(!stride) return;
        if(stride==3) {
            pos.z=0;
            weights.compute<3>(p,pos,m,axes,margin);
        } else weights.compute<12>(p,pos,m,axes,margin);
    }
};
struct Near {
    const Mesh& mesh;
    double m;
    std::vector<std::vector<Image>> rows;
    bool reduced=false;
    Near(const Mesh& mesh,double m):mesh(mesh),m(m),rows(mesh.n) {
        for(int i=0;i<mesh.n;++i) {
            rows[i].reserve(18);
            for(int g=0;g<6;++g) {
                rows[i].emplace_back(mesh.points[i],mesh.patches[0],g,1);
                for(int s:{1,-1}) rows[i].emplace_back(mesh.points[i],mesh.patches[1],g,s);
            }
        }
    }
    void prepare(double reach,int margin,bool compact=false) {
        reduced=compact;
        #pragma omp parallel for schedule(dynamic)
        for(int i=0; i<mesh.n; ++i) {
            for(auto &image:rows[i]) {
                image.correct(mesh.patches[image.kind],m,reach,margin);
                if(compact) image.weights.condense();
            }
        }
    }
    size_t estimate(double reach) const {
        size_t bytes=0;
        for(const auto &row:rows)
            for(const auto &image:row) {
                const auto& p=mesh.patches[image.kind];
                bytes+=sizeof(double)*p.full*image.correction_size(p,reach);
            }
        return bytes;
    }
    size_t bytes() const {
        size_t bytes=0;
        for(const auto &row:rows)
            for(const auto &image:row) bytes+=image.weights.bytes();
        return bytes;
    }
};
} // namespace prism
