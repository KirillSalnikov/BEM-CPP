#pragma once
#include "flat.hpp"
#include "waves.hpp"

// Device-side synthesis of regular vector spherical waves on each orbit.
// Only O(nL) radial samples and diagonal Legendre data cross the bus.
// The projection is stored as its adjoint, so it has the same contiguous
// site indices as the right-hand sides. cuBLAS does the final conjugation.
namespace prism {
struct WaveSite {
    V a,b;                         // local axes in the (er, et, ep) frame
    double ct,inv_st,weight;
};
struct WaveLevel {
    double j,g,c,phase_r,phase_i,diagonal;
};
struct WaveConstant {
    double root,inverse;
};
struct WaveLayout {
    int n,L,M;
    PRISM_HD size_t offset(int l,int u) const {
        return size_t(u*(2*L+3-u)/2+l-u);
    }
    size_t pairs() const {return offset(L,M)+1;}
    size_t levels() const {return size_t(n)*(L+1);}
    size_t bytes() const {
        return sizeof(WaveSite)*n+sizeof(WaveLevel)*levels()+
               pairs()*(sizeof(WaveConstant)+sizeof(double)*n);
    }
};
struct WaveInput {
    WaveLayout shape;
    std::vector<WaveSite> sites;
    std::vector<WaveLevel> radial;
    std::vector<WaveConstant> constants;
    WaveInput(int n,int L,int M):shape{n,L,M},sites(n),
            radial(shape.levels()),constants(shape.pairs()) {
        for(int u=0;u<=M;++u)
            for(int l=u;l<=L;++l) {
                const double r=std::sqrt(double(l*l-u*u));
                constants[shape.offset(l,u)]={r,r ? 1./r : 0.};
            }
    }
    void store(int i,const Regular& h,double weight) {
        auto components=[&](V t) {return V{t.dot(h.er),t.dot(h.et),t.dot(h.ep)};};
        sites[i]={components(h.a),components(h.b),h.ct,1./h.st,weight};
        for(int l=0;l<=shape.L;++l) {
            const double norm=l?std::sqrt((2.*l+1)/(l*(l+1))) : 0.;
            const double j=h.bessel[l];
            const double g=l ? h.bessel[l-1]-l*j/h.r : 0.;
            radial[l*shape.n+i]={norm*j,norm*g,norm*l*(l+1)*j/h.r,
                               h.phases[l].real(),h.phases[l].imag(),h.leg(l,l)};
        }
    }
    WaveInput(const Mesh& mesh,int L,int M):WaveInput(mesh.n,L,M) {
        #pragma omp parallel
        {
            Regular h(L);
            #pragma omp for schedule(static)
            for(int i=0;i<mesh.n;++i) {
                const auto& p=mesh.points[i];
                h.prepare(p.r,frame(p.cap),true);
                store(i,h,p.weight);
            }
        }
    }
};

struct WaveView {
    WaveLayout d;
    const WaveSite* sites;
    const WaveLevel* radial;
    const WaveConstant* constants;
    double* legendre;
    PRISM_HD void generate(int i,int u) const {
        const double ct=sites[i].ct;
        double now=radial[u*d.n+i].diagonal,prev=0.,lower=0.;
        size_t k=d.offset(u,u);
        legendre[k*d.n+i]=now;
        for(int l=u+1;l<=d.L;++l) {
            const WaveConstant a=constants[++k];
            const double next=((2*l-1)*ct*now-lower*prev)*a.inverse;
            legendre[k*d.n+i]=next;
            lower=a.root; prev=now; now=next;
        }
    }
    using Pair=ComplexPair<double>;
    // Components are E_a, E_b, h_a, h_b, with h = -i times the
    // complementary regular vector wave. The phase includes (-1)^m.
    PRISM_HD static Pair project(V t,int p,double P,double T,double y,
                                 WaveLevel r,Pair z,bool magnetic) {
        const double a=p ? r.g*P*t.z : r.j*P*t.y;
        const double b=p ? -r.c*y*t.x-r.g*T*t.y : r.j*T*t.z;
        const Pair w={z.r*a-z.i*b,z.r*b+z.i*a};
        return magnetic ? Pair{w.i,-w.r}:w;
    }
    template<class T>
    PRISM_HD static void emit(ComplexPair<T>* b,ComplexPair<T>* o,const Pair* w,double scale) {
        for(int a=0;a<4;++a) {
            const double s=a==0 || a==3 ? -1.:1.;
            if(b) b[a]={T(s*w[3-a].r),T(s*w[3-a].i)};
            if(o) o[a]={T(scale*w[a].r),T(scale*w[a].i)};
        }
    }
    template<class T,int half=-1,bool orbit=true>
    PRISM_HD void synthesize(int i,int j,int mirror,const Mode& mode,
                            ComplexPair<T>* rhs,ComplexPair<T>* adjoint,Slab rows={}) const {
        const int l=mode.l,u=mode.m<0?-mode.m:mode.m;
        const WaveSite site=sites[i];
        const WaveLevel r=radial[l*d.n+i],f=radial[u*d.n+i];
        const size_t k=d.offset(l,u);
        double y,prev;
        if(legendre) {
            y=legendre[k*d.n+i];
            prev=l==u ? 0.:legendre[(k-1)*d.n+i];
        } else {
            // Tight VRAM budgets can trade the O(n L M) lookup table for
            // exactly the same recurrence, evaluated only on requested modes.
            y=f.diagonal;
            prev=0.;
            double lower=0.;
            size_t pos=d.offset(u,u);
            for(int v=u+1;v<=l;++v) {
                const WaveConstant a=constants[++pos];
                const double next=((2*v-1)*site.ct*y-lower*prev)*a.inverse;
                lower=a.root; prev=y; y=next;
            }
        }
        const double t=(l*site.ct*y-constants[k].root*prev)*site.inv_st;
        const double p=mode.m*y*site.inv_st;
        const double sign=(u&1)?-1.:1.;
        const Pair zp={f.phase_r,f.phase_i},zm={sign*f.phase_r,-sign*f.phase_i};
        const Pair z=mode.m<0?zm:zp,q=mode.m<0?zp:zm;
        const double scale=-(orbit ? (mirror ? 24. : 12.) : 1.)*site.weight/(4*pi);
        const size_t off=rows.count?size_t(j)*rows.rows()+4*(i-rows.first):
                                    size_t(j)*(mirror || half>=0?4:8)*d.n+4*i;
        Pair main[4],other[4];
        for(int a=0;a<4;++a) {
            const int pol=a>=2?1-mode.p:mode.p;
            const V axis=(a&1)?site.b:site.a;
            main[a]=project(axis,pol,p,t,y,r,z,a>=2);
            other[a]=project(axis,pol,-p,t,y,r,q,a>=2);
            if(mirror && u) {
                const double s=mirror*mode.flip();
                main[a].r=(main[a].r+s*other[a].r)*.7071067811865475244;
                main[a].i=(main[a].i+s*other[a].i)*.7071067811865475244;
            } else if(!mirror) {
                const double s=mode.flip()*mirror_factor(a);
                other[a].r*=s; other[a].i*=s;
            }
        }
        if constexpr(half==1) emit(rhs?rhs+off:nullptr,adjoint?adjoint+off:nullptr,other,scale);
        else emit(rhs?rhs+off:nullptr,adjoint?adjoint+off:nullptr,main,scale);
        if(half<0 && !mirror)
            emit(rhs?rhs+off+4*d.n:nullptr,adjoint?adjoint+off+4*d.n:nullptr,other,scale);
    }
};

#ifdef PRISM_CUDA
void launch_legendre(WaveView);
void launch_waves(WaveView,int,int,const Mode*,ComplexPair<float>*,ComplexPair<float>*);
void launch_waves(WaveView,int,int,const Mode*,ComplexPair<double>*,ComplexPair<double>*);
template<class T>
void launch_quarter(FlatView,int,int,int,int,ComplexPair<T>*,bool);
template<class T>
void launch_half_waves(WaveView,int,int,const Mode*,ComplexPair<T>*,bool);
template<class T>
void launch_submatrix(FlatView,int,int,int,Slab,Slab,ComplexPair<T>*,bool);
template<class T>
void launch_subwaves(WaveView,int,Slab,int,const Mode*,ComplexPair<T>*,bool);
#endif
} // namespace prism
