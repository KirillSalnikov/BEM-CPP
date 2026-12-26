#pragma once
#include "waves.hpp"
#include <fstream>
#include <functional>
#include <limits>

// Analytic Fourier reduction of the two azimuths of SO(3), with exact
// polynomial quadrature in cos(beta) for an angular expansion of degree L.
namespace prism::angular {

#ifdef __CUDACC__
#define ANGLE_HD __host__ __device__
#else
#define ANGLE_HD
#endif

struct Layout {
    int L,M,N,K,E,V,P,batch;
    int v0=0,base=0;
    static constexpr int padded(int n) {return ((n+7)/8)*8;}
    Layout(int order,int maximum,int count):
        L(order),M(maximum),N(padded(L+1)),K(padded(2*L+1)),E(padded(2*M+1)),
        V(M/3+1),P(V*(2*M+1-3*(V-1))),batch(std::min(count,L+1)) {
        if(L<1 || L>native_max_degree || M<1 || M>L || batch<=0 || batch>64)
            throw std::invalid_argument("invalid angular quadrature layout");
        if(std::max(size_t(batch)*N*K*E,size_t(K)*N*2*K)>std::numeric_limits<int>::max())
            throw std::invalid_argument("decrease the angular batch size");
    }
    // A nonnegative Fourier character v represents t-m=6v. The m≤t
    // triangle runs in consecutive rows, with t starting at -M+6v.
    ANGLE_HD int pair(int v,int t) const {return v*(2*M+1-3*(v+1))+t+M-base;}
    Layout slice(int first,int count) const {
        if(v0!=0 || first<0 || first>=V || count<1) throw std::invalid_argument("invalid angular slice");
        Layout part=*this;
        const int end=std::min(first+count,V);
        part.V=end-first;
        part.v0=first;
        part.base=first*(2*M+1-3*(first-1));
        part.P=end*(2*M+1-3*(end-1))-part.base;
        return part;
    }
    size_t coefficients() const {return size_t(P)*4*N*N;}
    // Omit all impossible l<|m| and n<|t| rows and columns. Use the
    // original rectangular layout only immediately before the GEMMs.
    size_t compact_offsets(std::vector<size_t>* dst=nullptr,bool reciprocal=false,
                           int first=0,int last=-1) const {
        if(v0!=0 || base!=0) throw std::invalid_argument("offsets require a whole angular table");
        if(last<0) last=V;
        if(first<0 || last>V || first>=last) throw std::invalid_argument("invalid angular host band");
        size_t count=0;
        if(dst) dst->assign(P+1,size_t(-1));
        for(int v=first;v<last;++v) for(int t=6*v-M;t<=M;++t) {
            if(reciprocal && t<3*v) {
                if(dst) (*dst)[pair(v,t)]=size_t(-1);
                continue;
            }
            if(dst) (*dst)[pair(v,t)]=count;
            count+=size_t(4)*(L+1-std::max(1,std::abs(t)))*(L+1-std::max(1,std::abs(t-6*v)));
        }
        if(dst) (*dst)[P]=count;
        return count;
    }
    size_t rotation() const {return size_t(batch)*N*K*E;}
    size_t observation() const {return size_t(K)*2*K*N;}
    size_t scratch1() const {return size_t(batch)*std::max({2UL*P*N,8UL*V*K*N,8UL*V*E*N});}
    size_t scratch2() const {return size_t(batch)*std::max({8UL*P*N,8UL*V*K*N,8UL*V*K*K});}
    bool kernel_indices_fit() const {
        return std::max({rotation(),observation(),scratch1(),scratch2()})<=
               size_t(std::numeric_limits<int>::max()) && 8*batch*V<=65535;
    }
    size_t bytes() const {
        return 4*(coefficients()+rotation()+observation()+scratch1()+scratch2())
                +8*(size_t(batch)*V*K*8+8*K+4*(K+N)+2*N*K)+4*P;
    }
};

// Different Fourier characters do not interfere after the two azimuthal
// integrals. Keep one contiguous band in RAM, even if a single complete
// compact table would be too large. A device slice lies within a host band.
struct Bands {
    std::vector<int> ends;
    size_t words=0;
    Bands(const Layout& d,bool reciprocal,size_t cap) {
        if(!cap) {
            words=d.compact_offsets(nullptr,reciprocal);
            ends.push_back(d.V);
            return;
        }
        size_t used=0;
        for(int v=0;v<d.V;++v) {
            const auto part=d.compact_offsets(nullptr,reciprocal,v,v+1);
            if(part>cap/sizeof(float)) throw std::invalid_argument("RAM limit below one Fourier character");
            if(part+used>cap/sizeof(float)) {
                ends.push_back(v);
                used=0;
            }
            used+=part;
            words=std::max(words,used);
        }
        ends.push_back(d.V);
    }
};

// For fixed (t,m), each packed column is an incident degree. Its four
// consecutive length-N vectors store Re/Im of T0+T1 and T0-T1 with
// i^(l-n) sqrt((2l+1)(2n+1))/2 absorbed. Here t,m are the outgoing and
// incident azimuthal orders. Horizontal parity fixes the incoming polarization.
ANGLE_HD inline void add_pair(float* entries,Layout d,Mode in,Mode out,bool doubled,
                              double real,double imag,const size_t* offsets=nullptr) {
    if(!doubled && out.m<in.m) return;
    const int n=out.l, l=in.l;
    const int delta=out.m-in.m,v=(delta<0?-delta:delta)/6;
    double r=real,u=imag;
    switch((l-n)&3) {
        case 1: r=-imag; u=real; break;
        case 2: r=-real; u=-imag; break;
        case 3: r=imag; u=-real; break;
    }
    for(int side=1;side>=(doubled?-1:1);side-=2) {
        if(side*delta<0) continue;
        const int pair=d.pair(v,side*out.m);
        int stride=d.N;
        size_t index=n+size_t(4)*d.N*(l+size_t(pair)*d.N);
        if(offsets) {
            if(offsets[pair]==size_t(-1)) continue;
            const int n0=out.m==0?1:out.m<0?-out.m:out.m;
            const int l0=in.m==0?1:in.m<0?-in.m:in.m;
            stride=d.L+1-n0;
            index=offsets[pair]+(n-n0)+size_t(4)*stride*(l-l0);
        }
        auto* ptr=entries+index;
        double f=(side<0 && ((n+l)&1))?-1.:1.;
        ptr[0]+=float(f*r); ptr[stride]+=float(f*u);
        f*=out.p?-1:1;
        ptr[2*stride]+=float(f*r); ptr[3*stride]+=float(f*u);
    }
}

struct Coefficients {
    Layout layout;
    std::vector<size_t> offsets;
    std::vector<float> entries;
    float* device=nullptr;     // optional device allocation owned by the caller
    int mask=0;
    std::vector<int> band_ends;
    bool reciprocal=false;
    explicit Coefficients(int order,int m,int batch,float* gpu=nullptr,bool compact=false,
                          bool projected=false,size_t cap=0):
        layout(order,m,batch),device(gpu),reciprocal(projected) {
        if(cap && (gpu || !compact)) throw std::invalid_argument("host bands need compact coefficients");
        band_ends.push_back(layout.V);
        if(!gpu && compact && cap) {
            Bands bands(layout,projected,cap);
            band_ends=std::move(bands.ends);
            entries.resize(bands.words);
            layout.compact_offsets(&offsets,projected,0,band_ends.front());
        } else if(!gpu) {
            entries.resize(compact?layout.compact_offsets(&offsets,projected):layout.coefficients());
        }
    }
    void reset_band(size_t i) {
        if(!i || i>=band_ends.size()) throw std::invalid_argument("invalid angular band");
        const auto n=layout.compact_offsets(&offsets,reciprocal,band_ends[i-1],band_ends[i]);
        if(n>entries.size())throw std::logic_error("compact angular host buffer too short");
        std::fill_n(entries.data(),n,0.f);
        mask=0;
    }
    const size_t* indices() const {return offsets.empty()?nullptr:offsets.data();}
    // The pair is numbered globally even while we integrate one slice.
    void unpack(int pair,int out_m,int in_m,float* dest) const {
        const auto d=layout;
        const int n0=std::max(1,std::abs(out_m)),l0=std::max(1,std::abs(in_m));
        const int stride=d.L+1-n0;
        std::fill_n(dest,4*d.N*d.N,0.f);
        if(offsets[pair]==size_t(-1)) {
            // After reciprocity projection, reflection followed by transposition
            // gives T(l,-m;n,-t)=T(n,t;l,m). The degree phase changes by
            // (-1)^(l+n), cancelled in the last two channels by output parity.
            const int v=(out_m-in_m)/6,other=d.pair(v,-in_m);
            if(offsets[other]==size_t(-1))throw std::logic_error("angular pair outside host band");
            const int ld=d.L+1-l0;
            const float* src=entries.data()+offsets[other];
            for(int n=n0;n<=d.L;++n) for(int c=0;c<4;++c) {
                const float* col=src+(4*(n-n0)+c)*ld;
                for(int l=l0;l<=d.L;++l)
                    dest[n+(4*l+c)*d.N]=(c<2 && ((n+l)&1)?-1.f:1.f)*col[l-l0];
            }
            return;
        }
        const float* src=entries.data()+offsets[pair];
        for(int j=0;j<4*(d.L+1-l0);++j)
            std::copy_n(src+j*stride,stride,dest+n0+(4*l0+j)*d.N);
    }
    void accept(const Basis& b) {
        const int bit=1<<(2*b.s+b.h);
        if(b.L!=layout.L || (mask&bit))
            throw std::invalid_argument("angular block order or multiplicity");
        mask|=bit;
    }
    void add(const Basis& b,const Matrix<Z>& t) {
        if(t.nr!=int(b.waves.size()) || t.nr!=t.nc)
            throw std::invalid_argument("angular block size or storage");
        accept(b);
        add_columns(b,t.data.data(),0,t.nc);
    }
    // Columns arrive in order, even when the file contains a larger
    // degree prefix than requested. The caller accepts the sector once.
    void add_columns(const Basis& b,const Z* data,int first,int count) {
        const int rows=int(b.waves.size());
        if(device || !data || first<0 || count<1 || first>rows-count)
            throw std::invalid_argument("invalid angular column panel");
        const auto d=layout;
        const bool doubled=b.s==1||b.s==2;
        std::vector<double> scale(d.N);
        for(int i=1;i<=d.L;++i) scale[i]=std::sqrt(i+.5);
        // A column j owns one (l,m) and all of its reflected partners.
        // No two j in a sector write the same (pair,l) vector.
        #pragma omp parallel for schedule(dynamic,16)
        for(int j=0;j<count;++j) {
            const Mode in=b.waves[first+j];
            if(std::abs(in.m)>d.M) continue;
            const size_t l=in.l;
            for(int i=0;i<rows;++i) {
                const Mode out=b.waves[i];
                if(std::abs(out.m)>d.M) continue;
                if(!doubled && out.m<in.m) continue;
                const Z z=data[size_t(j)*rows+i]*double(scale[l]*scale[out.l]);
                add_pair(entries.data(),d,in,out,doubled,z.real(),z.imag(),indices());
            }
        }
    }
};

// d^l_{mk}(angle) for fixed m,k is generated by an upward recurrence in l.
// The first nonzero entry is an extreme row or column, given by a binomial.
// The sign is that of the Condon-Shortley convention. Evaluate the recurrence
// in double before rounding data for the real matrix products.
struct RotationTables {
    const double *log_binomial,*inverse;
    int stride;
    ANGLE_HD double inv(int l,int m) const { return inverse[l*stride+(m<0?-m:m)]; }
};
struct Angle {
    double cosine,log_sine_half,log_cosine_half;
    static Angle from(double a) {
        return {std::cos(a),std::log2(std::max(std::sin(a/2),1.e-300)),
                std::log2(std::max(std::cos(a/2),1.e-300))};
    }
};
template<class Writer>
ANGLE_HD inline void rotate_degrees(const RotationTables& tab,Angle angle,int m,int k,int L,
                                     Writer write) {
    const int i=m<0?-m:m,j=k<0?-k:k;
    const int start=i>j?i:j;
    const int a=m>k ? m-k : k-m, b=m+k>0 ? m+k : -m-k;
    double prev=0.;
    const double power=tab.log_binomial[start*tab.stride+(a<b?a:b)]
                       +a*angle.log_sine_half+b*angle.log_cosine_half;
    double now=(m>k && (a&1) ? -1. : 1.)*exp2(power);
    write(start,now);
    double lower=0.;
    for(int l=start+1;l<=L;++l) {
        const double inv=tab.inv(l,m)*tab.inv(l,k);
        const double div=l==1 ? 1. : 1./(l-1);
        const double x=((2*l-1)*(l*angle.cosine-m*k*div)*now-l*div*lower*prev)*inv;
        write(l,x);
        lower=1./inv;
        prev=now;
        now=x;
    }
}

// Rows of C S C^H in the linear polarization basis, with circular indices
// ordered (-1, +1). Only the eight mirror-even Stokes entries survive.
// The factor of 1/2 in the Jones conversion is applied after squaring.
struct MuellerSum {
    double z[8]={};
    ANGLE_HD void add(double ar,double ai,double br,double bi,double cr,double ci,double dr,double di) {
        const double xr=ar+br+cr+dr,xi=ai+bi+ci+di;
        const double yr=-ai+bi-ci+di,yi=ar-br+cr-dr;
        const double ur=ai+bi-ci-di,ui=-ar-br+cr+dr;
        const double vr=ar-br-cr+dr,vi=ai-bi-ci+di;
        const double xx=xr*xr+xi*xi,yy=yr*yr+yi*yi,uu=ur*ur+ui*ui,vv=vr*vr+vi*vi;
        const double xvr=xr*vr+xi*vi, yvr=yr*ur+yi*ui;
        const double xvi=xi*vr-xr*vi, yvi=yi*ur-yr*ui;
        z[0]+=(xx+yy+uu+vv)*.125;
        z[1]+=(xx-yy+uu-vv)*.125;
        z[2]+=(xx+yy-uu-vv)*.125;
        z[3]+=(xx-yy-uu+vv)*.125;
        z[4]+=(xvr+yvr)*.25;
        z[5]+=(xvi-yvi)*.25;
        z[6]+=(-xvi-yvi)*.25;
        z[7]+=(xvr-yvr)*.25;
    }
};

struct RotationConstants {
    std::vector<double> log_binomial,inverse;
    explicit RotationConstants(int N):log_binomial(N*N),inverse(N*N) {
        constexpr double invlog2=1.4426950408889634074;
        for(int l=0;l<N;++l)
            for(int m=0;m<=l;++m) {
                log_binomial[l*N+m]=.5*invlog2*(std::lgamma(2*l+1.)-std::lgamma(m+1.)-std::lgamma(2*l-m+1.));
                inverse[l*N+m]=m==l ? 0. : 1./std::sqrt(double(l*l-m*m));
            }
    }
};

struct Integration {
    int width=0,passes=0;
    size_t peak=0; // arrays on the processor performing the contraction
    double refill_s=0.;
};
Integration integrate(Coefficients& coefficients,const std::string& path,int groups=0,
                      size_t gpu_limit=0,const std::function<void(Coefficients&)>& refill={});
} // namespace prism::angular
