#pragma once
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bem_p2p_table {
// Real-k radial Green derivatives in s=r². For d=x-y and q a source,
// the vector action is h*d*(d.q)+b*q and the curl uses g times d and q.
constexpr int degree=5, log_bins=7, shift=52-log_bins;
constexpr int low=-24, high=-4, count=(high-low)*(1<<log_bins);
constexpr uint64_t first=uint64_t(low+1023)<<log_bins;
struct Cell { double a[degree+1][6]; };

inline void add_medium(long double (&cell)[degree+1][6],long double s,long double k,
                       long double curl_weight,long double hessian_weight) {
    using C=std::complex<long double>;
    const long double r=std::sqrt(s),k2=k*k;
    // 4sG''+6G'+k²G=0 gives the Taylor series in (s-s0)/s0.
    C c[degree+3];
    c[0]=std::polar(1.L/(4*std::acos(-1.L)*r),k*r);
    c[1]=c[0]*C(-.5L,k*r/2);
    for(int n=0;n<=degree;++n)
        c[n+2]=-((long double)((n+1)*(4*n+6))*c[n+1]+k2*s*c[n])/(long double)(4*(n+1)*(n+2));
    long double scale=1;
    for(int n=0;n<=degree;++n) {
        const C g=(2.L*(n+1)/s)*c[n+1],h=(4.L*(n+1)*(n+2)/(s*s))*c[n+2];
        const C value[3]={g*scale,h*scale,(g+k2*c[n])*scale};
        for(int j=0;j<3;++j){
            const long double w=j==0?curl_weight:hessian_weight;
            cell[n][2*j]+=w*value[j].real();
            cell[n][2*j+1]+=w*value[j].imag();
        }
        scale/=s;
    }
}

inline std::vector<Cell> make_coefficients(double ke,double ce,bool two_media,double ki,double ci) {
    std::vector<Cell> table(count);
    for(int i=0;i<count;++i) {
        uint64_t bits=((first+i)<<shift)+(uint64_t(1)<<(shift-1));
        double center;std::memcpy(&center,&bits,sizeof(center));
        long double cell[degree+1][6]={};
        add_medium(cell,center,ke,ce,1);
        if(two_media)add_medium(cell,center,ki,-ci,-1);
        for(int n=0;n<=degree;++n)for(int j=0;j<6;++j)table[i].a[n][j]=double(cell[n][j]);
    }
    return table;
}

inline std::vector<Cell> make(double k) {return make_coefficients(k,1,false,0,0);}

struct Pair { float hi,lo; };
struct PackedCell { Pair lead[3][6]; float tail[3][6]; };

inline std::vector<PackedCell> pack(const std::vector<Cell>& exact) {
    std::vector<PackedCell> table(count);
    for(int i=0;i<count;++i) {
        const double width=std::ldexp(1.,low+(i>>log_bins)-log_bins);
        double scale=1.;
        for(int n=0;n<=degree;++n) {
            for(int j=0;j<6;++j) {
                const double a=exact[i].a[n][j]*scale;
                const float hi=float(a);
                if(n<3)table[i].lead[n][j]={hi,float(a-double(hi))};
                else table[i].tail[n-3][j]=hi;
            }
            scale*=width;
        }
    }
    return table;
}

inline std::vector<PackedCell> pack(double k) {return pack(make(k));}

#ifdef __CUDACC__
#define BEM_RADIAL_HD __host__ __device__ __forceinline__
#else
#define BEM_RADIAL_HD inline
#endif
BEM_RADIAL_HD bool evaluate(const Cell* table,double s,double k2,double (&out)[6]) {
    uint64_t u;
#ifdef __CUDA_ARCH__
    u=__double_as_longlong(s);
#else
    std::memcpy(&u,&s,8);
#endif
    const uint64_t key=u>>shift,index=key-first;
    if(index>=count || s*k2>225.)return false;
    u=(key<<shift)+(uint64_t(1)<<(shift-1));
    double center;
#ifdef __CUDA_ARCH__
    center=__longlong_as_double(u);
#else
    std::memcpy(&center,&u,8);
#endif
    const double t=s-center;
    for(int c=0;c<6;++c) {
        double sum=table[index].a[degree][c];
        for(int n=degree-1;n>=0;--n)sum=fma(t,sum,table[index].a[n][c]);
        out[c]=sum;
    }
    return true;
}
BEM_RADIAL_HD Pair two_sum(float a,float b) {
    const float s=a+b,v=s-a;
    return {s,(a-(s-v))+(b-v)};
}
BEM_RADIAL_HD Pair multiply_add(Pair a,Pair b,Pair c) {
#ifdef __CUDA_ARCH__
    const float product=__fmul_rn(a.hi,b.hi);
#else
    const float product=a.hi*b.hi;
#endif
    const Pair sum=two_sum(product,c.hi);
    float e=fmaf(a.hi,b.hi,-product);
    e=fmaf(a.hi,b.lo,e);
    e=fmaf(a.lo,b.hi,e);
    const float low=(e+c.lo)+sum.lo;
    return two_sum(sum.hi,low);
}

BEM_RADIAL_HD bool evaluate(const PackedCell* table,double s,double k2,Pair (&out)[6]) {
    uint64_t bits;
#ifdef __CUDA_ARCH__
    bits=__double_as_longlong(s);
#else
    std::memcpy(&bits,&s,8);
#endif
    const uint64_t key=bits>>shift,index=key-first;
    if(index>=count || s*k2>225.)return false;
    const uint64_t cb=(key<<shift)+(uint64_t(1)<<(shift-1));
    const uint64_t wb=(uint64_t(2046+log_bins)-(bits>>52))<<52;
    double center,inv_width;
#ifdef __CUDA_ARCH__
    center=__longlong_as_double(cb);inv_width=__longlong_as_double(wb);
#else
    std::memcpy(&center,&cb,8);std::memcpy(&inv_width,&wb,8);
#endif
    const double delta=(s-center)*inv_width;
    const Pair t={float(delta),float(delta-double(float(delta)))};
    const auto& cell=table[index];
    for(int c=0;c<6;++c) {
        const float tail=fmaf(t.hi,fmaf(t.hi,cell.tail[2][c],cell.tail[1][c]),cell.tail[0][c]);
        const Pair a2=cell.lead[2][c];
        const Pair high=two_sum(a2.hi,fmaf(t.hi,tail,a2.lo));
        out[c]=multiply_add(t,multiply_add(t,high,cell.lead[1][c]),cell.lead[0][c]);
    }
    return true;
}
#undef BEM_RADIAL_HD
}
