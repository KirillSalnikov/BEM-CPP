// Fused CPU preparation for the C6 incident packets. No CUDA state is used.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

using Z = std::complex<double>;

static double peak(double squared, bool invalid, const Z* values, size_t count) {
    if (invalid) return std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(squared) && squared >= std::numeric_limits<double>::min())
        return std::sqrt(squared);
    double value = 0;
    for (size_t j=0;j<count;++j) value=std::max(value,std::abs(values[j]));
    return value;
}

extern "C" double bem_field(size_t count,int pol,int m,int threads,
    const int32_t* ri,const int32_t* ti,const double* positions,
    const double* radii,const double* theta,const double* phi,
    const double* j,const double* tangential,const double* radial,
    const double* y,const double* xt,const double* xp,Z* field) {
    double maximum=0;
    int invalid=0;
    const Z I(0,1);
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(max:maximum) reduction(|:invalid)
    for(size_t i=0;i<count;++i) {
        const auto r=ri[i],t=ti[i];
        const double st=std::sin(theta[t]),ct=std::cos(theta[t]);
        const double sp=std::sin(phi[i]),cp=std::cos(phi[i]);
        const Z phase=std::polar(1.,m*phi[i]);
        const double a=xt[t],b=xp[t];
        const double rho=radii[r] ? (positions[3*i]*cp+positions[3*i+1]*sp)/radii[r] : 0;
        const double uz=radii[r] ? positions[3*i+2]/radii[r] : 1;
        const double nr=radial[r]*y[t],nt=tangential[r];
        const Z mag=(pol ? -I : Z(1))*j[r]*phase;
        const Z ep=(pol ? Z(1) : -I)*phase;
        const Z el=I*(nr*rho-nt*b*uz);
        const double az=nt*a*(uz*ct+rho*st);
        Z* mh=field+6*i+(pol ? 3 : 0);
        Z* eh=field+6*i+(pol ? 0 : 3);
        mh[0]=mag*Z(a*ct*cp,-b*sp);
        mh[1]=mag*Z(a*ct*sp,b*cp);
        mh[2]=-mag*a*st;
        eh[0]=ep*(el*cp-az*sp);
        eh[1]=ep*(el*sp+az*cp);
        eh[2]=ep*(I*(nr*uz+nt*b*rho));
        for(int c=0;c<6;++c) {
            const double q=std::norm(field[6*i+c]);
            invalid |= std::isnan(q);
            maximum=std::max(maximum,q);
        }
    }
    return peak(maximum,invalid,field,count*6);
}

extern "C" void bem_pack(size_t count,int threads,int first,int paired,double scale,
    double wr,double wi,double dr,double di,const Z* scratch,Z* x,Z* y) {
    const Z w(wr,wi),d(dr,di),I(0,1);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(size_t i=0;i<count;++i) {
        for(int c=0;c<3;++c) {
            const size_t e=6*i+c,h=e+3;
            const Z E=scratch[e]/scale,H=scratch[h]/scale;
            Z xe=first ? E : x[e]+E, xh=first ? H : x[h]+H;
            Z ye=first ? w*E : y[e]+w*E, yh=first ? w*H : y[h]+w*H;
            if(paired) {
                xe+=I*H; xh-=I*E;
                ye+=(I*d)*H; yh+=(-I*d)*E;
            }
            x[e]=xe;x[h]=xh;y[e]=ye;y[h]=yh;
        }
    }
}

extern "C" double bem_normalize(size_t count,int threads,Z* field) {
    double maximum=0;
    int invalid=0;
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(max:maximum) reduction(|:invalid)
    for(size_t i=0;i<count;++i) {
        const double q=std::norm(field[i]);
        invalid |= std::isnan(q);
        maximum=std::max(maximum,q);
    }
    const double scale=peak(maximum,invalid,field,count);
    if(std::isfinite(scale) && scale>=1e-280) {
        #pragma omp parallel for schedule(static) num_threads(threads)
        for(size_t i=0;i<count;++i)field[i]/=scale;
    }
    return scale;
}
