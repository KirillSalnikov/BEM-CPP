#include "p2p_radial_factors.h"
#include "p2p_radial_table.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <stdexcept>

// Sweep bucket boundaries, midpoints and the two explicit fallback ranges.
static void check_radial_table() {
    using namespace bem_p2p_table;
    using C=std::complex<long double>;
    double worst=0.;
    for(double k:{1.,80.,104.928,128.}) {
        const auto full=make(k);
        const auto split=pack(k);
        auto compare=[&](double s) {
            double a[6];Pair b[6];
            const bool accepted=evaluate(full.data(),s,k*k,a);
            if(evaluate(split.data(),s,k*k,b)!=accepted)
                throw std::runtime_error("inconsistent table domain");
            const bool expected=s>=std::ldexp(1.,low) && s<std::ldexp(1.,high) && s*k*k<=225.;
            if(accepted!=expected)throw std::runtime_error("radial table fallback");
            if(!accepted)return;
            const long double r=std::sqrt((long double)s),kr=k*r;
            const C G=std::polar(1.L/(4*std::acos(-1.L)*r),kr);
            const C g=G*C(-1.L,kr)/(long double)s;
            const C ref[3]={g, G*C(3-kr*kr,-3*kr)/((long double)s*s),g+(long double)(k*k)*G};
            for(int j=0;j<3;++j) {
                const C v(a[2*j],a[2*j+1]);
                const C w(double(b[2*j].hi)+b[2*j].lo,double(b[2*j+1].hi)+b[2*j+1].lo);
                worst=std::max(worst,double(std::max(abs(v-ref[j]),abs(w-ref[j]))/abs(ref[j])));
            }
        };
        compare(0.);compare(std::ldexp(1.,high));compare(1e-24);
        for(int i=0;i<count;++i) {
            uint64_t edge=(first+i)<<shift;double s;std::memcpy(&s,&edge,8);
            compare(s);compare(std::nextafter(s,0.));
            compare(s+.5*std::ldexp(1.,low+(i>>log_bins)-log_bins));
        }
    }
    std::printf("tabulated radial coefficient relative error %.3e\n",worst);
    if(!std::isfinite(worst) || worst>1e-11)throw std::runtime_error("radial interpolation accuracy");
}

// Independent long-double derivatives, including the cancellation in
// 2*bG-aG and both radial and tangential vector actions. No CUDA required.
int main() try {
    check_radial_table();
    using C = std::complex<long double>;
    const long double pi = std::acos(-1.L);
    std::mt19937_64 rng(17083);
    std::uniform_real_distribution<double> uniform(-1., 1.);
    double worst = 0;
    int cases = 0;
    for (int exponent = -11; exponent <= 8; ++exponent)
    for (double phase : {0., 1e-8, .1, 1., std::sqrt(3.), 3., 10., 100., 1000.})
    for (int trial = 0; trial < 32; ++trial) {
        const double radius = std::pow(10., exponent)*(1.5+.4*uniform(rng));
        const double k = phase/radius, inv = 1/radius;
        const double gr = std::cos(k*radius)/(4*double(pi)*radius);
        const double gi = std::sin(k*radius)/(4*double(pi)*radius);
        const double g_re = -gr*inv*inv-gi*k*inv;
        const double g_im = gr*k*inv-gi*inv*inv;
        double ar, ai, br, bi;
        bem_p2p::radial_from_gradient_real(g_re,g_im,gr,gi,k*k,ar,ai,br,bi);
        const long double r=radius, wave=k;
        const C green=std::exp(C(0,wave*r))/(4*pi*r);
        const C first=green*C(-1/r,wave);
        const C second=green*C(2/(r*r)-wave*wave,-2*wave/r);
        const C a=second-first/r, b=-first/r;
        // Scalar coefficients can have zero components; use complex norms.
        double error=double(std::max(std::abs(C(ar,ai)-a),std::abs(C(br,bi)-b)) /
                                 std::max(std::abs(a),std::abs(b)));
        long double u[3]={uniform(rng),uniform(rng),uniform(rng)};
        const long double len=std::sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
        C q[3],dot=0;
        for(int d=0;d<3;++d){u[d]/=len;q[d]=C(uniform(rng),uniform(rng));dot+=u[d]*q[d];}
        long double diff=0,norm=0;
        for(int d=0;d<3;++d){
            const C exact=u[d]*a*dot+(2.L*b-a)*q[d];
            const C value=u[d]*C(ar,ai)*dot+(2.L*C(br,bi)-C(ar,ai))*q[d];
            diff+=std::norm(value-exact);norm+=std::norm(exact);
        }
        error=std::max(error,double(std::sqrt(diff/norm)));
        if(!std::isfinite(error)||error>2e-12)throw std::runtime_error("radial identity accuracy");
        worst=std::max(worst,error);++cases;
    }
    std::printf("PASS %d coefficient/vector cases against long-double derivatives; max relative L2 %.3e\n",cases,worst);
} catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
