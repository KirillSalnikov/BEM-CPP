#pragma once
#include "geometry.hpp"

namespace prism {
// Half-step interpolation on a meridian. A scalar incident component is
// exp(i r.d(beta)) times a polynomial of degree <=1 in sin and cos. Its
// Fourier coefficients are bounded by the Jacobi-Anger tail and Parseval.
// No smoothness assumption on the unknown surface current in r is needed.
struct PolarStencil {
    static constexpr int max_half=20;
    static constexpr double limit=2.e-6;
    int intervals=0;
    double bound=0.;
    std::vector<double> weights;

    // On |omega|<=pi*cut/n approximate 1/cos(omega/2) by a polynomial
    // in cos(omega). Convert cos(omega/2)*P(cos(omega)) into half-integer
    // cosines via DCT-IV. Use long double for extrapolation near pi.
    static std::vector<double> design(int n,int cut,int half) {
        const long double low=std::cos(std::acos(-1.L)*cut/n);
        long double x[max_half],angle[max_half],coef[max_half]={};
        for(int i=0;i<half;i++) {
            angle[i]=std::acos(-1.L)*(i+.5L)/half;
            x[i]=std::cos(angle[i]);
            const long double y=((1-low)*x[i]+1+low)*.5L;
            const long double value=2/(half*std::sqrt((1+y)*.5L));
            for(int j=0;j<half;j++) coef[j]+=value*std::cos(j*angle[i]);
        }
        coef[0]*=.5L;
        std::vector<double> result(half);
        for(int i=0;i<half;i++) {
            const long double z=(2*x[i]-1-low)/(1-low);
            long double b=0.,c=0.;
            for(int j=half-1;j>0;j--) {
                const auto t=coef[j]+2*z*b-c;
                c=b;b=t;
            }
            const auto v=(coef[0]+z*b-c)*std::cos(angle[i]*.5L)/half;
            for(int j=0;j<half;j++) result[j]+=double(v*std::cos((j+.5L)*angle[i]));
        }
        return result;
    }
    // A posteriori bound for these actual coefficients. Low frequencies
    // use Cauchy-Schwarz, then the explicit tail until n and a geometric
    // majorant beyond n. The minimizing frequency is just a bound split.
    static double error(int n,double radius,const std::vector<double>& w) {
        const double t=std::acosh(n/radius);
        double norm=0.;
        for(double v:w) norm+=2*std::abs(v);
        double tail=2*(1+norm)*std::exp(radius*std::sinh(t)-n*t)/(-std::expm1(-t));
        double square=0.;
        std::vector<double> low(n+1),upper(n+1);
        for(int m=0;m<=n;m++) {
            double gap=1.;
            for(size_t j=0;j<w.size();j++) gap-=2*w[j]*std::cos((pi*m/n)*(j+.5));
            square+=(m?2:1)*gap*gap;
            low[m]=std::sqrt(square);
            const double k=std::max(radius,m-1.);
            const double v=std::acosh(k/radius);
            upper[m]=2*std::abs(gap)*std::exp(radius*std::sinh(v)-k*v);
        }
        double best=1.;
        for(int m=n;m>=0;m--) {
            best=std::min(best,low[m]+tail);
            tail+=upper[m];
        }
        return best;
    }
    PolarStencil()=default;
    PolarStencil(int n,double radius):intervals(n) {
        if(!(radius>0 && std::isfinite(radius) && n>radius && n%2==0))
            throw std::invalid_argument("polar compression needs even, sufficiently dense beta intervals");
        const int cut=int(std::ceil(radius+2.35*std::cbrt(radius)+1));
        if(cut<n) for(int half=3;half<=std::min(n/2,max_half);++half) {
            weights=design(n,cut,half);
            bound=error(n,radius,weights);
            if(std::isfinite(bound) && bound<=limit) return;
        }
        throw std::invalid_argument("insufficient polar bandwidth; refine beta or disable polar compression");
    }
    int half() const {return int(weights.size());}
    // Below beta=0 use a rotation by pi and flip both polarizations.
    // Above pi/2 use reflection z -> -z, reversing only the polar vector.
    template<class F>
    void neighbors(int i,F visit) const {
        if(!(i>0 && i<intervals && i%2)) throw std::logic_error("expected a polar midpoint");
        for(int j=0;j<half();j++) for(int k:{i-(2*j+1),i+(2*j+1)}) {
            if(k<0) visit(-k,weights[j],-1);
            else if(k>intervals) visit(2*intervals-k,weights[j],1);
            else visit(k,weights[j],0);
        }
    }
};
} // namespace prism
