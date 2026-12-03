#pragma once
#include "prism_symmetry_sectors.h"
#include "streaming_sector_gmres.h"

namespace bem_tmatrix {
// Lift the learned sector inverse to physical currents. The recycled U vectors
// live before the fixed right preconditioner; the complement still needs it.
inline void recycled_warm_direction(const PrismSymmetrySectors& sectors,
        bem_streaming::SectorRecycleSpace& recycle,const bem_streaming::Action& inverse,
        const Complex* residual,Complex* step) {
    Vector remaining(sectors.size()),coordinates(sectors.size()),physical(sectors.size());
    sectors.encode(residual,remaining.data(),true);
    #pragma omp parallel for schedule(static)
    for(int s=0;s<12;++s){
        const int lo=sectors.offsets[s];
        recycle.sector(s).correct(coordinates.data()+lo,remaining.data()+lo);
    }
    for(int i=0;i<sectors.size();++i)coordinates[i]+=remaining[i];
    sectors.decode(coordinates.data(),physical.data(),true);
    inverse(physical.data(),step);
}

// Fit the two physical RHSs in the unitary C6 x reflection basis that the
// preconditioner already owns. Each populated sector needs one scalar gain.
inline WarmStartResult sector_symmetry_guess(const PrismSymmetrySectors& sectors,
        const Vector& first_rhs,const Vector& first_current,const Vector& second_rhs,Vector& guess) {
    const auto begin=std::chrono::steady_clock::now();
    const int n=sectors.size();
    if(!n || first_rhs.size()!=size_t(n) || second_rhs.size()!=size_t(n) || first_current.size()!=size_t(n))
        throw std::invalid_argument("sector warm-start dimensions");
    WarmStartResult result;
    guess.assign(n,0.);
    Vector a(n),b(n);
    sectors.encode(first_rhs.data(),a.data(),true);
    sectors.encode(second_rhs.data(),b.data(),true);
    const double n1=bem_streaming::norm(a.data(),n),n2=bem_streaming::norm(b.data(),n);
    if(n1==0 || n2==0 || !std::isfinite(n1) || !std::isfinite(n2))return result;
    std::array<Complex,12> gain{};
    std::array<double,12> errors{};
    int rank=0;
#pragma omp parallel for schedule(static) reduction(+:rank)
    for(int s=0;s<12;++s){
        const int lo=sectors.offsets[s],hi=sectors.offsets[s+1];
        double energy=0.;Complex cross=0.;
        for(int i=lo;i<hi;++i){energy+=std::norm(a[i]);cross+=std::conj(a[i])*b[i];}
        if(std::sqrt(energy)>1e-8*n1){gain[s]=cross/energy;++rank;}
        for(int i=lo;i<hi;++i)errors[s]+=std::norm(b[i]-gain[s]*a[i]);
    }
    result.relative_rhs_error=std::sqrt(std::accumulate(errors.begin(),errors.end(),0.))/n2;
    result.rank=rank;
    // Recover coefficients for the existing physical near-defect predictor.
    const double unit=2.*std::acos(-1.)/6.;
    for(int g=0;g<12;++g){
        for(int s=0;s<12;++s){
            const double mirror=(s>=6 && g>=6)?-1.:1.;
            result.coefficients[g]+=mirror*gain[s]*std::polar(1.,-unit*(g%6)*(s%6))/12.;
        }
        result.amplification+=std::abs(result.coefficients[g])*n1/n2;
    }
    result.fitted=result.relative_rhs_error<1e-7 && result.amplification<32.;
    if(result.fitted){
        sectors.encode(first_current.data(),a.data(),false);
#pragma omp parallel for schedule(static)
        for(int s=0;s<12;++s)
            for(int i=sectors.offsets[s];i<sectors.offsets[s+1];++i)a[i]*=gain[s];
        sectors.decode(a.data(),guess.data(),false);
    }
    result.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    return result;
}
}
