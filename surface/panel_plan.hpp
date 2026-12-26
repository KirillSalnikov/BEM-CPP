#pragma once
#include "geometry.hpp"

namespace prism::directions::panel {
constexpr int panels=24, channels=8, lut_width=32768;
constexpr double h=pi*.5; // source spacing in 1/k0, oversampling 2 in frequency
inline int smooth(double span,int support) {
    // At most a quarter period from zero in both domains, including the
    // support of the spreading window at each end of the source interval.
    if(!(span>=0.) || span>5.e6) throw std::invalid_argument("invalid panel span");
    int n=int(std::ceil(2*span/h))+2*support+2;
    for(n+=(n&1);;n+=2) {
        int k=n;
        for(int p:{2,3,5}) while(k%p==0) k/=p;
        if(k==1) return n;
    }
}
// The solve and the detector run successively. Bound the latter on the
// physical extents of the half side and cap rather than the innermost and
// outermost quadrature points. Reserve an extra mesh for cuFFT workspace;
// the actual workspace depends on both the transform and the CUDA version.
inline size_t estimate(const Mesh& mesh,size_t theta,size_t rolls,bool fast) {
    const int support=fast?8:10;
    const size_t nx=smooth(mesh.radius,support);
    const size_t ny=smooth(std::max(.5*mesh.h,2*mesh.patches[1].half),support);
    const size_t area=nx*ny;
    if(area>5000000) throw std::runtime_error("panel grid too large");
    const size_t grid=area*panels*channels*(fast?sizeof(C):sizeof(Z));
    const size_t map=(2*area+1)*sizeof(int)+size_t(mesh.n)*2*support*support*16
                    +(lut_width+2)*sizeof(double)+panels*3*sizeof(V);
    const size_t detector=(panels+1)*theta*rolls*4*sizeof(Z);
    const size_t angles=(theta+rolls+(fast?48*theta:0))*sizeof(double);
    return 2*grid+map+detector+angles+size_t(mesh.n)*192*sizeof(C)+(256ULL<<20);
}
} // namespace prism::directions::panel
