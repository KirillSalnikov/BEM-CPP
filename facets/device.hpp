#pragma once
#include "patches.hpp"
#include "../surface/illumination.hpp"

namespace prism::facets {
struct QuadratureStats {
    size_t pairs=0,strips=0,samples=0,batches=0,temporary_bytes=0;
    double far=0.,prepare=0.,integrate=0.;
};
inline bool supported_on_device(const Products& g) {
    if(g.points.size()>65535 || g.split_smooth)return false;
    for(const auto& tri:g.triangles)
        if(tri.width>32 || tri.outer.n>128 || tri.longest*g.material.scale>128)return false;
    return true;
}
inline bool supported_on_device(const Geometry& g) {
    return g.points.size()<=65535;
}
// 'a' points to one device-resident system matrix, ready for cuSOLVER on return.
QuadratureStats build_on_device(const Products& g,void* a,bool fp64);
QuadratureStats build_on_device(const Geometry& g,void* a,bool fp64);
void dense_waves(WaveView view,int q,const Mode* modes,void* rhs,void* adjoint,bool fp64);
} // namespace prism::facets
