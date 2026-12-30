#pragma once
#include "patches.hpp"
#include <functional>
#include <memory>
#include "../surface/illumination.hpp"

namespace prism::facets {
struct QuadratureStats {
    size_t pairs=0,strips=0,samples=0,batches=0,temporary_bytes=0;
    double far=0.,prepare=0.,integrate=0.;
};
inline bool supported_patches(const Products& g) {
    if(g.split_smooth)return false;
    for(const auto& tri:g.triangles)
        if(tri.width>32 || tri.outer.n>128 || tri.longest*g.material.scale>128)return false;
    return true;
}
inline bool supported_on_device(const Products& g) {
    return g.points.size()<=65535 && supported_patches(g);
}
void pack_rows(const C*,unsigned char*,int,int*,void* stream=nullptr);
void unpack_rows(const unsigned char*,C*,int,void* stream=nullptr);
// One optional slot per --batch process. It holds either a resident
// operator or a bounded host-side initial guess. No solver handles
// survive between jobs. Compare input bytes before moving ownership.
namespace mfree { struct Prepared; struct SurfaceSeed; }
struct OperatorSlot {
    std::shared_ptr<mfree::Prepared> state;
    std::shared_ptr<mfree::SurfaceSeed> seed;
    std::vector<std::string> inputs;
};
struct KrylovOptions {
    OperatorSlot* slot=nullptr;
    bool retain=false,seed=false,save_seed=false,paired=false;
    bool compact_waves=false,tuned_waves=false,schur=false;
    int wave_leaf=16;
    bool near_orbits=false,correction_orbits=false;
    bool fft_grouped=false,fft_fast=false;
    int fft_batch=2,fft_width=12;
    double fft_step=1.18,fft_radius=14.;
    int restart=0,limit=0,recycle=0,check_period=1,block=0;
    int coarse=0,panels=0;
    bool mixed=false,refine=false;
    static constexpr double correction_rtol=1.e-4;
    double tolerance=0.;
    size_t budget=0,window=0,fft_reserve=0;
    std::vector<int> parent, regions;
};
// For pFFT the distance is already available in the CUDA kernel. Source j
// adds the complement of the smooth split. ~j removes the split on a near panel.
struct Correction {
    int code;
    static constexpr int radius=14;
};
struct KrylovStats {
    size_t ml_bytes=0,ml_direct=0;
    double ml_gap=-1.;
    bool ml_rejected=false,ml_slower=false,ml_timed_audit=false;
    double ml_probe=0.,direct_probe=0.;
    int probe_pairs=0,early_checks=0;
    int ml_applications=0,ml_levels=0;
    size_t fft_bytes=0,fft_pairs=0;
    int fft_applications=0,fft_fused=0;
    int iterations=0,applications=0,cycles=0,reused=0,estimated=0;
    double residual=0.,assembly=0.,apply=0.;
    size_t peak=0,storage=0,near=0,planar=0;
    size_t host=0,window=0,windows=0,uploaded=0;
    size_t regions=0,blocks=0,block_bytes=0,block_setup_bytes=0;
    double block_setup=0.;
    size_t coarse_sites=0,coarse_bytes=0,coarse_setup_bytes=0;
    double coarse_setup=0.;
    size_t panel_bytes=0,panel_tiles=0;
    int panel_calls=0;
    int correction_iterations=0,defect_rays=0;
    double defect_s=0.,defect_relative=0.,correction_s=0.,correction_relative=0.;
    bool fast=false,operator_reused=false;
    int paired_products=0;
    size_t paired_bytes=0;
    int initial_products=0,initial_rejected=0;
    double interpolate_s=0.;
};
// The sampled path keeps one polarization pair in host memory. Once the
// Arnoldi basis has been freed, the observer consumes that pair immediately.
struct KrylovRay {
    std::function<void(int)> incident;
    // Form the independent physical defect, then combine the two solutions
    // in FP64 on the host. Operates one pair of polarizations at a time.
    std::function<double(int,C*)> defect;
    std::function<void(int,C*)> combine;
    std::function<size_t(int)> observe;
};
KrylovStats krylov_solve(const Products&,C*,const KrylovOptions&,void*,void*,QuadratureStats&,int rays,
                         const KrylovRay* stream=nullptr);

inline bool supported_on_device(const Geometry& g) {
    return g.points.size()<=65535;
}
// All sources and a target interval in compact column-major storage.
QuadratureStats build_device_rows(const Products& g,void* a,int first,int count);
// 'a' points to one device-resident system matrix, ready for cuSOLVER on return.
QuadratureStats build_on_device(const Products& g,void* a,bool fp64);
QuadratureStats build_on_device(const Geometry& g,void* a,bool fp64);
void dense_waves(WaveView view,int q,const Mode* modes,void* rhs,void* adjoint,bool fp64);
} // namespace prism::facets
