#ifndef BEM_PRISM_ORBIT_ROWS_GPU_H
#define BEM_PRISM_ORBIT_ROWS_GPU_H
#include <memory>
#include <vector>
#include <complex>
class PrismOrbitInverse;
class PrismCirculantInverse;
// Single GPU owner, one application at a time. This is the approximate
// right preconditioner for Krylov directions. It reads the 16-bit halo
// rows exactly, accumulates in FP32, then combines images and the FP64
// circulant contribution in FP64. The caller retains the original inverse
// for final currents and every evaluation of the strict residual.
class PrismOrbitRowsGPU {
public:
    using Z=std::complex<double>;
    PrismOrbitRowsGPU();
    ~PrismOrbitRowsGPU();
    PrismOrbitRowsGPU(const PrismOrbitRowsGPU&)=delete;
    PrismOrbitRowsGPU& operator=(const PrismOrbitRowsGPU&)=delete;
    void build(const PrismOrbitInverse&,const std::vector<double>& coverage,
               const std::vector<int>& image,const std::vector<int>& sign,
               double blend,PrismCirculantInverse* fft);
    void apply(const Z* rhs,Z* result);
    size_t bytes() const;
private:
    struct State;
    std::unique_ptr<State> p;
};
#endif
