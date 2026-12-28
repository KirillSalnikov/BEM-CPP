#pragma once
#include "gpu.hpp"
#include <cstdint>
#include <memory>
#include <functional>
#include "../../facets/device.hpp"
namespace prism::facets {
struct NativeGrid {
    std::unique_ptr<DeviceFFT> fft;
    // A row has at most one entry per source, but the prefix over all
    // targets can exceed 2^31 even when the FFT grid uses 32-bit indices.
    using Offset = std::uint64_t;
    std::vector<Offset> offsets;
    std::vector<Correction> pairs;
    // Prepare the spectrum on the host. Upload after the peak quadrature
    // workspace has been released, with the remaining GPU memory budget.
    using Upload = std::function<std::unique_ptr<DeviceFFT>(size_t)>;
    static Upload prepare(const std::vector<Point>&,Z index,double spacing,size_t budget,
                          double radius,int width,double band,int threads,bool fast,int batch=2);
    NativeGrid(const Products&,size_t budget,const unsigned char* active,const KrylovOptions&);
};
}
