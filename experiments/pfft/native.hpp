#pragma once
#include "gpu.hpp"
#include <cstdint>
#include <memory>
#include "../../facets/device.hpp"
namespace prism::facets {
struct NativeGrid {
    std::unique_ptr<DeviceFFT> fft;
    // A row has at most one entry per source, but the prefix over all
    // targets can exceed 2^31 even when the FFT grid uses 32-bit indices.
    using Offset = std::uint64_t;
    std::vector<Offset> offsets;
    std::vector<Correction> pairs;
    NativeGrid(const Products&,size_t budget,const unsigned char* active=nullptr);
};
}
