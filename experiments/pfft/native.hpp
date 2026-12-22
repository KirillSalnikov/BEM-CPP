#pragma once
#include "gpu.hpp"
#include <memory>
#include "../../facets/device.hpp"
namespace prism::facets {
struct NativeGrid {
    std::unique_ptr<DeviceFFT> fft;
    std::vector<int> offsets;
    std::vector<Correction> pairs;
    NativeGrid(const Products&,size_t budget);
};
}
