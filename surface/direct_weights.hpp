#pragma once
#include "cuda.hpp"
#include "product.hpp"

namespace prism {
// Direct plane waves use the same near-field quadrature and ordering as T.
// Resident weights can be produced directly into the final device buffer.
template<class T>
void direct_weights(CudaSolver<T>& device,Near& tables,double near,int margin,
                    bool paired,bool accelerated,bool tile=false) {
    if(accelerated) {
        for(const auto& panel:tables.mesh.patches)
            if(panel.max_u>128 || panel.v.n>512)
                throw std::invalid_argument("GPU quadrature needs <=128 x 512 nodes per patch");
        void* output=nullptr;
        if(!tile) {
            const size_t count=tables.estimate(near)/sizeof(double);
            if(paired) { device.reduced.reserve(count); output=device.reduced.ptr; }
            else { device.weights.reserve(count); output=device.weights.ptr; }
        }
        device_product(tables,near,margin,paired,device.ctx.blas,output);
    } else tables.prepare(near,margin,paired);
    if(!tile) {
        device.upload(tables,0,-1,accelerated);
        tables.rows.clear();
    }
}
} // namespace prism
