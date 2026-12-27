#pragma once
#include "flat.hpp"
#include <cublas_v2.h>

namespace prism {
// Diagnostics for target-dependent quadrature, separate from the final
// system assembly. 'samples' counts horizontal integrand evaluations.
struct ProductInfo {
    size_t images=0,rows=0,samples=0,batches=0,peak=0,upload=0,download=0;
    double plan=0.,integrate=0.,finish=0.;
};
// With a non-null device destination, write into the final resident
// buffer at the offsets of the corresponding PackedGeometry. Otherwise
// return individual weights in the standard host representation.
ProductInfo device_product(Near&,double reach,int margin,bool reduced,cublasHandle_t,
                           void* destination=nullptr,int first=0,int last=-1,bool mixed=false);
} // namespace prism
