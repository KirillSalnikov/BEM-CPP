#pragma once
#include "tmatrix_symmetry_warm_start.h"

namespace bem_tmatrix {
struct NearWarmResult {
    double predicted_residual=-1,seconds=0;
    int updates=0;
};

// Minimize the predicted residual. Only the calling solver's original FP64
// action can accept a current. Reuse scratch space across the short GCR steps.
inline void refine_warm_residual(Vector& y, Vector& residual, double bn, double tolerance,
    int max_updates, const bem_streaming::Action& inverse, const bem_streaming::Action& mixed,
    bool orthogonalize_previous, Vector& step, Vector& product, Vector& previous_step,
    Vector& previous_image, NearWarmResult& result) {
    const int n=int(y.size());
    double relative=bem_streaming::norm(residual.data(),n)/bn;
    result.predicted_residual=std::isfinite(relative)?relative:-1.;
    // Reuse the two assembly buffers to hold the previous GCR direction
    // and its image after the near-field prediction is assembled.
    double previous_length=0.;
    for(int k=0;k<max_updates && std::isfinite(relative) && relative>tolerance;++k) {
        inverse(residual.data(),step.data());
        mixed(step.data(),product.data());
        if(orthogonalize_previous && previous_length>0.) {
            const Complex beta=(bem_streaming::dot(previous_image.data(),product.data(),n)/previous_length)/previous_length;
            for(int i=0;i<n;++i) {
                step[i]-=beta*previous_step[i];
                product[i]-=beta*previous_image[i];
            }
        }
        const double length=bem_streaming::norm(product.data(),n);
        if(!(length>0) || !std::isfinite(length))break;
        const Complex alpha=(bem_streaming::dot(product.data(),residual.data(),n)/length)/length;
        for(int i=0;i<n;++i)residual[i]-=alpha*product[i];
        const double next=bem_streaming::norm(residual.data(),n)/bn;
        if(!(next<relative))break;
        for(int i=0;i<n;++i)y[i]+=alpha*step[i];
        if(orthogonalize_previous) {
            previous_step.swap(step);
            previous_image.swap(product);
            previous_length=length;
        }
        ++result.updates;relative=next;
    }
}

// Evaluate the fitted current with the native intermediate FMM. The cheap
// FFT acts only on small corrections, where its model error is attenuated.
inline NearWarmResult refine_native_warm_start(const Vector& b,Vector& y,double tolerance,
    int max_updates,const bem_streaming::Action& native,const bem_streaming::Action& inverse,
    const bem_streaming::Action& mixed) {
    if(b.empty() || b.size()!=y.size() || max_updates<1 || !(tolerance>0.) || !std::isfinite(tolerance))
        throw std::invalid_argument("invalid native warm-start inputs");
    const auto before=std::chrono::steady_clock::now();
    const int n=int(b.size());
    NearWarmResult result;
    const double bn=bem_streaming::norm(b.data(),n);
    if(bn==0)return result;
    Vector residual(n);
    native(y.data(),residual.data());
    for(int i=0;i<n;++i)residual[i]=b[i]-residual[i];
    Vector step(n),product(n),previous_step(n),previous_image(n);
    refine_warm_residual(y,residual,bn,tolerance,max_updates,inverse,mixed,true,
                         step,product,previous_step,previous_image,result);
    result.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
    return result;
}

// Use the last verified image Ax from the first solve. Transport its far
// part using the fitted equation map S and recompute the near part N on the
// second current. b2 - S(Ax - Nx) - Ny is only a predictor: the caller must
// still verify b2 - Ay with the original full operator even if no update ran.
inline NearWarmResult refine_near_warm_start(const D6hOrbit& group,const WarmStartResult& fit,
    const Vector& x,Vector image,const Vector& b,Vector& y,double tolerance,int max_updates,
    const bem_streaming::Action& add_near,const bem_streaming::Action& inverse,
    const bem_streaming::Action& mixed, bool orthogonalize_previous=false) {
    const auto before=std::chrono::steady_clock::now();
    const int n=group.size();
    if(!fit.fitted || int(image.size())!=n || int(x.size())!=n || int(b.size())!=n ||
       int(y.size())!=n || tolerance<=0 || !std::isfinite(tolerance) || max_updates<1)
        throw std::invalid_argument("invalid near warm-start inputs");
    NearWarmResult result;
    const double bn=bem_streaming::norm(b.data(),n);
    if(bn==0)return result;
    Vector near(n),residual,step,product;
    add_near(x.data(),near.data());
    for(int i=0;i<n;++i)image[i]-=near[i];
    apply_fitted_orbit(group,image,fit.coefficients,true,residual,step,product);
    std::fill(near.begin(),near.end(),Complex(0));
    add_near(y.data(),near.data());
    for(int i=0;i<n;++i)residual[i]=b[i]-residual[i]-near[i];
    refine_warm_residual(y,residual,bn,tolerance,max_updates,inverse,mixed,orthogonalize_previous,
                         step,product,near,image,result);
    result.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
    return result;
}
}
