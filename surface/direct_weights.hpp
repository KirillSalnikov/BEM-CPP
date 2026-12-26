#pragma once
#include "cuda.hpp"
#include "product.hpp"

namespace prism {
// Compact product weights go directly from a bounded target band to the
// source ordering needed by the LU. No full-size host or device copy.
template<class T>
ProductInfo paged_weights(CudaSolver<T>& device,Near& tables,double reach,int margin,
                          int divisions,Staging& storage) {
    ProductInfo total;
    tables.reduced=true;
    const int n=tables.mesh.n;
    std::vector<size_t> costs(n);
    for(int i=0;i<n;++i) for(auto& image:tables.rows[i]) {
        const auto& patch=tables.mesh.patches[image.kind];
        image.weights.stride=image.correction_size(patch,reach);
        if(image.weights.stride==3) image.pos.z=0.;
        costs[i]+=sizeof(float)*patch.full*image.weights.stride;
    }
    auto panels=std::make_unique<SourceGroups>(tables,divisions,&storage);
    if(storage.used+storage.disk!=tables.estimate(reach)/2)
        throw std::runtime_error("wrong number of paged quadrature weights");
    for(int first=0;first<n;) {
        int last=first+1;
        size_t bytes=costs[first];
        while(last<n && bytes+costs[last]<=(128ULL<<20)) bytes+=costs[last++];
        const auto batch=device_product(tables,reach,margin,true,device.ctx.blas,nullptr,first,last);
        total.images+=batch.images; total.rows+=batch.rows; total.samples+=batch.samples;
        total.batches+=batch.batches; total.upload+=batch.upload; total.download+=batch.download;
        total.plan+=batch.plan; total.integrate+=batch.integrate; total.finish+=batch.finish;
        total.peak=std::max(total.peak,batch.peak);
        device.record_peak(batch.peak);
        for(auto& g:panels->groups) g.save_band(tables,first,last,panels->io);
        for(int i=first;i<last;++i) std::vector<Image>().swap(tables.rows[i]);
        first=last;
    }
    tables.rows.clear();
    device.groups=std::move(panels);
    return total;
}

// Direct plane waves use the same near-field quadrature and ordering as T.
// Resident weights can be produced directly into the final device buffer.
template<class T>
void direct_weights(CudaSolver<T>& device,Near& tables,double near,int margin,
                    bool paired,bool accelerated,bool tile=false) {
    if(accelerated) {
        for(const auto& panel:tables.mesh.patches) check_product_size(panel);
        void* output=nullptr;
        if(!tile) {
            const size_t count=tables.estimate(near)/sizeof(double);
            if(paired) { device.reduced.reserve(count); output=device.reduced.ptr; }
            else { device.weights.reserve(count); output=device.weights.ptr; }
        }
        const auto stats=device_product(tables,near,margin,paired,device.ctx.blas,output);
        device.record_peak(stats.peak);
    } else tables.prepare(near,margin,paired);
    if(!tile) {
        device.upload(tables,0,-1,accelerated);
        tables.rows.clear();
    }
}
} // namespace prism
