// A row of product weights is common to all 24 orbit images. Group
// targets by their corrected source panel. In (J,iK) coordinates each
// real quadrature correction is a REAL matrix acting on 96 columns
// (24 images x 2 polarizations x real/imaginary parts). On one plane
// only the dyadic term survives, so one 2x2 matrix handles 192 columns.
#pragma once
template<int dim>
__global__ void panel_matrix(const FaceRow* faces,const int* ids,const float* w,
                             float* a,int pitch) {
    const int row=blockIdx.x;
    const auto& face=faces[ids[row]];
    const auto& image=face.image;
    for(int j=threadIdx.x;j<face.count;j+=blockDim.x) {
        const float* t=w+image.off+size_t(j)*image.stride;
        for(int u=0;u<2;u++)for(int v=0;v<2;v++) {
            float* dst=a+size_t(dim*row+u)*pitch+dim*j+v;
            if constexpr(dim==2) {
                *dst= float(image.axes.a[u])*t[v]+float(image.axes.b[u])*t[v+1];
            } else {
                int k=2*u+v;
                *dst=-t[k];
                dst[2+2*pitch]=-t[k+4];
                dst[2]=dst[2*pitch]=-t[k+8];
            }
        }
    }
}

template<int dim,bool scatter>
__global__ void map_panel(int n,int length,const int* lookup,int shift,float sy,
                          const F* currents,F* response,float* x) {
    const int j=threadIdx.x+blockIdx.x*blockDim.x;
    if(j>=length)return;
    const int q=blockIdx.y/2,p=blockIdx.y%2;
    const int loc=scatter?lookup[j]+q*(n/24):lookup[q*n+shift+j];
    const int addr=4*(loc+p*n);
    const int start=int(blockIdx.y)*2*length*dim+j*dim;
    #pragma unroll
    for(int v=0;v<4;v++) {
        const int c=start+(dim==2 && v>=2?96*length*dim:0)+v%dim;
        if constexpr(!scatter) {
            const int k=dim==2?(v^2):v;
            F z=currents[addr+k]*(signature(q,k)*(k%2?sy:1.f));
            if constexpr(dim==2)z=z.times_i()*(k>=2?-1.f:1.f);
            else if(k>=2)z=z.times_i();
            x[c]=z.x;x[c+dim*length]=z.y;
        } else {
            F z{x[c],x[c+dim*length]};
            if(dim==4 && v>=2)z=z.times_i()*(-1.f);
            response[addr+v]=response[addr+v]+z*signature(q,v);
        }
    }
}

// The compact representation is an inexact matvec only. The original FP32
// matrix stays in host memory for every direct residual, including the last.
// The power-of-two scale is per slab so the largest normal maps to [2^14,2^15).
template<bool encode>
__global__ void panel_convert(float* full,__half* small,int n,float scale) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) {
        if constexpr(encode)small[i]=__float2half_rn(full[i]*scale);
        else full[i]=__half2float(small[i])*scale;
    }
}

struct PanelProduct {
    struct Batch {
        int dim,source,target,first,shift;
        size_t offset;
        float sign;
        bool first_slab;
        float scale=1.f;
        size_t length() const { return size_t(dim)*dim*source*target; }
    };
    DeviceBuffer<float> matrix,x,y;
    DeviceBuffer<int> ids,targets;
    std::vector<Batch> blocks;
    DeviceBuffer<__half> compact,packed_x;
    std::unique_ptr<float[]> exact_matrix;
    size_t bytes=0,entries=0;
    int mode;
    bool compressed()const{return mode>=3;}
    float xscale=1.f;
    cublasHandle_t blas;
    PanelProduct(const std::vector<FaceRow>& pairs,const std::vector<int>& rows,
                 const Shape& s,cublasHandle_t handle,int option,size_t budget):mode(option),blas(handle) {
        std::map<std::pair<int,int>,std::vector<std::pair<int,int>>> group;
        for(int i=0;i<s.n;i++)
            for(int j=rows[i];j<rows[i+1];j++) {
                const auto& p=pairs[j];
                group[{p.offset,p.image.stride}].emplace_back(i,j);
            }
        size_t largest=0,mx=0,my=0;
        std::vector<int> order,indices;
        for(const auto& item:group) {
            const auto& t=item.second;
            const auto& f=pairs[t.front().second];
            const int dim=f.image.stride==3?2:4;
            const size_t row=size_t(dim)*dim*f.count;
            if(f.count>INT_MAX/384 || t.size()>INT_MAX/384)
                throw std::runtime_error("native panel index exceeds the 32-bit limit");
            const size_t step=compressed() ? std::max<size_t>(1,(16ULL<<20)/row) : t.size();
            for(size_t i=0;i<t.size();i+=step) {
                const int count=int(std::min(step,t.size()-i));
                blocks.push_back({dim,f.count,count,int(order.size()+i),f.offset,entries,f.sign,i==0});
                entries+=row*count;
                largest=std::max(largest,row*count);
            }
            mx=std::max(mx,size_t(384)*f.count);
            my=std::max(my,size_t(384)*t.size());
            for(auto p:t) {
                indices.push_back(p.first);
                order.push_back(p.second);
            }
        }
        const size_t workspace=compressed() ? largest : entries;
        bytes=sizeof(float)*(workspace+mx+my)+2*order.size()*sizeof(int);
        if(mode==4)bytes+=mx*sizeof(__half);
        if(bytes>budget)throw std::runtime_error("insufficient memory for the grouped panel corrections");
        ids.put(order.data(),order.size());targets.put(indices.data(),indices.size());
        matrix.reserve(workspace);x.reserve(mx);y.reserve(my);
        if(mode==4)packed_x.reserve(mx);
        if(compressed())exact_matrix.reset(new float[entries]);
        for(const auto& b:blocks) {
            float* dst=matrix.ptr+(compressed()?0:b.offset);
            if(b.dim==2)
                panel_matrix<2><<<b.target,256>>>(s.panels,ids.ptr+b.first,s.real,dst,2*b.source);
            else
                panel_matrix<4><<<b.target,256>>>(s.panels,ids.ptr+b.first,s.real,dst,4*b.source);
            if(compressed())matrix.get(exact_matrix.get()+b.offset,b.length());
        }
        checked(cudaDeviceSynchronize(),"transpose product corrections");
    }
    float encode(DeviceBuffer<float>& src,__half* dst,int len) {
        int idx=0;
        checked(cublasIsamax(blas,len,src.ptr,1,&idx),"maximum panel coefficient");
        if(idx<=0 || idx>len)throw std::runtime_error("invalid maximum panel index");
        float z;
        src.get(&z,1,idx-1);
        const float m=std::abs(z);
        if(!std::isfinite(m))throw std::runtime_error("nonfinite panel coefficient");
        int power=m>0.f?std::clamp(14-std::ilogb(m),-120,120):0;
        panel_convert<true><<<(len+255)/256,256>>>(src.ptr,dst,len,std::ldexp(1.f,power));
        checked(cudaGetLastError(),"pack panel array");
        return std::ldexp(1.f,-power);
    }
    // Call only after releasing the original product weights. Thus two
    // complete matrix representations never coexist on the GPU.
    void compress(size_t room) {
        if(!compressed())return;
        const size_t extra=entries*sizeof(__half);
        if(extra>room)throw std::runtime_error("insufficient memory for compact panel corrections");
        compact.reserve(entries);
        for(auto& b:blocks) {
            const int len=int(b.length());
            matrix.put(exact_matrix.get()+b.offset,len);
            b.scale=encode(matrix,compact.ptr+b.offset,len);
        }
        checked(cudaDeviceSynchronize(),"compact panel corrections");
        bytes+=extra;
    }
    template<int dim>
    void multiply(const Batch& b,const Shape& s,const F* input,F* output,bool exact) {
        const float one=1.f,zero=0.f;
        constexpr int sets=384/dim;
        const int m=b.target*dim,k=b.source*dim;
        // All slabs from a source panel use the same transformed currents.
        if(b.first_slab) {
            map_panel<dim,false><<<dim3((b.source+127)/128,48),128>>>(s.nsrc,b.source,s.source,
                                b.shift,b.sign,input,nullptr,x.ptr);
            if(mode==4 && !exact)xscale=encode(x,packed_x.ptr,sets*k);
        }
        const float gain=xscale*b.scale;
        if(mode==4 && !exact && std::isnormal(gain)) {
            checked(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,sets,k,&gain,
                    compact.ptr+b.offset,CUDA_R_16F,k,packed_x.ptr,CUDA_R_16F,k,&zero,y.ptr,CUDA_R_32F,m,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"compressed panel GEMM");
        } else {
            const auto compute=(!exact && mode==2)?CUBLAS_COMPUTE_32F_FAST_TF32:CUBLAS_COMPUTE_32F;
            const int len=int(b.length());
            if(compressed() && exact)matrix.put(exact_matrix.get()+b.offset,len);
            else if(compressed()) {
                panel_convert<false><<<(len+255)/256,256>>>(matrix.ptr,compact.ptr+b.offset,len,b.scale);
                checked(cudaGetLastError(),"expand panel corrections");
            }
            checked(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,m,sets,k,&one,
                        matrix.ptr+(compressed()?0:b.offset),CUDA_R_32F,k,x.ptr,CUDA_R_32F,k,&zero,y.ptr,CUDA_R_32F,m,
                        compute,CUBLAS_GEMM_DEFAULT),"native panel GEMM");
        }
        map_panel<dim,true><<<dim3((b.target+127)/128,48),128>>>(s.nsrc,b.target,targets.ptr+b.first,
                            0,1.f,nullptr,output,y.ptr);
    }
    void apply(const Shape& s,const F* input,F* output,bool exact) {
        for(const auto& b:blocks) {
            if(b.dim==2)multiply<2>(b,s,input,output,exact);
            else multiply<4>(b,s,input,output,exact);
        }
    }
};
