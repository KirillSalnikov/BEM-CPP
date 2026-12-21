#include "prism_orbit_rows_gpu.h"
#include "prism_orbit_inverse.h"
#include "prism_circulant_inverse.h"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <stdexcept>
#include <string>
namespace {
void require(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
void check(cudaError_t v,const char* s){if(v!=cudaSuccess)throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(v));}
void check(cublasStatus_t v,const char* s){if(v!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(s)+": cuBLAS "+std::to_string(int(v)));}
template<class T> struct Dev {
    T* data=nullptr; size_t length=0;
    Dev()=default;
    Dev(const Dev&)=delete;Dev&operator=(const Dev&)=delete;
    ~Dev(){if(data)cudaFree(data);}
    void allocate(size_t n,size_t& memory){
        if(!n)return;
        check(cudaMalloc((void**)&data,sizeof(T)*n),"allocate orbit array");
        length=n;memory+=sizeof(T)*n;
    }
    void upload(const T* cpu,size_t n,size_t off=0){
        require(n<=length && off<=length-n,"orbit upload range");
        check(cudaMemcpy(data+off,cpu,sizeof(T)*n,cudaMemcpyHostToDevice),"upload orbit array");
    }
};
__global__ void unpack_rows(int n,const short2* __restrict__ packed,float2* __restrict__ expanded){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n){short2 s=packed[i];expanded[i]=make_float2(float(s.x),float(s.y));}
}
// Map the original and reflected right sides to 24 signed orbit images.
// Codes are one-based so zero can pad a short final block.
__global__ void gather_inputs(int count,const int* __restrict__ permutation,
        const int* __restrict__ reflection,const double2* __restrict__ rhs,float2* __restrict__ x){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    const int k=permutation[i], base=i+(i/12)*12;
    if(!k){x[base]=x[base+12]=make_float2(0,0);return;}
    const int c=abs(k)-1,s=k>0?1:-1;
    const int j=reflection[c],t=j>0?-s:s;
    const double2 a=rhs[c],b=rhs[abs(j)-1];
    x[base]=make_float2(float(a.x)*s,float(a.y)*s);
    x[base+12]=make_float2(float(b.x)*t,float(b.y)*t);
}
__device__ double2 collect(int i,int offset,const int* offsets,const int* index,const float2* y,double weight){
    double a=0,b=0;
    for(int k=offsets[i];k<offsets[i+1];k++){
        const int id=index[k];
        const float2 val=y[abs(id)-1+offset];const double s=id>0?1.:-1.;
        a+=s*double(val.x);b+=s*double(val.y);
    }
    return make_double2(weight*a,weight*b);
}
// Group repeated images at stabilizers without unordered floating-point atomics.
__global__ void scatter_sum(int n,const int* offsets,const int* index,const int* reflection,const double* weight,
       const float2* y,const double2* fft,double blend,double2* result){
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const int id=reflection[i],j=abs(id)-1;
    double2 a=collect(i,0,offsets,index,y,weight[i]);
    double2 b=collect(j,12,offsets,index,y,id>0?weight[j]:-weight[j]);
    double2 c=fft?fft[i]:make_double2(0.,0.);
    result[i]=make_double2(a.x+b.x+blend*c.x,a.y+b.y+blend*c.y);
}
}
struct PrismOrbitRowsGPU::State {
    // m is the largest core, d includes the halo. Only the last seed
    // block can be short. Its absent entries are explicitly zero-padded.
    int m=0,d=0,blocks=0,n=0,chunk=0;
    bool full=false;
    size_t memory=0;
    double blend=0;
    cublasHandle_t handle=nullptr;
    PrismCirculantInverse* fft=nullptr;
    Dev<int> permutation,reflection,offsets,index;
    Dev<double> weight;
    Dev<short2> packed;
    Dev<float2> values,input,output;
    Dev<double2> rhs,result,fft_result;
    ~State(){if(handle)cublasDestroy(handle);}
};
PrismOrbitRowsGPU::PrismOrbitRowsGPU()=default;
PrismOrbitRowsGPU::~PrismOrbitRowsGPU()=default;
size_t PrismOrbitRowsGPU::bytes() const {return p?p->memory:0;}
void PrismOrbitRowsGPU::build(const PrismOrbitInverse& inverse,const std::vector<double>& coverage,
        const std::vector<int>& image,const std::vector<int>& sign,double blend,PrismCirculantInverse* fft) {
    require(!p,"orbit already initialized");
    auto st=std::unique_ptr<State>(new State());State& s=*st;
    require(image.size()==sign.size() && image.size()==coverage.size() && image.size()<INT_MAX && !image.empty(),"vertical size");
    require(std::isfinite(blend)&&blend>=0.&&blend<=1.,"orbit blend");
    s.n=int(image.size());s.blend=blend;s.fft=fft;
    check(cublasCreate(&s.handle),"orbit cublasCreate");
    check(cublasSetStream(s.handle,cudaStreamPerThread),"orbit set stream");
#if CUDART_VERSION >= 11000
    check(cublasSetMathMode(s.handle,CUBLAS_PEDANTIC_MATH),"orbit use IEEE FP32");
#endif
    std::vector<int> mirror(s.n),offsets(s.n+1);
    std::vector<double> factor(s.n);
    for(int j=0;j<s.n;j++){
        require(image[j]>=0 && image[j]<s.n && !mirror[image[j]] && std::abs(sign[j])==1,"vertical permutation");
        mirror[image[j]]=sign[j]*(j+1);
    }
    inverse.visit_short_rows([&](const std::vector<int>& map,const std::vector<int8_t>& signs,
              const std::vector<std::array<int16_t,2>>& rows,const std::vector<double>& scales,const std::vector<double>& weights){
        const int m=int(weights.size()),d=int(map.size()/12);
        require(d>=m && int(map.size())==12*d && map.size()==signs.size() && rows.size()==size_t(m)*d &&
                scales.size()==weights.size(),"orbit row sizes");
        s.m=std::max(s.m,m);s.d=std::max(s.d,d);++s.blocks;
        for(int i=0;i<m;i++)for(int g=0;g<12;g++){
            const int j=map[g*d+i];
            require(j>=0 && j<s.n && std::abs(signs[g*d+i])==1,"orbit core index");
            const double w=.5*(1.-blend*coverage[j])*weights[i]*scales[i];
            require(offsets[j+1]==0 || factor[j]==w,"stabilizer weight mismatch");
            factor[j]=w;offsets[j+1]++;
        }
    });
    require(s.blocks>0 && s.d>0 && s.m>0 && 24LL*s.m*s.blocks<INT_MAX && 24LL*s.d*s.blocks<INT_MAX &&
            1LL*s.m*s.d*s.blocks<INT_MAX-256,"orbit array limits");
    for(int j=0;j<s.n;j++){
        require(offsets[j+1]>0,"missing orbit row");
        offsets[j+1]+=offsets[j];
    }
    if(fft){
        if(!fft->device_mapping_ready())fft->prepare_device_mapping(true);
        require(fft->device_mapping_matches(true),"incompatible FFT device map");
    }
    size_t free=0,total=0;
    check(cudaMemGetInfo(&free,&total),"query orbit memory");
    const size_t M=s.m,D=s.d,B=s.blocks,N=s.n;
    int chunk=192;
    if(const char* setting=std::getenv("BEM_ORBIT_CUDA_TILE")) {
        size_t used=0;
        chunk=std::stoi(setting,&used);
        require(setting[used]==0,"invalid BEM_ORBIT_CUDA_TILE");
    }
    require(chunk>=0,"orbit chunk size");
    s.full=chunk==0;
    s.chunk=chunk==0?s.blocks:std::min(chunk,s.blocks);
    const size_t base=4*(B*D*12+2*N+1+offsets.back())+sizeof(double)*N+(fft?3:2)*N*sizeof(double2);
    const size_t est=base+(s.full?8:4)*B*M*D+(s.full?0:8*s.chunk*M*D)+8*24*(s.chunk*D+B*M);
    size_t reserve=size_t(1500)<<20;
    require(free>est+reserve,"insufficient VRAM for orbit rows and 1500 MiB workspace reserve");
    s.permutation.allocate(B*D*12,s.memory);
    s.reflection.allocate(N,s.memory);s.reflection.upload(mirror.data(),N);
    s.offsets.allocate(N+1,s.memory);s.offsets.upload(offsets.data(),N+1);
    s.index.allocate(offsets.back(),s.memory);
    s.weight.allocate(N,s.memory);s.weight.upload(factor.data(),N);
    s.values.allocate(s.chunk*M*D,s.memory);
    if(!s.full)s.packed.allocate(B*M*D,s.memory);
    s.input.allocate(24*s.chunk*D,s.memory);
    s.output.allocate(24*B*M,s.memory);
    s.rhs.allocate(N,s.memory);s.result.allocate(N,s.memory);
    if(fft)s.fft_result.allocate(N,s.memory);
    require(s.memory==est,"orbit memory estimate");
    std::vector<int> ids(offsets.back()),map_one(12*D);
    std::vector<short2> short_one(M*D);
    std::vector<float2> full_one(M*D);
    size_t b=0;
    inverse.visit_short_rows([&](const std::vector<int>& map,const std::vector<int8_t>& signs,
           const std::vector<std::array<int16_t,2>>& rows,const std::vector<double>&,const std::vector<double>& weights){
        const int m=int(weights.size()),d=int(map.size()/12);
        std::fill(map_one.begin(),map_one.end(),0);
        for(int i=0;i<d;i++)for(int g=0;g<12;g++){
            const int id=map[g*d+i],sign=signs[g*d+i];
            require(id>=0 && id<s.n && std::abs(sign)==1,"halo index");
            map_one[12*i+g]=(g<6?sign:-sign)*(id+1);
            if(i<m)ids[offsets[id]++]=sign*int(24*(b*M+i)+g+1);
        }
        s.permutation.upload(map_one.data(),12*D,b*12*D);
        if(s.full)std::fill(full_one.begin(),full_one.end(),make_float2(0,0));
        else std::fill(short_one.begin(),short_one.end(),make_short2(0,0));
        for(int i=0;i<m;i++)for(int j=0;j<d;j++){
            const auto v=rows[i*d+j];
            if(s.full)full_one[i*D+j]=make_float2(float(v[0]),float(v[1]));
            else short_one[i*D+j]=make_short2(v[0],v[1]);
        }
        if(s.full)s.values.upload(full_one.data(),M*D,b*M*D);
        else s.packed.upload(short_one.data(),M*D,b*M*D);
        b++;
    });
    s.index.upload(ids.data(),ids.size()); p=std::move(st);
}
void PrismOrbitRowsGPU::apply(const Z* rhs,Z* result) {
    static_assert(sizeof(Z)==sizeof(double2),"complex layout");
    require(p && rhs && result && rhs!=result,"bad orbit buffer");
    auto& s=*p;
    const auto stream=cudaStreamPerThread;
    check(cudaMemcpyAsync(s.rhs.data,rhs,sizeof(double2)*s.n,cudaMemcpyHostToDevice,stream),"orbit input");
    if(s.fft)s.fft->enqueue_fft_part_device((const Z*)s.rhs.data,(Z*)s.fft_result.data,true);
    const float2 one=make_float2(1,0),zero=make_float2(0,0);
    // Row-major m by d multiplied by d by 24. Reversing the operands
    // lets cuBLAS view both as column-major without copying transposes.
    for(int b=0;b<s.blocks;b+=s.chunk) {
        const int k=std::min(s.blocks-b,s.chunk);
        int q=k*s.d*12;
        gather_inputs<<<(q+255)/256,256,0,stream>>>(q,s.permutation.data+b*s.d*12,s.reflection.data,s.rhs.data,s.input.data);
        if(!s.full) {
            q=k*s.d*s.m;
            unpack_rows<<<(q+255)/256,256,0,stream>>>(q,s.packed.data+b*s.d*s.m,s.values.data);
        }
        const float2* a=s.values.data+(s.full?b*s.d*s.m:0);
        check(cublasCgemmStridedBatched(s.handle,CUBLAS_OP_N,CUBLAS_OP_N,24,s.m,s.d,
            &one,s.input.data,24,24*s.d,a,s.d,s.d*s.m,
            &zero,s.output.data+24*b*s.m,24,24*s.m,k),"paired orbit product");
    }
    scatter_sum<<<(s.n+255)/256,256,0,stream>>>(s.n,s.offsets.data,s.index.data,s.reflection.data,s.weight.data,
            s.output.data,s.fft_result.data,s.blend,s.result.data);
    check(cudaGetLastError(),"orbit images");
    check(cudaMemcpyAsync(result,s.result.data,sizeof(double2)*s.n,cudaMemcpyDeviceToHost,stream),"orbit output");
    check(cudaStreamSynchronize(stream),"orbit completion");
}
