#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace prism::facets {
namespace {
constexpr float scale=256.f;
// Split the real and imaginary parts, each as the sum of two half words.
// Form C -= [L_lo, L_hi, L_hi] * [R_hi; R_lo; R_hi] in one FP32
// accumulation, with complex row pairs [a,-b; b,a] interleaved as
// in cuComplex. The omitted low*low term is second order in half roundoff.
// Workspace in bytes is 24*m*k + 12*n*k for m x k times k x n.
__device__ __forceinline__ void expand(float x, __half &h, __half &l,int* flag) {
    float y=scale*x;
    // Fail closed on NaNs, infinities and unrepresentable finite entries.
    if(!(fabsf(y)<=65504.f)) {
        atomicExch(flag,1);
        y=0.f;
    }
    h=__float2half_rn(y);
    l=__float2half_rn(y-__half2float(h));
}
__global__ void unpack_left(int m,int k,const cuComplex* input,int ld,__half2* out,int* flag) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i>=m)return;
    const auto z=input[i+size_t(j)*ld];
    __half ar,ai,br,bi;
    expand(z.x,ar,br,flag);expand(z.y,ai,bi,flag);
    const auto x=__halves2half2(ar,ai), y=__halves2half2(__hneg(ai),ar);
    const int q=i+j*m,r=m*k;
    out[q]=__halves2half2(br,bi);out[q+r]=__halves2half2(__hneg(bi),br);
    out[q+2*r]=out[q+4*r]=x;
    out[q+3*r]=out[q+5*r]=y;
}
__global__ void unpack_right(int k,int n,const cuComplex* input,int ld,__half* out,int* flag) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i>=k||j>=n)return;
    const auto z=input[i+size_t(j)*ld];
    __half ar,ai,br,bi;
    expand(z.x,ar,br,flag);expand(z.y,ai,bi,flag);
    const int q=i+6*k*j;
    out[q]=out[q+4*k]=ar;out[q+k]=out[q+5*k]=ai;
    out[q+2*k]=br;out[q+3*k]=bi;
}
}
void compensated_update(cublasHandle_t h,int m,int n,int k,const cuComplex* l,
                       const cuComplex* r,int ld,cuComplex* dst,void* temp,int* flag,int ldr) {
    if(n>65535 || k>256 || m>65535)throw std::runtime_error("invalid compensated update");
    auto a=static_cast<__half*>(temp);
    auto b=a+size_t(12)*m*k;
    unpack_left<<<dim3((m+127)/128,k),128>>>(m,k,l,ld,reinterpret_cast<__half2*>(a),flag);
    unpack_right<<<dim3((k+127)/128,n),128>>>(k,n,r,ldr?ldr:ld,b,flag);
    if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("panel expansion failed");
    const float neg=-1.f/(scale*scale),one=1.f;
    const auto status=cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,2*m,n,6*k,&neg,
        a,CUDA_R_16F,2*m,b,CUDA_R_16F,6*k,&one,dst,CUDA_R_32F,2*ld,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("update GEMM failed");
}
}
