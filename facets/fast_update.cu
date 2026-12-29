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


// Three real products for a complex Schur update. Split the real sums
// into two half words AFTER addition in FP32, to retain the low terms
// even in a cancellation. A binary scale of 128 leaves room for the sum.
namespace prism::facets {
namespace gauss {
__device__ __forceinline__ void expand(float x, __half &h, __half &l,int* flag) {
    float y=128.f*x;
    if(!(fabsf(y)<=65504.f)) {atomicExch(flag,1);y=0;}
    h=__float2half_rn(y);l=__float2half_rn(y-__half2float(h));
}
template<bool left>
__device__ __forceinline__ void store(int i,int j,int m,int n,cuComplex z,__half* out,int* flag) {
    const int step=left?m*n:m;
    const int idx=left?i+j*m:i+3*m*j;
    const int off=m*n*3;
    #pragma unroll
    for(int p=0;p<3;++p) {
        float v=left?(p==0?z.x:p==1?z.x+z.y:z.y-z.x):
                     (p==0?z.x+z.y:p==1?z.y:z.x);
        __half h,l; expand(v,h,l,flag);
        out[idx+p*off]=left?l:h;
        out[idx+p*off+step]=left?h:l;
        out[idx+p*off+2*step]=h;
    }
}
template<bool left>
__global__ void panel(int m,int n,const cuComplex* input,int ld,__half* out,int* flag) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i<m)store<left>(i,j,m,n,input[i+size_t(j)*ld],out,flag);
}
__global__ void adjoint(int m,int k,const cuComplex* input,int ld,__half* out,int* flag) {
    __shared__ cuComplex tile[32][33];
    const int col=blockIdx.x*32,row=blockIdx.y*32,x=threadIdx.x,y=threadIdx.y;
    for(int u=y;u<32;u+=8)
        if(row+u<m && col+x<k)tile[u][x]=input[size_t(row+u)*ld+col+x];
    __syncthreads();
    for(int u=y;u<32;u+=8)
        if(col+u<k && row+x<m) {
            const auto v=tile[x][u];
            store<true>(row+x,col+u,m,k,{v.x,-v.y},out,flag);
        }
}
__global__ void finish(int m,int n,cuComplex* dest,int ld,const float* pr) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i>=m)return;
    const int off=m*n,idx=i+j*m;
    const size_t d=i+size_t(j)*ld;
    float x=pr[idx],y=pr[idx+off],z=pr[idx+2*off];
    auto v=dest[d];
    v.x+=x-y;v.y+=x+z;dest[d]=v;
}

} // namespace gauss

// Subtract (a+ib)(c+id) using x=a(c+d), y=(a+b)d, z=(b-a)c.
// The output pair is (x-y,x+z). All three real products accumulate in FP32.
// The temporary tiles alias an idle panel, never either operand or output.
void gauss_update(cublasHandle_t h,int m,int n,int k,const cuComplex* a,const cuComplex* b,
                  int ldr,cuComplex* dest,void* temp,size_t capacity,int* flag,int width,bool project,
                  int ld) {
    if(!ld)ld=m;
    constexpr int tile=4096;
    if(m<1 || n<1 || k<1 || k%4 || ld<m || ldr<k || n>65535 || m>65535 ||
       width<256 || width>4096 || width%256)
        throw std::invalid_argument("invalid three-product dimensions");
    const auto mt=std::min(m,tile);
    auto scratch=[&](int nt){
        return 18ULL*std::min(k,width)*(mt+nt)+12ULL*mt*nt;
    };
    // Keep an entire right hand panel in scratch if the idle diagonal
    // buffer permits. Otherwise use the smaller, guaranteed tile width.
    const int stride=n<=8192 && scratch(n)<=capacity ? n : tile;
    if(scratch(std::min(n,stride))>capacity)throw std::runtime_error("insufficient three-product scratch");
    const float alpha=(project?1.f:-1.f)/(128.f*128.f),zero=0.f;
    for(int p=0;p<k;p+=width) {
        const int l=std::min(width,k-p);
        for(int j=0;j<n;j+=stride) {
            const int nj=std::min(stride,n-j);
            auto bp=static_cast<__half*>(temp);
            gauss::panel<false><<<dim3((l+127)/128,nj),128>>>(l,nj,b+size_t(j)*ldr+p,ldr,bp,flag);
            for(int i=0;i<m;i+=tile) {
                const int mi=std::min(tile,m-i);
                auto ap=bp+9*l*nj;
                auto prod=reinterpret_cast<float*>(ap+9*l*mi);
                if(project)
                    gauss::adjoint<<<dim3((l+31)/32,(mi+31)/32),dim3(32,8)>>>
                        (mi,l,a+size_t(i)*ldr+p,ldr,ap,flag);
                else gauss::panel<true><<<dim3((mi+127)/128,l),128>>>(mi,l,a+size_t(p)*ld+i,ld,ap,flag);
                if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("three-product expansion failed");
                for(int q=0;q<3;++q) {
                    const auto status=cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,mi,nj,3*l,&alpha,
                        ap+3*l*mi*q,CUDA_R_16F,mi,bp+3*l*nj*q,CUDA_R_16F,3*l,&zero,
                        prod+mi*nj*q,CUDA_R_32F,mi,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("three-product GEMM failed");
                }
                gauss::finish<<<dim3((mi+255)/256,nj),256>>>(mi,nj,dest+i+size_t(j)*ld,ld,prod);
                if(cudaGetLastError()!=cudaSuccess)throw std::runtime_error("three-product merge failed");
            }
        }
    }
}
} // namespace prism::facets
