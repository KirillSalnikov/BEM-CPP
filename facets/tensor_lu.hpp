// Optional solver for complex FP32 harmonic systems on arbitrary meshes.
// Only the two large rank-k updates use split-half operands. All diagonal
// factorizations, triangular solves, matrix entries and sums stay FP32.
// The caller must rebuild the original problem with pivoting on TensorRetry.
#pragma once

namespace prism::facets {
struct TensorRetry : std::runtime_error { using std::runtime_error::runtime_error; };
constexpr double tensor_residual_limit=5.e-5;

void compensated_update(cublasHandle_t,int,int,int,const cuComplex*,const cuComplex*,
                        int,cuComplex*,void*,int*,int=0);
void gauss_update(cublasHandle_t,int,int,int,const cuComplex*,const cuComplex*,int,
                  cuComplex*,void*,size_t,int*,int,bool=false,int=0);

namespace tensor {
using GPU=CudaSolver<C>;
constexpr cuComplex one{1.f,0.f};

// Keep in sync with scripts/facets.py. Narrower panels near the VRAM limit.
inline int width(int n) {return n>=40000?128:256;}
inline size_t bytes(int n,int w) {return size_t(36)*n*w;}

inline void decompose(GPU& g,int n) {
    if(n<=0 || n>65535 || g.a.capacity<size_t(n)*n)
        throw std::invalid_argument("invalid tensor LU dimensions");
    int id,major;
    checked(cudaGetDevice(&id),"current CUDA device");
    checked(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,id),"CUDA architecture");
    if(major<8)throw TensorRetry("tensor LU needs sm_80 or newer");
    const int block=width(n),count=(n+block-1)/block;
    auto a=g.raw(g.a);
    int work=0;
    for(int w:{std::min(n,block),n%block})if(w) {
        int requirement=0;
        checked(cusolverDnCgetrf_bufferSize(g.ctx.solver,w,w,a,n,&requirement),"panel LU size");
        if(requirement<0)throw std::runtime_error("invalid CUDA workspace size");
        work=std::max(work,requirement);
    }
    g.workspace.reserve(std::max(size_t(work),bytes(n,block)/sizeof(cuComplex)));
    // A single download checks every diagonal and the shared expansion flag.
    g.info.reserve(count+1);
    checked(cudaMemset(g.info.ptr,0,sizeof(int)),"reset tensor flag");
    for(int start=0;start<n;start+=block) {
        const int w=std::min(n-start,block),m=n-start-w;
        auto d=a+start+size_t(start)*n;
        checked(cusolverDnCgetrf(g.ctx.solver,w,w,d,n,g.workspace.ptr,nullptr,
                                g.info.ptr+1+start/block),"panel LU");
        if(!m)break;
        auto r=d+size_t(w)*n,l=d+w;
        checked(cublasCtrsm(g.ctx.blas,CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,
                CUBLAS_OP_N,CUBLAS_DIAG_UNIT,w,m,&one,d,n,r,n),"panel row");
        checked(cublasCtrsm(g.ctx.blas,CUBLAS_SIDE_RIGHT,CUBLAS_FILL_MODE_UPPER,
                CUBLAS_OP_N,CUBLAS_DIAG_NON_UNIT,m,w,&one,d,n,l,n),"panel column");
        compensated_update(g.ctx.blas,m,m,w,l,r,n,r+w,g.workspace.ptr,g.info.ptr);
    }
    std::vector<int> status(count+1);
    g.info.get(status.data(),status.size());
    for(int j=1;j<=count;++j) {
        if(status[j]<0)throw std::runtime_error("invalid cuSOLVER panel argument");
        if(status[j]>0)throw TensorRetry("zero pivot in tensor LU");
    }
    if(status[0])throw TensorRetry("out of range LU panel");
}

inline void substitute(GPU& g,int n,int k,bool reuse_observer,C* rhs=nullptr,bool gauss=false) {
    if(k<1 || (!rhs && g.b.capacity<size_t(n)*k) || !g.info.ptr)
        throw std::invalid_argument("invalid tensor solve dimensions");
    auto a=g.raw(g.a),b=rhs?reinterpret_cast<cuComplex*>(rhs):g.raw(g.b);
    // A wave panel releases LU scratch before loading the mode tables.
    // Reuse the yet-to-be-generated observer instead of growing the peak.
    auto scratch=reuse_observer?g.raw(g.obs):g.workspace.ptr;
    const auto space=(reuse_observer?g.obs.capacity:g.workspace.capacity)*sizeof(cuComplex);
    int block=width(n);
    while(block>=128 && bytes(n,block)>space)block/=2;
    const bool use_blocks=block>=128 && k<=n && k>=512;
    if(!use_blocks)block=n;
    // The prefetch buffer is idle while the normalized panel is still
    // inside the row stripe. Use it for long updates between superblocks.
    const int step=gauss && rhs && use_blocks && k>=2048?2048:n;
    for(int phase=0;phase<2;++phase) {
      for(int base=phase?(n-1)/step*step:0;base>=0 && base<n;base+=phase?-step:step) {
        const int end=std::min(n,base+step);
        for(int start=phase?(end-1)/block*block:base;start>=base && start<end;start+=phase?-block:block) {
            const int w=std::min(end-start,block),m=phase?start-base:end-start-w;
            auto col=a+size_t(start)*n;
            checked(cublasCtrsm(g.ctx.blas,CUBLAS_SIDE_LEFT,
                phase?CUBLAS_FILL_MODE_UPPER:CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,
                phase?CUBLAS_DIAG_NON_UNIT:CUBLAS_DIAG_UNIT,w,k,&one,col+start,n,b+start,n),
                "triangular solve");
            if(m) {
                const int row=phase?base:start+w;
                compensated_update(g.ctx.blas,m,k,w,col+row,b+start,n,b+row,scratch,g.info.ptr);
            }
        }
        const int m=phase?base:n-end,row=phase?0:end;
        if(m)gauss_update(g.ctx.blas,m,k,end-base,a+size_t(base)*n+row,b+base,n,b+row,
                          g.b.ptr,g.b.capacity*sizeof(C),g.info.ptr,step,false,n);
      }
    }
    int overflow=0;
    g.info.get(&overflow,1);
    if(overflow)throw TensorRetry("out of range RHS panel");
}
} // namespace tensor

template<class T> struct FacetSolver : CudaSolver<T> {
    bool fast=false;
    double factor_s=0.,triangular_s=0.;
    void decompose(int n) {
        const double start=seconds();
        if constexpr(CudaSolver<T>::single) {
            if(fast)tensor::decompose(*this,n);
            else CudaSolver<T>::decompose(n);
        } else CudaSolver<T>::decompose(n);
        factor_s+=seconds()-start;
    }
    void substitute(int n,int k,bool reuse_observer=false,T* rhs=nullptr,bool gauss=false) {
        const double start=seconds();
        if constexpr(CudaSolver<T>::single) {
            if(fast)tensor::substitute(*this,n,k,reuse_observer,rhs,gauss);
            else if(rhs)CudaSolver<T>::substitute(n,k,rhs);
            else CudaSolver<T>::substitute(n,k);
        } else if(rhs)CudaSolver<T>::substitute(n,k,rhs);
        else CudaSolver<T>::substitute(n,k);
        triangular_s+=seconds()-start;
    }
};
} // namespace prism::facets
