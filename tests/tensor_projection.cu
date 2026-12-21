// Compare precision and time on a real s1p0 projection, not random
// matrices. Only the multiplication is repeated. Never write T to disk.
#include "../surface/solver.hpp"
#include "../surface/cuda.hpp"
#include <iostream>

using namespace prism;

__global__ void separate(const float* x,float* high,float* low,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n) return;
    const unsigned u=__float_as_uint(x[i]);
    // Round FP32 to 10 explicit mantissa bits, ties to even.
    const float h=__uint_as_float((u+4095u+((u>>13)&1u))&0xffffe000u);
    high[i]=h;
    low[i]=x[i]-h;
}
__global__ void widen(const float* x,double* out,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) out[i]=x[i];
}
void study(int ka,int repeats) {
    const int L=ka==80?119:148,M=ka==80?76:93;
    Mesh mesh(ka,1.6495721976846451,2.30,6.,6);
    Basis basis(L,1,0);
    const auto ids=basis.subset(0,M);
    const int q=int(ids.size()),n=mesh.n*8;
    const size_t inputs=size_t(n)*q,outputs=size_t(q)*q;
    CudaSolver<C> g;
    {
        Near t(mesh,1.3116);
        t.prepare(9.,10,true);
        g.upload(t);
    }
    g.paired=true;
    g.prepare_waves(mesh,L,M);
    Matrix<C> empty(0,0),rhs(n,0);
    g.assemble(1,0,0,empty,true);
    g.illuminate(basis,ids,0,rhs,mesh,false);
    g.factor(empty,rhs,q);
    g.workspace.release(); g.a.release();g.release_geometry();
    g.t.reserve(outputs);
    auto h=g.ctx.blas;
    auto ax=g.raw(g.obs),bx=g.raw(g.b),output=g.raw(g.t);
    const cuComplex one{1.f,0.f},zero{0.f,0.f};
    const int tiles=int((2*inputs+255)/256);
    std::vector<cuDoubleComplex> reference(outputs);
    {
        DeviceBuffer<cuDoubleComplex> a,b,c;
        a.reserve(inputs);b.reserve(inputs);c.reserve(outputs);
        widen<<<tiles,256>>>(reinterpret_cast<float*>(ax),reinterpret_cast<double*>(a.ptr),2*inputs);
        widen<<<tiles,256>>>(reinterpret_cast<float*>(bx),reinterpret_cast<double*>(b.ptr),2*inputs);
        checked(cudaGetLastError(),"convert to double");
        const cuDoubleComplex alpha{1.,0.},beta{0.,0.};
        checked(cublasZgemm(h,CUBLAS_OP_C,CUBLAS_OP_N,q,q,n,&alpha,a.ptr,n,b.ptr,n,&beta,c.ptr,q),
                "reference projection");
        c.get(reference.data(),outputs);
    }
    DeviceBuffer<cuComplex> ah,al,bh,bl;
    for(auto* item:{&ah,&al,&bh,&bl}) item->reserve(inputs);
    auto split=[&](auto x,auto a,auto b) {
        separate<<<tiles,256>>>(reinterpret_cast<float*>(x),reinterpret_cast<float*>(a),
                               reinterpret_cast<float*>(b),2*inputs);
        checked(cudaGetLastError(),"split operands");
    };
    auto multiply=[&](auto a,auto b,const cuComplex& beta) {
        checked(cublasGemmEx(h,CUBLAS_OP_C,CUBLAS_OP_N,q,q,n,&one,a,CUDA_C_32F,n,b,CUDA_C_32F,n,
                           &beta,output,CUDA_C_32F,q,CUBLAS_COMPUTE_32F_FAST_TF32,
                           CUBLAS_GEMM_DEFAULT),"TF32 projection");
    };
    const char* names[]={"fp32","3m","tf32","tf32x3"};
    auto run=[&](int method) {
        if(method==0)
            checked(cublasCgemm(h,CUBLAS_OP_C,CUBLAS_OP_N,q,q,n,&one,ax,n,bx,n,&zero,output,q),
                    "ordinary projection");
        else if(method==1)
            checked(cublasCgemm3m(h,CUBLAS_OP_C,CUBLAS_OP_N,q,q,n,&one,ax,n,bx,n,&zero,output,q),
                    "3M projection");
        else if(method==2) multiply(ax,bx,zero);
        else {
            // Include the conversion cost. Both mixed terms are added
            // before the leading term. A_low^H B_low is omitted.
            split(ax,ah.ptr,al.ptr);split(bx,bh.ptr,bl.ptr);
            multiply(ah.ptr,bl.ptr,zero);
            multiply(al.ptr,bh.ptr,one);
            multiply(ah.ptr,bh.ptr,one);
        }
    };
    cudaEvent_t begin{},end{};
    checked(cudaEventCreate(&begin),"create event");
    checked(cudaEventCreate(&end),"create event");
    std::vector<float> times[4];
    for(int r=-1;r<repeats;++r)
        for(int i=0;i<4;++i) {
            const int method=(i+r+1)%4;
            checked(cudaEventRecord(begin),"begin product");
            run(method);
            checked(cudaEventRecord(end),"end product");
            checked(cudaEventSynchronize(end),"wait for product");
            float ms=0;
            checked(cudaEventElapsedTime(&ms,begin,end),"time product");
            if(r>=0) times[method].push_back(ms);
        }
    checked(cudaEventDestroy(begin),"destroy event");
    checked(cudaEventDestroy(end),"destroy event");
    std::vector<C> out(outputs);
    for(int method=0;method<4;++method) {
        run(method);g.t.get(out.data(),outputs);
        double norm=0,diff=0,worst=0.;
        for(int j=0;j<q;++j) {
            double e=0.,d=0.;
            for(int i=0;i<q;++i) {
                const auto k=i+size_t(q)*j;
                const auto v=reference[k];
                d+=std::norm(Z(v.x,v.y));
                e+=std::norm(Z(v.x,v.y)-Z(out[k]));
            }
            if(!std::isfinite(e+d) || d<=0.) throw std::runtime_error("invalid projection");
            norm+=d;diff+=e;worst=std::max(worst,std::sqrt(e/d));
        }
        auto t=times[method];
        std::sort(t.begin(),t.end());
        std::cout<<std::setprecision(12)<<"{\"ka\":"<<ka<<",\"n\":"<<n<<",\"q\":"<<q
                 <<",\"sector\":\"s1p0\",\"mode\":\""<<names[method]<<"\",\"median_ms\":"<<t[t.size()/2]
                 <<",\"relative\":"<<std::sqrt(diff/norm)<<",\"max_column\":"<<worst
                 <<",\"extra_bytes\":"<<(method==3?4*inputs*sizeof(C):0)<<",\"times_ms\":[";
        for(int i=0;i<repeats;++i) std::cout<<(i?",":"")<<times[method][i];
        std::cout<<"]}"<<std::endl;
    }
}
int main() {
    omp_set_num_threads(8);
    study(80,7);
    study(100,7);
}
