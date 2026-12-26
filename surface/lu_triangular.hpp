#pragma once
#include "cuda.hpp"
#include <numeric>

namespace prism {

void launch_permute_panel(int,int,const int*,const ComplexPair<float>*,ComplexPair<float>*);

// Retain GETRF with local pivoting. For a wide panel solve P*B by forward
// and backward substitution. Each diagonal TRSM is small and the remaining
// rectangular update can use the same FP32 3M product as the outer LU.
class LuTriangular {
    DeviceBuffer<int> permutation;
    bool identity=true;
public:
    size_t bytes() const {return permutation.capacity*sizeof(int);}
    void prepare(int n,const DeviceBuffer<int>& pivot) {
        std::vector<int> swaps(n),order(n);
        pivot.get(swaps.data(),n);
        std::iota(order.begin(),order.end(),0);
        identity=true;
        for(int i=0;i<n;++i) {
            const int j=swaps[i]-1;
            if(j<i || j>=n) throw std::logic_error("invalid cuSOLVER pivot");
            if(j==i) continue;
            std::swap(order[i],order[j]);
            identity=false;
        }
        if(!identity) permutation.put(order.data(),n);
    }

    void solve(CudaSolver<C>& g,int n,int cols,C* input,int width) const {
        if(!identity) {
            for(int j=0;j<cols;j+=width) {
                const int z=std::min(width,cols-j);
                C* slab=input+size_t(j)*n;
                launch_permute_panel(n,z,permutation.ptr,
                    reinterpret_cast<const ComplexPair<float>*>(slab),
                    reinterpret_cast<ComplexPair<float>*>(g.t.ptr));
                checked(cudaGetLastError(),"LU panel pivot");
                checked(cudaMemcpyAsync(slab,g.t.ptr,size_t(n)*z*sizeof(C),cudaMemcpyDeviceToDevice),
                        "pivoted RHS");
            }
        }
        const int cutoff=n<4096?512:2048;
        const cuComplex one{1.f,0.f},minus{-1.f,0.f};
        auto a=g.raw(g.a),b=reinterpret_cast<cuComplex*>(input);
        for(bool upper:{false,true}) {
            // Divide near the midpoint on a 256-row boundary. This keeps
            // the expensive updates nearly square even for a short tail.
            auto solve_range=[&](auto& visit,int row,int rows)->void {
                if(rows<=cutoff) {
                    checked(cublasCtrsm(g.ctx.blas,CUBLAS_SIDE_LEFT,
                            upper?CUBLAS_FILL_MODE_UPPER:CUBLAS_FILL_MODE_LOWER,
                            CUBLAS_OP_N,upper?CUBLAS_DIAG_NON_UNIT:CUBLAS_DIAG_UNIT,
                            rows,cols,&one,a+size_t(row)*n+row,n,b+row,n),"block triangular solve");
                    return;
                }
                const int left=((rows+255)/512)*256;
                const int first=upper?row+left:row, second=upper?row:row+left;
                const int solved=upper?rows-left:left, remaining=rows-solved;
                visit(visit,first,solved);
                checked(cublasCgemm3m(g.ctx.blas,CUBLAS_OP_N,CUBLAS_OP_N,remaining,cols,solved,
                        &minus,a+size_t(first)*n+second,n,b+first,n,&one,b+second,n),
                        "triangular update");
                visit(visit,second,remaining);
            };
            solve_range(solve_range,0,n);
        }
        // g.t belongs to the upload pipeline again after this point.
        checked(cudaStreamSynchronize(nullptr),"triangular substitution");
    }
};
} // namespace prism
