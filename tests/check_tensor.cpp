// Deliberate zero pivots and overflow. No physical input is altered to
// force an instability and a partially factored buffer is never reused.
#include "../surface/solver.hpp"
#include "../surface/cuda.hpp"
#include "../facets/tensor_lu.hpp"
#include <iostream>

using namespace prism;

int main() {
    try {
        constexpr int n=521,k=513;
        facets::FacetSolver<C> gpu;
        gpu.fast=true;
        int sm=0;
        checked(cudaDeviceGetAttribute(&sm,cudaDevAttrComputeCapabilityMajor,0),"device");
        Matrix<C> a(n,n),b(n,k);
        for(int i=0;i<n;++i)a(i,i)=C(1,0);
        auto reject=[&](const char* reason,bool solve=false) {
            gpu.a.put(a.raw(),a.data.size());
            try {
                gpu.decompose(n);
                if(solve) {
                    gpu.b.put(b.raw(),b.data.size());
                    gpu.substitute(n,k);
                }
            } catch(const facets::TensorRetry& e) {
                if(std::string(e.what()).find(reason)==std::string::npos)throw;
                std::cout<<"retry: "<<e.what()<<'\n';
                return;
            }
            throw std::runtime_error(std::string("missed tensor LU guard: ")+reason);
        };
        if(sm<8) {
            reject("sm_80");
            return 0;
        }
        // Each of the three diagonal blocks, including the short last one.
        for(int index:{0,262,515}) {
            a(index,index)=a(index+1,index+1)=C(0,0);
            a(index,index+1)=a(index+1,index)=C(1,0);
            reject("zero pivot");
            a(index,index+1)=a(index+1,index)=C(0,0);
            a(index,index)=a(index+1,index+1)=C(1,0);
        }
        a(0,312)=C(0,300);
        reject("out of range LU");
        a(0,312)=C(0,0);
        a(340,0)=C(500,0);
        reject("out of range LU");
        a(340,0)=C(0,0);
        b(0,k-1)=C(0,300);
        reject("out of range RHS",true);
        b(0,k-1)=C(0,0);
        // Reusing the same handles after a rejection must reset the flag.
        gpu.a.put(a.raw(),a.data.size());
        gpu.b.put(b.raw(),b.data.size());
        gpu.decompose(n);
        gpu.substitute(n,k);
        gpu.b.get(b.raw(),b.data.size());
        for(C v:b.data)if(v!=C(0,0))throw std::runtime_error("invalid identity solve");
        std::cout<<"tensor LU guards passed\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
