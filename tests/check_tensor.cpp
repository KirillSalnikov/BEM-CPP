// Deliberate zero pivots and overflow. No physical input is altered to
// force an instability and a partially factored buffer is never reused.
#include "../surface/solver.hpp"
#include "../surface/cuda.hpp"
#include "../facets/tensor_lu.hpp"
#include "../facets/device.hpp"
#include <limits>
#include <iostream>

using namespace prism;

static void check_packing() {
    // All 2^22 finite codes including both zeros, without reproducing
    // the bit operations in the GPU encoder. One group holds 8 scalars.
    constexpr int codes=1<<22, cells=codes/2;
    std::vector<C> input(cells),output(cells);
    auto value=[](int j) {
        const int e=(j>>16)&31,frac=j&65535;
        const float x=std::ldexp(float(frac+(e?65536:0)),e?e-40:-39);
        return (j>>21)?-x:x;
    };
    for(int i=0;i<cells;++i)input[i]=C(value(2*i),value(2*i+1));
    DeviceBuffer<C> buf;
    DeviceBuffer<int> status;
    DeviceBuffer<unsigned char> packed;
    packed.reserve(size_t(cells)*22/4);
    auto send=[&](int n) {
        int f=0;
        status.put(&f,1);
        buf.put(input.data(),n);
        facets::pack_rows(buf.ptr,packed.ptr,n,status.ptr);
        status.get(&f,1);
        if(!f) {
            facets::unpack_rows(packed.ptr,buf.ptr,n);
            buf.get(output.data(),n);
        }
        return f;
    };
    if(send(cells) || std::memcmp(input.data(),output.data(),cells*sizeof(C)))
        throw std::runtime_error("row storage round trip");
    input[0]={1.f+0x1p-17f,-1.f-0x1.8p-16f};
    input[1]={0x1p-40f,-0x1.8p-39f};
    if(send(4) || output[0]!=C(1.f,-1.f-0x1p-15f) || output[1]!=C(0.f,-0x1p-38f))
        throw std::runtime_error("row storage ties must round to even");
    for(float x:{256.f,-256.f,std::numeric_limits<float>::infinity(),
                 std::numeric_limits<float>::quiet_NaN()}) {
        input[3]=C(0.f,x);
        if(!send(4))throw std::runtime_error("row storage failed to flag overflow");
    }
    std::cout<<"22-bit normalized row storage guards passed\n";
}

// The same three-product kernel covers three different layouts: a
// submatrix of the LU factor, a slice of the right-hand sides and A^H B.
// Check each against independent complex<double> products including
// leading-dimension padding and short final tiles.
static void check_gauss(bool project) {
    constexpr int k=2052,ldr=k+12,n=35,ld=4124;
    const int m=project?4102:4100;
    const int lda=project?ldr:ld;
    std::vector<C> left(size_t(lda)*(project?m:k)),right(size_t(ldr)*n);
    std::vector<C> out(size_t(ld)*n,C(0.0625f,-0.125f));
    auto fill=[](std::vector<C>& a,int d) {
        unsigned state=d;
        auto value=[&](){
            state=1664525u*state+1013904223u;
            return float(int(state>>12)-(1<<19))*0x1p-22f;
        };
        for(auto& v:a)v=C(value(),value());
    };
    fill(left,7);fill(right,33);
    DeviceBuffer<C> a,b,c;
    DeviceBuffer<int> status;
    DeviceBuffer<unsigned char> temp;
    const size_t need=18ULL*2048*(4096+n)+12ULL*4096*n;
    temp.reserve(need);
    Handles h;
    auto run=[&](size_t bytes) {
        int f=0;
        status.put(&f,1);
        a.put(left.data(),left.size());
        b.put(right.data(),right.size());
        c.put(out.data(),out.size());
        facets::gauss_update(h.blas,m,n,k,reinterpret_cast<cuComplex*>(a.ptr),
            reinterpret_cast<cuComplex*>(b.ptr),ldr,reinterpret_cast<cuComplex*>(c.ptr),
            temp.ptr,bytes,status.ptr,2048,project,ld);
        status.get(&f,1);
        return f;
    };
    if(run(need))throw std::runtime_error("unexpected three-product overflow");
    c.get(out.data(),out.size());
    double diff=0,power=0;
    for(int j=0;j<n;++j) {
        for(int i=m;i<ld;++i)
            if(out[i+size_t(j)*ld]!=C(0.0625f,-0.125f))
                throw std::runtime_error("modified three-product padding");
        for(int i:{0,1,7,9,17,233,2786,4095,4096,m-1}) {
            Z value(0.0625,-0.125);
            for(int t=0;t<k;++t) {
                const Z u=project?std::conj(Z(left[t+size_t(i)*lda])):-Z(left[i+size_t(t)*lda]);
                value+=u*Z(right[t+size_t(j)*ldr]);
            }
            diff+=std::norm(value-Z(out[i+size_t(j)*ld]));
            power+=std::norm(value);
        }
    }
    const double gap=std::sqrt(diff/power);
    std::cout<<"three-product "<<(project?"adjoint":"update")<<" relative gap "<<gap<<'\n';
    if(!(gap<1.e-5))throw std::runtime_error("inaccurate three-product update");
    bool rejected=false;
    try {run(need-1);}
    catch(const std::runtime_error& e) {rejected=std::string(e.what()).find("scratch")!=std::string::npos;}
    if(!rejected)throw std::runtime_error("missed three-product workspace bound");
    left[0]=C(400.f,200.f);
    if(!run(need))throw std::runtime_error("missed three-product sum overflow");
}

int main() {
    try {
        check_packing();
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
        check_gauss(false);
        check_gauss(true);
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
