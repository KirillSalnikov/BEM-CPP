#pragma once
#include "cuda.hpp"
#include "solver.hpp"

namespace prism {
// For s=1,2 each orbit contains a representative and its vertical mirror.
// A=[D U; V W]. Pivoted solves in D and S=W-V*(D\U) replace one larger
// factorization. Only X=D\U and Y=D\B1 have to be staged in host memory.
// Pivoting is local to each diagonal block, so validate against full LU
// and watch reciprocity, power balance and the size of X.
struct SchurCost {
    double assembly=0,waves=0,solve=0,projection=0,largest_cross=0;
    bool streamed=false;
};

template<class T>
SchurCost schur_project(CudaSolver<T>& g,const Near& near,const Basis& basis,
                        const std::vector<int>& ids,Matrix<T>& extra,Matrix<T>& result,
                        bool mixed,int cap,bool force_stream) {
    using P=ComplexPair<typename T::value_type>;
    using G=typename CudaSolver<T>::G;
    const int n=near.mesh.n*4,q=int(ids.size()),cols=q+extra.nc;
    const size_t square=size_t(n)*n,right=size_t(n)*cols;
    if(!g.host_waves || result.nr!=q || result.nc!=q || extra.nr!=2*n ||
       (basis.s!=1 && basis.s!=2) || q<1 || cap<1)
        throw std::invalid_argument("invalid Schur sector or wave count");
    g.release_arrays();
    const auto shape=g.host_waves->shape;
    const size_t radial=shape.bytes()-shape.pairs()*shape.n*sizeof(double);
    const size_t steady=sizeof(T)*std::max(2*square+right,square+2*right)+radial;
    const size_t free=g.available_bytes(),reserve=256ULL<<20;
    const size_t per_column=sizeof(T)*size_t(n+q);
    const bool streamed=force_stream || free<steady+reserve+per_column*std::min(cap,256);
    const size_t keep=streamed ? std::max<size_t>(2*square*sizeof(T)+(128ULL<<20),
        std::max(square+right,2*right)*sizeof(T)+radial+reserve) : steady+reserve;
    const size_t cost=streamed?std::max(per_column,2*sizeof(T)*n):per_column;
    if(free<keep+cost)
        throw std::runtime_error("insufficient GPU memory for the two Schur quadrants");
    int width=std::min<size_t>(cap,(free-keep)/cost);
    if(width>64) width=width/32*32;
    width=std::min(width,n);
    g.smallest_tile=g.smallest_tile?std::min(g.smallest_tile,width):width;
    std::cout<<"Schur N "<<2*n<<" half "<<n<<" width "<<width<<" modes "<<q
             <<" streamed "<<streamed<<std::endl;
    SchurCost time;
    time.streamed=streamed;
    const G one{1,0},zero{0,0},neg{-1,0};
    auto sync=[] {checked(cudaDeviceSynchronize(),"Schur operation");};
    auto quadrant=[&](DeviceBuffer<T>& dst,int row,int col) {
        const double start=seconds();
        dst.reserve(square);
        const size_t budget=std::min<size_t>(128ULL<<20,g.available_bytes()/2);
        for(int first=0;first<near.mesh.n;) {
            size_t bytes=0;
            int last=g.resident?near.mesh.n:first;
            while(last<near.mesh.n) {
                size_t add=18*sizeof(DeviceImage);
                for(const auto& item:near.rows[last]) add+=item.weights.bytes();
                if(first<last && bytes+add>budget) break;
                bytes+=add;
                ++last;
            }
            g.upload(near,first,last);
            launch_quarter(g.geometry,basis.s,basis.h,row,col,reinterpret_cast<P*>(dst.ptr),mixed);
            checked(cudaGetLastError(),"assemble Schur quadrant");
            g.record_peak();
            first=last;
        }
        sync();
        g.release_geometry();
        time.assembly+=seconds()-start;
    };
    auto gemm=[&](bool adj,int rows,int columns,int inner,const G& alpha,
                  const T* a,const T* b,const G& beta,T* c,int stride=0) {
        const auto trans=adj?CUBLAS_OP_C:CUBLAS_OP_N;
        const int ld=adj?inner:rows;
        const int ldb=stride?stride:inner;
        if constexpr(CudaSolver<T>::single)
            checked(cublasCgemm(g.ctx.blas,trans,CUBLAS_OP_N,rows,columns,inner,
                                &alpha,reinterpret_cast<const G*>(a),ld,
                                reinterpret_cast<const G*>(b),ldb,
                                &beta,reinterpret_cast<G*>(c),rows),"Schur GEMM");
        else
            checked(cublasZgemm(g.ctx.blas,trans,CUBLAS_OP_N,rows,columns,inner,
                                &alpha,reinterpret_cast<const G*>(a),ld,
                                reinterpret_cast<const G*>(b),ldb,
                                &beta,reinterpret_cast<G*>(c),rows),"Schur ZGEMM");
    };
    auto generate=[&](int side) {
        const double start=seconds();
        g.b.reserve(right);
        launch_half_waves(g.waves,side,q,g.modes.ptr,reinterpret_cast<P*>(g.b.ptr),true);
        checked(cudaGetLastError(),"half incident waves");
        if(extra.nc)
            checked(cudaMemcpy2D(g.b.ptr+size_t(q)*n,sizeof(T)*n,extra.raw()+side*n,
                      sizeof(T)*2*n,sizeof(T)*n,extra.nc,cudaMemcpyHostToDevice),"extra Schur inputs");
        sync();
        time.waves+=seconds()-start;
    };
    // dst -= V * host, where host contains columns of X or Y.
    auto subtract=[&](DeviceBuffer<T>& dst,const std::vector<T>& host,int total) {
        for(int j=0;j<total;j+=width) {
            const int z=std::min(width,total-j);
            g.t.put(host.data()+size_t(j)*n,size_t(n)*z);
            gemm(false,n,z,n,neg,g.obs.ptr,g.t.ptr,one,dst.ptr+size_t(j)*n);
        }
        sync();
        g.record_peak();
    };
    quadrant(g.a,0,0);
    quadrant(g.b,0,1);
    double start=seconds();
    g.decompose(n);
    g.record_peak();
    g.workspace.release();
    g.substitute(n,n);
    std::vector<T> x(square),y(right);
    g.b.get(x.data(),square);
    g.b.release();
    double cross=0;
    int bad=0;
    #pragma omp parallel for reduction(max:cross,bad)
    for(size_t j=0;j<square;++j) {
        const double z=std::norm(Z(x[j]));
        if(!std::isfinite(z)) bad=1;
        cross=std::max(cross,z);
    }
    if(bad) throw std::runtime_error("nonfinite first Schur solve");
    time.largest_cross=std::sqrt(cross);
    time.solve+=seconds()-start;
    start=seconds();
    std::vector<Mode> modes;
    for(int id:ids) modes.push_back(basis.waves[id]);
    g.modes.put(modes.data(),modes.size());
    g.upload_waves(*g.host_waves,false);
    time.waves+=seconds()-start;
    generate(0);
    start=seconds();
    g.substitute(n,cols);
    g.b.get(y.data(),right);
    time.solve+=seconds()-start;
    std::vector<T> z;
    if(streamed) {
        generate(1);
        start=seconds();
        z.resize(right);
        g.b.get(z.data(),right);
        g.b.release();
        g.sites.release();g.radial.release();g.constants.release();g.modes.release();g.waves={};
        time.solve+=seconds()-start;
    }

    // W and V replace the first row of the 2-by-2 block matrix.
    quadrant(g.a,1,1);
    quadrant(g.obs,1,0);
    if(!streamed) generate(1);
    start=seconds();
    subtract(g.a,x,n);
    if(streamed) {
        // The large W,V pair leaves room for just two thin panels.
        // Stage B2 in host memory until the V update has finished.
        for(int j=0;j<cols;j+=width) {
            const int count=std::min(width,cols-j);
            const size_t off=size_t(j)*n,words=size_t(n)*count;
            g.b.put(z.data()+off,words);
            g.t.put(y.data()+off,words);
            gemm(false,n,count,n,neg,g.obs.ptr,g.t.ptr,one,g.b.ptr);
            g.b.get(z.data()+off,words);
            g.record_peak();
        }
    } else subtract(g.b,y,cols);
    g.obs.release();
    g.t.release();
    if(streamed) {
        g.b.put(z.data(),right);
        std::vector<T>().swap(z);
    }
    g.decompose(n);
    g.record_peak();
    g.workspace.release();
    g.substitute(n,cols);  // J2 = S^{-1}(B2 - VY)
    // J1 = Y - X J2. The low-memory path sums strips along the
    // contracted dimension, retaining the leading dimension of J2.
    if(streamed) {
        g.a.release();
        g.obs.put(y.data(),right);
        const auto room=g.available_bytes();
        if(room<reserve+sizeof(T)*n) throw std::runtime_error("insufficient Schur reconstruction memory");
        const int span=int(std::min<size_t>(n,(room-reserve)/(sizeof(T)*n)));
        for(int j=0;j<n;j+=span) {
            const int count=std::min(n-j,span);
            g.a.put(x.data()+size_t(j)*n,size_t(n)*count);
            gemm(false,n,cols,count,neg,g.a.ptr,g.b.ptr+j,one,g.obs.ptr,n);
        }
    } else {
        g.a.put(x.data(),square);
        g.obs.put(y.data(),right);
        gemm(false,n,cols,n,neg,g.a.ptr,g.b.ptr,one,g.obs.ptr);
    }
    sync();
    g.record_peak();
    g.a.release();
    time.solve+=seconds()-start;

    // C1^H J1 + C2^H J2, downloaded a few output rows at a time.
    start=seconds();
    g.combine(g.obs.ptr,n,0,q);
    g.combine(g.b.ptr,n,0,q,n);
    if(streamed) {
        g.modes.put(modes.data(),modes.size());
        g.upload_waves(*g.host_waves,false);
    }
    g.a.reserve(size_t(n)*std::min(q,width));
    g.t.reserve(size_t(q)*std::min(q,width));
    for(int j=0;j<q;j+=width) {
        const int z=std::min(width,q-j);
        for(int side=0;side<2;++side) {
            launch_half_waves(g.waves,side,z,g.modes.ptr+j,reinterpret_cast<P*>(g.a.ptr),false);
            checked(cudaGetLastError(),"half observation waves");
            gemm(true,z,q,n,one,g.a.ptr,side?g.b.ptr:g.obs.ptr,side?one:zero,g.t.ptr);
        }
        checked(cudaMemcpy2D(result.raw()+j,sizeof(T)*q,g.t.ptr,sizeof(T)*z,
                             sizeof(T)*z,q,cudaMemcpyDeviceToHost),"download Schur rows");
    }
    if(extra.nc) for(int side=0;side<2;++side)
        checked(cudaMemcpy2D(extra.raw()+side*n,sizeof(T)*2*n,
                  (side?g.b.ptr:g.obs.ptr)+size_t(q)*n,sizeof(T)*n,
                  sizeof(T)*n,extra.nc,cudaMemcpyDeviceToHost),"download Schur probes");
    g.record_peak();
    g.release_arrays();
    time.projection=seconds()-start;
    std::cout<<"max |D^-1 U| "<<time.largest_cross<<std::endl;
    return time;
}
} // namespace prism
