#pragma once
#include "schur.hpp"
#include "staging.hpp"
#include <functional>

namespace prism {
// Optional plane-wave I/O for large direct quadratures. Only slab-sized
// panels are exchanged. The T-matrix path never references these callbacks.
struct PlaneIO {
    int columns;
    std::function<void(int,int,int,void*)> emit;
    std::function<void(int,int,int,const void*)> save;
};

// Four block rows in complex sectors, two in mirror sectors. A left-looking
// block elimination generates A_ij from the surface only when it is needed.
// V_ij = A_ij - sum_{k<min(i,j)} V_ik X_kj, D_i = V_ii
// X_ij = D_i^{-1} V_ij (j>i), Y_i = D_i^{-1}(B_i-sum_{k<i} V_ik Y_k).
// Only one lower row is retained. The upper factors and the reduced right
// sides live in RAM or anonymous temporary files until back substitution.
// Pivot choices are restricted to each D_i, as in the two-way Schur solve.
template<class T>
SchurCost block_project(CudaSolver<T>& g,const Near& near,const Basis& basis,
                        const std::vector<int>& ids,int mirror,Matrix<T>& extra,
                        Matrix<T>& result,bool mixed,int cap,Staging& pool,PlaneIO* stream=nullptr) {
    using Element=ComplexPair<typename T::value_type>;
    using G=typename CudaSolver<T>::G;
    const auto parts=slabs(near.mesh.n,mirror);
    const int count=parts.size(),d=parts[0].rows();
    const int q=int(ids.size()),cols=stream?stream->columns:q+extra.nc;
    if(stream && (q || !std::is_same_v<T,C> || extra.nc))
        throw std::invalid_argument("streamed probes need a separate FP32 solve");
    // q == 0 is the plane-wave-only path. All RHS are then provided
    // in extra or by the stream. No spherical basis or T is constructed.
    if((q && !g.host_waves) || result.nr!=0 || result.nc!=0 || extra.nr!=near.mesh.n*(mirror?4:8) ||
       pool.used || pool.disk || cols<1 || cap<1)
        throw std::invalid_argument("invalid block LU inputs");
    g.release_arrays();
    size_t base=0;
    if(q) {
        const auto shape=g.host_waves->shape;
        base=shape.bytes()-shape.pairs()*shape.n*sizeof(double);
    }
    const size_t square=size_t(d)*d;
    const size_t free=g.available_bytes(),reserve=384ULL<<20;
    const size_t need=3*square*sizeof(T)+base+reserve;
    if(free<need+sizeof(T)*d) throw std::runtime_error("insufficient free GPU memory for three LU tiles");
    int width=int(std::min<size_t>({size_t(cap),size_t(d),(free-need)/(sizeof(T)*d)}));
    if(width>64) width=width/32*32;
    g.smallest_tile=g.smallest_tile?std::min(g.smallest_tile,width):width;
    // When q is just larger than d, processing the complete panel avoids
    // downloading the same left factors twice. At most two allocations
    // survive a pivot swap, so reserve the slack for both.
    const size_t extra_bytes=sizeof(T)*d*size_t(std::max(0,cols-d));
    const int span_rhs=need+sizeof(T)*d*width+2*extra_bytes<=free?cols:d;
    const double entered=seconds();
    std::cout<<"block LU "<<count<<" parts up to "<<d<<" rows, width "<<width<<" modes "<<q
             <<" RHS panel "<<span_rhs<<std::endl;
    SchurCost cost;
    using Block=std::unique_ptr<Saved<T>>;
    Block x[4][4],y[4];
    auto& buffer=g.window;
    const G one{1,0},zero{0,0},neg{-1,0};
    auto sync=[] {checked(cudaDeviceSynchronize(),"block LU operation");};
    auto store=[&](Saved<T>& item,size_t start,size_t words,bool cross=false) {
        item.template transfer<true>(start,words,buffer,[&](T* host,size_t off,size_t n) {
            if(off>g.b.capacity || n>g.b.capacity-off) throw std::out_of_range("LU result range");
            buffer.get(host,g.b.ptr+off,n);
            if(!cross) return;
            double top=0.;
            int bad=0;
            #pragma omp parallel for reduction(max:top,bad) if(n>65536)
            for(size_t j=0;j<n;++j) {
                const double z=std::norm(Z(host[j]));
                if(!std::isfinite(z)) bad=1;
                top=std::max(top,z);
            }
            if(bad) throw std::runtime_error("nonfinite upper block");
            cost.largest_cross=std::max(cost.largest_cross,std::sqrt(top));
        });
    };
    auto load=[&](Saved<T>& item,size_t start,size_t words,DeviceBuffer<T>& dst) {
        dst.reserve(words);
        item.template transfer<false>(start,words,buffer,[&](const T* host,size_t off,size_t n) {
            buffer.send(dst.ptr+off,host,n);
        });
    };
    auto gemm=[&](bool adj,int rows,int columns,int inner,const G& alpha,
                  const T* a,const T* b,const G& beta,T* c,int ld) {
        const auto trans=adj?CUBLAS_OP_C:CUBLAS_OP_N;
        const int lda=adj?inner:rows;
        if constexpr(CudaSolver<T>::single)
            checked(cublasCgemm(g.ctx.blas,trans,CUBLAS_OP_N,rows,columns,inner,
                                &alpha,reinterpret_cast<const G*>(a),lda,
                                reinterpret_cast<const G*>(b),inner,
                                &beta,reinterpret_cast<G*>(c),ld),"block GEMM");
        else
            checked(cublasZgemm(g.ctx.blas,trans,CUBLAS_OP_N,rows,columns,inner,
                                &alpha,reinterpret_cast<const G*>(a),lda,
                                reinterpret_cast<const G*>(b),inner,
                                &beta,reinterpret_cast<G*>(c),ld),"block ZGEMM");
    };
    // Update g.b with a full left tile and streamed columns of the right.
    const Saved<T>* previous=nullptr;
    auto subtract=[&](Saved<T>& left,Saved<T>& right,int n,int k,int first,int total) {
        if(previous!=&left) load(left,0,size_t(n)*k,g.obs);
        previous=&left;
        for(int j=0;j<total;j+=width) {
            const int z=std::min(width,total-j);
            load(right,size_t(first+j)*k,size_t(z)*k,g.t);
            gemm(false,n,z,k,neg,g.obs.ptr,g.t.ptr,one,g.b.ptr+size_t(j)*n,n);
        }
        g.record_peak();
    };
    auto build=[&](Slab rows,Slab cols_part) {
        g.b.reserve(size_t(rows.rows())*cols_part.rows());
        const int end=rows.first+rows.count;
        for(int first=rows.first;first<end;) {
            int last;
            if(g.groups) last=g.upload_group(near,rows,cols_part,mirror,first,end,128ULL<<20);
            else {
                last=g.resident?end:first;
                size_t bytes=0;
                while(last<end) {
                    size_t add=18*sizeof(DeviceImage);
                    for(const auto& item:near.rows[last]) add+=item.weights.bytes();
                    if(first<last && bytes+add>(128ULL<<20)) break;
                    bytes+=add;
                    ++last;
                }
                g.upload(near,first,last);
            }
            launch_submatrix(g.geometry,basis.s,basis.h,mirror,rows,cols_part,
                             reinterpret_cast<Element*>(g.b.ptr),mixed);
            checked(cudaGetLastError(),"assemble LU tile");
            g.record_peak();
            first=last;
        }
        sync();
    };
    auto start=seconds();
    if(q) {
        std::vector<Mode> modes;
        for(int id:ids) modes.push_back(basis.waves[id]);
        g.modes.put(modes.data(),modes.size());
        g.upload_waves(*g.host_waves,false);
    }
    cost.waves+=seconds()-start;
    for(int i=0;i<count;++i) {
        const Slab part=parts[i];
        const int n=part.rows(),row=4*part.offset(near.mesh.n);
        previous=nullptr;
        Block v[4];
        for(int j=0;j<count;++j) {
            const int m=parts[j].rows();
            start=seconds();
            build(part,parts[j]);
            cost.assembly+=seconds()-start;
            start=seconds();
            for(int k=0;k<std::min(i,j);++k)
                subtract(*v[k],*x[k][j],n,parts[k].rows(),0,m);
            if(j==i) {
                std::swap(g.a.ptr,g.b.ptr);
                std::swap(g.a.capacity,g.b.capacity);
                g.decompose(n);
                g.record_peak();
                g.workspace.release();
            } else {
                if(j>i) g.substitute(n,m);
                auto& slot=j<i?v[j]:x[i][j];
                slot=std::make_unique<Saved<T>>(pool,size_t(n)*m);
                store(*slot,0,slot->count,j>i);
            }
            cost.solve+=seconds()-start;
        }
        start=seconds();
        y[i]=std::make_unique<Saved<T>>(pool,size_t(n)*cols);
        cost.solve+=seconds()-start;
        for(int j=0;j<cols;j+=span_rhs) {
            const int z=std::min(span_rhs,cols-j),physical=std::max(0,std::min(q-j,z));
            start=seconds();
            g.b.reserve(size_t(n)*z);
            if(physical) {
                launch_subwaves(g.waves,mirror,part,physical,g.modes.ptr+j,
                                reinterpret_cast<Element*>(g.b.ptr),true);
                checked(cudaGetLastError(),"LU incident waves");
            }
            if(stream) stream->emit(i,j,z,g.b.ptr);
            else if(z>physical) {
                const int probe=j+physical-q;
                checked(cudaMemcpy2D(g.b.ptr+size_t(n)*physical,n*sizeof(T),extra.col(probe)+row,
                        extra.nr*sizeof(T),n*sizeof(T),z-physical,cudaMemcpyHostToDevice),"LU probes");
            }
            sync();
            cost.waves+=seconds()-start;
            start=seconds();
            for(int k=0;k<i;++k)
                subtract(*v[k],*y[k],n,parts[k].rows(),j,z);
            g.substitute(n,z);
            store(*y[i],size_t(n)*j,size_t(n)*z);
            cost.solve+=seconds()-start;
        }
        std::cout<<"LU row "<<i+1<<"/"<<count<<" max |X| "<<cost.largest_cross
                 <<" memory MiB "<<pool.peak/1048576.<<" scratch MiB "<<pool.disk_peak/1048576.
                 <<" elapsed "<<seconds()-entered<<std::endl;
    }
    start=seconds();
    g.release_geometry();
    for(int i=count-1;i>=0;--i) {
        previous=nullptr;
        const int n=parts[i].rows(),row=4*parts[i].offset(near.mesh.n);
        if(i==count-1 && !extra.nc && !stream) continue;
        for(int j=0;j<cols;j+=span_rhs) {
            const int z=std::min(span_rhs,cols-j);
            load(*y[i],size_t(n)*j,size_t(n)*z,g.b);
            for(int k=i+1;k<count;++k)
                subtract(*x[i][k],*y[k],n,parts[k].rows(),j,z);
            if(stream) stream->save(i,j,z,g.b.ptr);
            else if(j+z>q) {
                const int start_col=std::max(j,q);
                checked(cudaMemcpy2D(extra.col(start_col-q)+row,extra.nr*sizeof(T),
                      g.b.ptr+size_t(n)*(start_col-j),n*sizeof(T),n*sizeof(T),
                      j+z-start_col,cudaMemcpyDeviceToHost),"download LU probes");
            }
            if(i+1<count) store(*y[i],size_t(n)*j,size_t(n)*z);
        }
        for(int k=i+1;k<count;++k) x[i][k].reset();
    }
    // Reuse the last factor allocation for output columns.
    std::swap(g.a.ptr,g.t.ptr);
    std::swap(g.a.capacity,g.t.capacity);
    g.a.release();
    sync();
    cost.solve+=seconds()-start;

    if(!q) {
        g.release_arrays();
        return cost;
    }
    // Project successive current columns, summing all subdomains on GPU.
    start=seconds();
    result=Matrix<T>(q,q);
    const int span=std::min<int>(q,std::min<size_t>(d,std::max<size_t>(1,square/q)));
    for(int j=0;j<q;j+=span) {
        const int z=std::min(span,q-j);
        g.t.reserve(size_t(q)*z);
        for(int k=0;k<count;++k) {
            const int n=parts[k].rows();
            load(*y[k],size_t(n)*j,size_t(n)*z,g.b);
            g.combine(g.b.ptr,n,j,z,4*parts[k].offset(near.mesh.n));
            for(int u=0;u<q;u+=width) {
                const int len=std::min(width,q-u);
                g.obs.reserve(size_t(n)*len);
                launch_subwaves(g.waves,mirror,parts[k],len,g.modes.ptr+u,
                                reinterpret_cast<Element*>(g.obs.ptr),false);
                checked(cudaGetLastError(),"LU observation waves");
                gemm(true,len,z,n,one,g.obs.ptr,g.b.ptr,k?one:zero,g.t.ptr+u,q);
            }
            g.record_peak();
        }
        buffer.get(result.col(j),g.t.ptr,size_t(q)*z);
    }
    g.release_arrays();
    cost.projection=seconds()-start;
    return cost;
}
} // namespace prism
