#pragma once
#include "schur.hpp"
#include "lu_transfer.hpp"
#include "lu_triangular.hpp"
#include <functional>

namespace prism {
template<class T>
void launch_upper_norm(const ComplexPair<T>*,size_t,void*);

// Optional plane-wave I/O for large direct quadratures. Only slab-sized
// panels are exchanged. The T-matrix path never references these callbacks.
struct PlaneIO {
    int columns;
    std::function<void(int,int,int,void*)> emit;
    std::function<void(int,int,int,const void*)> save;
    bool interpolated=false;
};

// By default four block rows in complex sectors, two in mirror sectors.
// The economy path can split each side more finely. A left-looking
// block elimination generates A_ij from the surface only when it is needed.
// V_ij = A_ij - sum_{k<min(i,j)} V_ik X_kj, D_i = V_ii
// X_ij = D_i^{-1} V_ij (j>i), Y_i = D_i^{-1}(B_i-sum_{k<i} V_ik Y_k).
// Retain only the current lower row. The Y slabs stay on device when
// possible. Uncached factors and solutions use RAM / anonymous files.
// Pivot choices are restricted to each D_i, as in the two-way Schur solve.
template<class T>
SchurCost block_project(CudaSolver<T>& g,const Near& near,const Basis& basis,
                        const std::vector<int>& ids,int mirror,Matrix<T>& extra,
                        Matrix<T>& result,bool mixed,int cap,Staging& pool,
                        const LuOptions& options,LuMetrics& stats,PlaneIO* stream=nullptr,
                        int divisions=2) {
    using Element=ComplexPair<typename T::value_type>;
    using G=typename CudaSolver<T>::G;
    if(divisions!=2 && (stream || !options.economy))
        throw std::invalid_argument("adaptive slabs require economy storage without a plane-wave stream");
    const auto parts=slabs(near.mesh.n,mirror,divisions);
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
    const int width=int(lu_panel_width(d,std::min<size_t>(cap,(free-need)/(sizeof(T)*d))));
    g.smallest_tile=g.smallest_tile?std::min(g.smallest_tile,width):width;
    // When q is just larger than d, processing the complete panel avoids
    // downloading the same left factors twice. At most two allocations
    // survive a pivot swap, so reserve the slack for both.
    const size_t extra_bytes=sizeof(T)*d*size_t(std::max(0,cols-d));
    const bool wide=2*extra_bytes<=free-need-sizeof(T)*d*width;
    const int span_rhs=options.economy?
        (q && wide?int(spherical_span(d,cols,options.vram/sizeof(T))):std::min(cols,d)):
        (wide?cols:d);
    const size_t charged=options.economy && span_rhs>d?2*extra_bytes:0;
    const double entered=seconds();
    std::cout<<"block LU "<<count<<" parts up to "<<d<<" rows, width "<<width<<" modes "<<q
             <<" RHS panel "<<span_rhs<<std::endl;
    SchurCost cost;
    using Block=std::unique_ptr<Saved<T>>;
    struct Tile {
        Block host;
        T* device=nullptr;
    };
    std::vector<std::vector<Tile>> x(count);
    for(auto& row:x) row.resize(count);
    std::vector<Tile> y(count),v(count);
    const bool three=options.three_m(d,CudaSolver<T>::single,mixed);
    // Interpolation compares nearly cancelling combinations of independent
    // incident solutions. Rounding the common factorization affects all beams
    // coherently, while a 3M product on their currents can spoil that check.
    const bool three_rhs=three && !(stream && stream->interpolated);
    auto& buffer=g.window;
    const G one{1,0},zero{0,0},neg{-1,0};
    auto sync=[] {checked(cudaDeviceSynchronize(),"block LU operation");};
    auto store=[&](Saved<T>& item,size_t start,size_t words) {
        item.template transfer<true>(start,words,buffer,[&](T* host,size_t off,size_t n) {
            if(off>g.b.capacity || n>g.b.capacity-off) throw std::out_of_range("LU result range");
            buffer.get(host,g.b.ptr+off,n);
        });
    };
    auto gemm=[&](bool adj,bool use_three,int rows,int columns,int inner,const G& alpha,
                  const T* a,const T* b,const G& beta,T* c,int ld) {
        const auto trans=adj?CUBLAS_OP_C:CUBLAS_OP_N;
        const int lda=adj?inner:rows;
        if constexpr(CudaSolver<T>::single)
            checked((use_three&&!adj?cublasCgemm3m:cublasCgemm)(g.ctx.blas,trans,CUBLAS_OP_N,rows,columns,inner,
                                &alpha,reinterpret_cast<const G*>(a),lda,
                                reinterpret_cast<const G*>(b),inner,
                                &beta,reinterpret_cast<G*>(c),ld),"block GEMM");
        else
            checked(cublasZgemm(g.ctx.blas,trans,CUBLAS_OP_N,rows,columns,inner,
                                &alpha,reinterpret_cast<const G*>(a),lda,
                                reinterpret_cast<const G*>(b),inner,
                                &beta,reinterpret_cast<G*>(c),ld),"block ZGEMM");
    };
    auto start=seconds();
    if(q) {
        std::vector<Mode> modes;
        for(int id:ids) modes.push_back(basis.waves[id]);
        g.modes.put(modes.data(),modes.size());
        g.upload_waves(*g.host_waves,false);
    }
    cost.waves+=seconds()-start;

    // Reserve the non-optional arrays before choosing the cache. Neither
    // a concurrent GPU job nor a fragmented heap should force a larger
    // cache than can fit. Keep room for cuSOLVER and streamed quadrature.
    start=seconds();
    const size_t span_words=size_t(d)*std::max(d,span_rhs);
    g.a.reserve(span_words);
    g.b.reserve(span_words);
    g.obs.reserve(square);
    g.t.reserve(size_t(d)*width);
    DeviceBuffer<T> cache;
    LuLayout layout;
    if(options.vram) {
        const size_t space=g.available_bytes(),headroom=(768ULL<<20)+(g.resident?0:(256ULL<<20));
        size_t budget=std::min(options.vram-charged,space>headroom?space-headroom:0)/sizeof(T);
        while(budget) {
            layout=lu_layout(count,d,cols,width,span_rhs,budget,buffer.pinned!=nullptr);
            if(!layout.words()) break;
            auto status=cudaMalloc(reinterpret_cast<void**>(&cache.ptr),layout.words()*sizeof(T));
            if(status==cudaSuccess) {cache.capacity=layout.words();break;}
            if(status!=cudaErrorMemoryAllocation) checked(status,"allocate optional LU cache");
            cudaGetLastError();
            budget=layout.words()/2;
            layout={};
        }
    }
    for(int k=0;k<layout.rights;++k) y[k].device=cache.ptr+size_t(k)*d*cols;
    T* lower=cache.ptr ? cache.ptr+layout.right_words : nullptr;
    const bool all_lower=layout.lower==count-1;
    if(all_lower) v[0].device=g.obs.ptr;
    for(int k=int(all_lower);k<layout.lower;++k)
        v[k].device=lower+size_t(k-int(all_lower))*square;
    int slot=0;
    for(int i=0;i<count;++i) for(int j=i+1;j<count && slot<layout.upper;++j)
        x[i][j].device=lower+layout.lower_words+size_t(slot++)*square;
    T* alternate=layout.overlap?lower+layout.lower_words+layout.upper_words:nullptr;
    const size_t rhs_words=size_t(d)*cols;
    const int reuse=layout.reuse_lower(count,rhs_words);
    const size_t host_lower=options.economy?
        sizeof(T)*lu_lower_reserve(parts,layout,cols,pool.limit/sizeof(T)):0;
    stats.host_lower=std::max(stats.host_lower,host_lower);
    const bool double_left=layout.overlap && layout.lower_words-reuse*rhs_words>=square;
    LuTransfer<T> transfers(buffer,stats,layout.overlap);
    stats.include(layout,sizeof(T),three,three_rhs);
    LuTriangular triangular;
    auto peak=[&] {g.record_peak(cache.capacity*sizeof(T)+triangular.bytes());};
    auto substitute=[&](int n,int size,T* rhs,bool use_three) {
        if constexpr(CudaSolver<T>::single) {
            if(use_three && n>=1024 && size>=512) {
                triangular.solve(g,n,size,rhs,width);
                ++stats.triangular;
                return;
            }
        }
        g.substitute(n,size,rhs);
    };
    peak();
    std::cout<<"LU cache V "<<layout.lower<<" Y "<<layout.cached_rhs()<<" X "<<layout.upper
             <<" extra MiB "<<cache.capacity*sizeof(T)/1048576.<<" overlap "<<layout.overlap
             <<" 3m "<<three<<" 3m_rhs "<<three_rhs<<" host V bytes "<<host_lower<<std::endl;
    cost.solve+=seconds()-start;

    // Reuse a lower tile in successive updates. After the forward sweep
    // its memory can double-buffer the upload of X during back substitution.
    const Tile* previous=nullptr;
    bool reverse=false;
    auto subtract=[&](Tile& left,Tile& right,T* dst,int n,int k,int first,int total,bool use_three) {
        int ls=-1;
        const T* lhs=left.device;
        if(!lhs) {
            if(reverse && double_left) {
                ls=transfers.acquire(true);
                T* ptr=ls==2?g.obs.ptr:lower;
                transfers.load(*left.host,0,size_t(n)*k,ptr,ls);
                lhs=ptr;
            } else {
                if(previous!=&left) transfers.load(*left.host,0,size_t(n)*k,g.obs.ptr);
                previous=&left;
                lhs=g.obs.ptr;
            }
        }
        for(int j=0;j<total;j+=width) {
            const int z=std::min(width,total-j);
            int rs=-1;
            const size_t offset=size_t(first+j)*k;
            const T* rhs;
            if(right.device) rhs=right.device+offset;
            else {
                if(layout.overlap) rs=transfers.acquire(false);
                T* ptr=rs==1?alternate:g.t.ptr;
                transfers.load(*right.host,offset,size_t(z)*k,ptr,rs);
                rhs=ptr;
            }
            gemm(false,use_three,n,z,k,neg,lhs,rhs,one,dst+size_t(j)*n,n);
            transfers.consumed(rs);
        }
        transfers.consumed(ls);
    };
    auto build=[&](Slab rows,Slab cols_part,T* dst) {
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
                             reinterpret_cast<Element*>(dst),mixed);
            checked(cudaGetLastError(),"assemble LU tile");
            peak();
            first=last;
        }
        sync();
    };
    for(int i=0;i<count;++i) {
        const Slab part=parts[i];
        const int n=part.rows(),row=4*part.offset(near.mesh.n);
        previous=nullptr;
        for(auto& tile:v) tile.host.reset();
        size_t held=host_lower;
        for(int j=0;j<count;++j) {
            const int m=parts[j].rows();
            start=seconds();
            auto& target=j<i?v[j]:x[i][j];
            T* dst=target.device?target.device:g.b.ptr;
            build(part,parts[j],dst);
            cost.assembly+=seconds()-start;
            start=seconds();
            for(int k=0;k<std::min(i,j);++k)
                subtract(v[k],x[k][j],dst,n,parts[k].rows(),0,m,three);
            if(j==i) {
                std::swap(g.a.ptr,g.b.ptr);
                std::swap(g.a.capacity,g.b.capacity);
                g.decompose(n);
                if(three && n>=1024) triangular.prepare(n,g.piv);
                peak();
                g.workspace.release();
            } else {
                if(j>i) {
                    substitute(n,m,dst,three);
                    // g.t is idle between the pivoted solve and the next upload.
                    double top;
                    checked(cudaMemset(g.t.ptr,0,sizeof(double)),"reset LU maximum");
                    launch_upper_norm(reinterpret_cast<const Element*>(dst),size_t(n)*m,g.t.ptr);
                    checked(cudaGetLastError(),"upper block norm");
                    checked(cudaMemcpy(&top,g.t.ptr,sizeof(top),cudaMemcpyDeviceToHost),"read LU maximum");
                    if(!std::isfinite(top)) throw std::runtime_error("nonfinite upper block");
                    cost.largest_cross=std::max(cost.largest_cross,std::sqrt(top));
                }
                if(!target.device) {
                    target.host=std::make_unique<Saved<T>>(pool,size_t(n)*m,j<i?0:held);
                    if(j<i) held-=std::min(held,target.host->cached*sizeof(T));
                    store(*target.host,0,target.host->count);
                }
            }
            cost.solve+=seconds()-start;
        }
        start=seconds();
        if(layout.last && i+1==count) y[i].device=g.b.ptr;
        if(!y[i].device) y[i].host=std::make_unique<Saved<T>>(pool,size_t(n)*cols,held);
        cost.solve+=seconds()-start;
        for(int j=0;j<cols;j+=span_rhs) {
            const int z=std::min(span_rhs,cols-j),physical=std::max(0,std::min(q-j,z));
            start=seconds();
            T* rhs=y[i].device?y[i].device:g.b.ptr;
            if(physical) {
                launch_subwaves(g.waves,mirror,part,physical,g.modes.ptr+j,
                                reinterpret_cast<Element*>(rhs),true);
                checked(cudaGetLastError(),"LU incident waves");
            }
            if(stream) stream->emit(i,j,z,rhs);
            else if(z>physical) {
                const int probe=j+physical-q;
                checked(cudaMemcpy2D(rhs+size_t(n)*physical,n*sizeof(T),extra.col(probe)+row,
                        extra.nr*sizeof(T),n*sizeof(T),z-physical,cudaMemcpyHostToDevice),"LU probes");
            }
            sync();
            cost.waves+=seconds()-start;
            start=seconds();
            for(int k=0;k<i;++k)
                subtract(v[k],y[k],rhs,n,parts[k].rows(),j,z,three_rhs);
            substitute(n,z,rhs,three_rhs);
            if(!y[i].device) store(*y[i].host,size_t(n)*j,size_t(n)*z);
            cost.solve+=seconds()-start;
        }
        std::cout<<"LU row "<<i+1<<"/"<<count<<" max |X| "<<cost.largest_cross
                 <<" memory MiB "<<pool.peak/1048576.<<" scratch MiB "<<pool.disk_peak/1048576.
                 <<" elapsed "<<seconds()-entered<<std::endl;
    }
    start=seconds();
    g.release_geometry();
    for(auto& tile:v) tile.host.reset();
    reverse=true;
    if(layout.last) {
        // The last solution is now owned by g.a. Reuse the retired LU
        // factors as the destination of host-backed solutions in g.b.
        std::swap(g.a.ptr,g.b.ptr);
        std::swap(g.a.capacity,g.b.capacity);
    }
    auto current=[&](int i,int n,int j,int z) {
        const size_t offset=size_t(n)*j;
        if(y[i].device) return y[i].device+offset;
        transfers.load(*y[i].host,offset,size_t(n)*z,g.b.ptr);
        return g.b.ptr;
    };
    for(int i=count-1;i>=0;--i) {
        previous=nullptr;
        const int n=parts[i].rows(),row=4*parts[i].offset(near.mesh.n);
        if(i==count-1 && !extra.nc && !stream) continue;
        if(layout.last && !y[i].device) {
            // Fill the now unused end of the lower cache. The first square
            // remains available for an upload if double_left is enabled.
            const int pos=count-1-i;
            if(pos<=reuse) y[i].device=lower+layout.lower_words-pos*rhs_words;
            else if(i==layout.rights && pos==reuse+1) y[i].device=g.b.ptr;
            if(y[i].device) {
                transfers.load(*y[i].host,0,size_t(n)*cols,y[i].device);
                y[i].host.reset();
                ++stats.reused;
            }
        }
        for(int j=0;j<cols;j+=span_rhs) {
            const int z=std::min(span_rhs,cols-j);
            T* dst=current(i,n,j,z);
            for(int k=i+1;k<count;++k)
                subtract(x[i][k],y[k],dst,n,parts[k].rows(),j,z,three_rhs);
            if(stream) stream->save(i,j,z,dst);
            else if(j+z>q) {
                const int start_col=std::max(j,q);
                checked(cudaMemcpy2D(extra.col(start_col-q)+row,extra.nr*sizeof(T),
                      dst+size_t(n)*(start_col-j),n*sizeof(T),n*sizeof(T),
                      j+z-start_col,cudaMemcpyDeviceToHost),"download LU probes");
            }
            // A pure plane-wave solve consumes row zero here. No earlier
            // row or spherical projection will read it again.
            if((i || q) && i+1<count && !y[i].device) store(*y[i].host,size_t(n)*j,size_t(n)*z);
        }
        for(int k=i+1;k<count;++k) x[i][k].host.reset();
    }
    // g.obs no longer holds a lower tile. Swap its full square with
    // the narrow upload panel to avoid allocating another output buffer.
    sync();
    std::swap(g.obs.ptr,g.t.ptr);
    std::swap(g.obs.capacity,g.t.capacity);
    if(!layout.last) g.a.release();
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
            const T* solution=current(k,n,j,z);
            g.combine(solution,n,j,z,4*parts[k].offset(near.mesh.n));
            for(int u=0;u<q;u+=width) {
                const int len=std::min(width,q-u);
                g.obs.reserve(size_t(n)*len);
                launch_subwaves(g.waves,mirror,parts[k],len,g.modes.ptr+u,
                                reinterpret_cast<Element*>(g.obs.ptr),false);
                checked(cudaGetLastError(),"LU observation waves");
                gemm(true,false,len,z,n,one,g.obs.ptr,solution,k?one:zero,g.t.ptr+u,q);
            }
            peak();
        }
        buffer.get(result.col(j),g.t.ptr,size_t(q)*z);
    }
    g.release_arrays();
    cost.projection=seconds()-start;
    return cost;
}
} // namespace prism
