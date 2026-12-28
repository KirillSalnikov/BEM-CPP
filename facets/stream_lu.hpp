// General-boundary row streaming. Included after the CUDA wave and
// residual helpers. Only normalized upper blocks and Y reside on host.
#pragma once
#include <cstdlib>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace prism::facets {
inline bool stream_option(const char* key) {
    const char* text=std::getenv(key);
    if(!text || !*text || !std::strcmp(text,"0"))return false;
    if(!std::strcmp(text,"1"))return true;
    throw std::invalid_argument(std::string(key)+" must be 0 or 1");
}
// Opt in per solver process. The upper stripes already counted in the
// host memory plan are pinned directly, without a second copy.
inline size_t stream_pin_limit() {
    const char* text=std::getenv("BEM_STREAM_PIN_GIB");
    if(!text || !*text)return 0;
    char* end=nullptr;
    const long gib=std::strtol(text,&end,10);
    if(*end || gib<0 || gib>64)throw std::invalid_argument("BEM_STREAM_PIN_GIB must be 0..64");
    return size_t(gib)<<30;
}

// Every stripe boundary is a complete site (four complex coefficients).
// Only memory used for the normalized upper rows has reduced precision.
struct HostStripe {
    enum Storage { Ordinary, Pinned, Registered };
    struct Release {
        Storage storage;
        size_t length;
        void operator()(unsigned char* ptr) const noexcept {
#ifdef __linux__
            if(storage==Registered) {
                cudaHostUnregister(ptr);
                munmap(ptr,length);
                return;
            }
#endif
            if(storage==Pinned)cudaFreeHost(ptr);
            else delete[] ptr;
        }
    };
    int nr,nc,bits;
    std::unique_ptr<unsigned char[],Release> data;
    HostStripe(int m,int n,int s,size_t budget,bool register_pages):
            nr(m),nc(n),bits(s),data(nullptr,Release{Ordinary,0}) {
        if(bytes()<=budget) {
#ifdef __linux__
            // A private mapping never shares registered pages with other
            // stripes. Touch once per huge page in parallel before pinning.
            if(register_pages) {
                const size_t len=bytes();
                void* raw=mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
                if(raw!=MAP_FAILED) {
                    auto ptr=static_cast<unsigned char*>(raw);
                    madvise(raw,len,MADV_HUGEPAGE);
                    constexpr size_t step=2<<20;
                    #pragma omp parallel for schedule(static) if(len>=8*step)
                    for(size_t p=0;p<len;p+=step)std::memset(ptr+p,0,std::min(step,len-p));
                    const auto status=cudaHostRegister(raw,len,cudaHostRegisterDefault);
                    if(status==cudaSuccess) {
                        data.get_deleter()={Registered,len};
                        data.reset(ptr);
                        return;
                    }
                    munmap(raw,len);
                    if(status!=cudaErrorMemoryAllocation && status!=cudaErrorNotSupported)
                        checked(status,"register upper row stripe");
                    cudaGetLastError();
                }
            }
#else
            (void)register_pages;
#endif
            unsigned char* ptr=nullptr;
            auto status=cudaMallocHost(reinterpret_cast<void**>(&ptr),bytes());
            if(status==cudaSuccess) {
                data.get_deleter().storage=Pinned;
                data.reset(ptr);
                return;
            }
            if(status!=cudaErrorMemoryAllocation && status!=cudaErrorNotSupported)
                checked(status,"pin upper row stripe");
            cudaGetLastError();
        }
        data.reset(new unsigned char[bytes()]);
    }
    bool pinned() const {return data.get_deleter().storage!=Ordinary;}
    bool registered() const {return data.get_deleter().storage==Registered;}
    size_t bytes() const {return size_t(nr)*nc*bits/4;}
    unsigned char* col(int j) const {return data.get()+size_t(j)*nr*bits/4;}
};

struct StreamTimes {
    double assembly=0.,waves=0.,projection=0.,updates=0.,transfer=0.,back=0.;
    double send=0.,get=0.,alloc=0.,release=0.;
    size_t pinned=0,pin_limit=0,registered=0,prefetched=0;
    size_t upper=0,uploaded=0,downloaded=0;
};

// The diagonal and RHS slots are both idle during left-looking updates.
// Fill them in turn, retaining the usual default-stream GEMM ordering.
// Only the copy stream touches the packed transfer window during this phase.
struct RowPrefetch {
    cudaStream_t copy=nullptr;
    cudaEvent_t ready=nullptr,used[2]={};
    RowPrefetch()=default;
    RowPrefetch(const RowPrefetch&)=delete;
    RowPrefetch& operator=(const RowPrefetch&)=delete;
    void start() {
        checked(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking),"row copy stream");
        checked(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"row ready event");
        for(auto& ev:used)
            checked(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming),"row reuse event");
    }
    ~RowPrefetch() {
        if(copy)cudaStreamSynchronize(copy);
        for(auto ev:used)if(ev)cudaEventDestroy(ev);
        if(ready)cudaEventDestroy(ready);
        if(copy)cudaStreamDestroy(copy);
    }
};

// A_ij <- A_ij - A_ik X_kj. The last row block can have fewer
// rows than the right factor. Both leading dimensions are explicit.
inline void stream_update(FacetSolver<C>& g,int m,int n,int k,
                          const C* left,const C* right,C* dest,bool tensor_update) {
    auto l=reinterpret_cast<const cuComplex*>(left);
    auto r=reinterpret_cast<const cuComplex*>(right);
    auto d=reinterpret_cast<cuComplex*>(dest);
    if(tensor_update) {
        int block=tensor::width(k);
        if(g.workspace.capacity*sizeof(cuComplex)<tensor::bytes(std::max(m,n),block))block=128;
        if(g.workspace.capacity*sizeof(cuComplex)<tensor::bytes(std::max(m,n),block))
            throw std::runtime_error("insufficient block update scratch");
        for(int p=0;p<k;p+=block)
            compensated_update(g.ctx.blas,m,n,std::min(block,k-p),l+size_t(p)*m,
                               r+p,m,d,g.workspace.ptr,g.info.ptr,k);
    } else {
        const cuComplex minus{-1.f,0.f};
        checked(cublasCgemm(g.ctx.blas,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&minus,l,m,r,k,
                            &tensor::one,d,m),"row Schur complement");
    }
}

inline StreamTimes stream_project(const Job& job,const Products& mesh,FacetSolver<C>& g,
        int q,Matrix<C>& b,Matrix<C>& t,Matrix<Z>& right,Matrix<Z>& compressed,
        QuadratureStats& stats) {
    const int n=b.nr,w=job.stream;
    if(w<4 || w%4 || w>=n || w>65532 || n!=int(mesh.points.size())*4 || job.tile ||
       !job.order || (job.check<0 && b.nc!=q))
        throw std::invalid_argument("invalid streamed LU block dimensions");
    const int count=(n+w-1)/w;
    StreamTimes time;
    HostWindow<unsigned char> channel;
    const bool packed=job.stream_bits==22;
    const size_t cells=std::min(size_t(8)<<20,size_t(w)*std::max(w,q));
    const size_t window=cells*job.stream_bits/4;
    DeviceBuffer<unsigned char> stage;
    DeviceBuffer<int> status;
    if(packed) {
        stage.reserve(window);
        status.reserve(1);
        checked(cudaMemset(status.ptr,0,sizeof(int)),"initialize compressed row flag");
    }
    time.pin_limit=stream_pin_limit();
    const bool register_pages=stream_option("BEM_STREAM_REGISTER");
    std::vector<HostStripe> host;
    host.reserve(count);
    RowPrefetch prefetch;
    if(time.pin_limit && stream_option("BEM_STREAM_PREFETCH"))prefetch.start();
    if(job.check>0) {
        right=Matrix<Z>(n,2);
        compressed=Matrix<Z>(n,2);
    }
    auto capture=[&](Matrix<Z>& dst,const C* src,int first,int m) {
        const auto z=reduce_device(g,m,q,0,src);
        for(int k=0;k<2;++k)std::copy_n(z.data.data()+size_t(k)*m,m,dst.col(k)+first);
    };
    DeviceBuffer<C> stripe;
    auto peak=[&](size_t transient=0) {
        const auto words=stripe.capacity+g.a.capacity+g.b.capacity+g.obs.capacity+
                         g.t.capacity+g.workspace.capacity;
        g.peak=std::max(g.peak,sizeof(C)*words+sizeof(int)*(g.info.capacity+g.piv.capacity)+
                       g.geometry_bytes()+transient+stage.capacity+sizeof(int)*status.capacity);
    };
    auto upload=[&](DeviceBuffer<C>& to,const unsigned char* data,size_t items,cudaStream_t stream=nullptr) {
        to.reserve(items);
        const double tic=seconds();
        auto send=[&](unsigned char* dst,const unsigned char* src,size_t len) {
            if(!stream)channel.send(dst,src,len);
            else {
                checked(cudaMemcpyAsync(dst,src,len,cudaMemcpyHostToDevice,stream),"prefetch row");
                channel.sent+=len;
                time.prefetched+=len;
            }
        };
        if(!packed)send(reinterpret_cast<unsigned char*>(to.ptr),data,items*sizeof(C));
        else for(size_t k=0;k<items;k+=cells) {
            const size_t batch=std::min(cells,items-k);
            send(stage.ptr,data+22*k/4,22*batch/4);
            unpack_rows(stage.ptr,to.ptr+k,int(batch),stream);
        }
        const double dt=seconds()-tic;
        time.transfer+=dt;
        time.send+=dt;
    };
    auto save=[&](unsigned char* dst,size_t items) {
        const double tic=seconds();
        if(!packed)channel.get(dst,reinterpret_cast<unsigned char*>(g.b.ptr),items*sizeof(C));
        else {
            for(size_t k=0;k<items;k+=cells) {
                const size_t batch=std::min(cells,items-k);
                pack_rows(g.b.ptr+k,stage.ptr,int(batch),status.ptr);
                channel.get(dst+22*k/4,stage.ptr,22*batch/4);
            }
            int flag=0;
            status.get(&flag,1);
            if(flag)throw std::runtime_error("row exceeds 22-bit range, use --stream-bits 32");
        }
        const double dt=seconds()-tic;
        time.transfer+=dt;
        time.get+=dt;
    };
    const size_t square=size_t(w)*w;
    stripe.reserve(size_t(w)*(n+q));
    g.a.reserve(square);
    g.b.reserve(square);
    for(int i=0;i<count;++i) {
        const int start=i*w,m=std::min(n-start,w),end=start+m;
        // One contiguous w-by-(n+q) row stripe. The operator is generated
        // once, including near corrections across all block boundaries.
        auto before=seconds();
        const auto s=build_device_rows(mesh,stripe.ptr,start/4,m/4);
        stats.batches+=s.batches;stats.pairs+=s.pairs;stats.strips+=s.strips;stats.samples+=s.samples;
        stats.far+=s.far;stats.prepare+=s.prepare;stats.integrate+=s.integrate;
        stats.temporary_bytes=std::max(stats.temporary_bytes,s.temporary_bytes);
        peak(s.temporary_bytes);
        time.assembly+=seconds()-before;
        before=seconds();
        prepare_modes(job,mesh,g,q,0,start/4,m/4);
        C* rhs=stripe.ptr+size_t(m)*n;
        dense_waves(g.waves,q,g.modes.ptr,rhs,nullptr,false);
        if(job.check>0)capture(right,rhs,start,m);
        time.waves+=seconds()-before;
        before=seconds();
        if(g.fast) {
            g.info.reserve(1);
            checked(cudaMemset(g.info.ptr,0,sizeof(int)),"reset block update flag");
            g.workspace.reserve(tensor::bytes(w,tensor::width(w))/sizeof(C));
        }
        // Eliminate previous block columns from left to right. Each update
        // includes all remaining columns and the incident vectors.
        // For partially pinned jobs use the synchronous path for this
        // entire step. Both paths share a single packed staging window.
        const bool overlap=prefetch.copy && time.upper==time.pinned;
        int slot=0;
        for(int k=0;k<i;++k) {
            const auto& row=host[k];
            const int pos=(k+1)*w;
            const C* left=stripe.ptr+size_t(k*w)*m;
            for(int j=0;j<row.nc;j+=w) {
                const int z=std::min(w,row.nc-j);
                auto& next=slot?g.a:g.b;
                if(overlap)
                    checked(cudaStreamWaitEvent(prefetch.copy,prefetch.used[slot],0),"wait for row slot");
                upload(next,row.col(j),size_t(z)*w,overlap?prefetch.copy:nullptr);
                if(overlap) {
                    checked(cudaEventRecord(prefetch.ready,prefetch.copy),"record row ready");
                    checked(cudaStreamWaitEvent(nullptr,prefetch.ready,0),"wait for row upload");
                }
                stream_update(g,m,z,w,left,next.ptr,stripe.ptr+size_t(pos+j)*m,g.fast);
                if(overlap) {
                    checked(cudaEventRecord(prefetch.used[slot],nullptr),"release row slot");
                    slot^=1;
                }
            }
        }
        if(g.fast) {
            int flag=0;
            g.info.get(&flag,1);
            if(flag)throw TensorRetry("out of range streamed Schur correction");
        }
        checked(cudaMemcpy(g.a.ptr,stripe.ptr+size_t(m)*start,sizeof(C)*size_t(m)*m,
                           cudaMemcpyDeviceToDevice),"copy diagonal block");
        time.updates+=seconds()-before;
        g.decompose(m);
        peak();
        // Normalize the upper part, including Y_i = D_i^-1 B'_i.
        // No lower block or intermediate T file survives this step.
        before=seconds();
        host.emplace_back(m,n-end+q,job.stream_bits,time.pin_limit-time.pinned,register_pages);
        time.alloc+=seconds()-before;
        auto& current=host.back();
        if(current.pinned())time.pinned+=current.bytes();
        if(current.registered())time.registered+=current.bytes();
        time.upper+=current.bytes();
        for(int j=0;j<current.nc;j+=m) {
            const int z=std::min(m,current.nc-j);
            checked(cudaMemcpy(g.b.ptr,stripe.ptr+size_t(end+j)*m,sizeof(C)*size_t(m)*z,
                               cudaMemcpyDeviceToDevice),"copy block columns");
            g.substitute(m,z);
            save(current.col(j),size_t(m)*z);
        }
    }
    peak();
    stripe.release();g.release_arrays();
    if(g.fast) {
        g.info.reserve(1);
        checked(cudaMemset(g.info.ptr,0,sizeof(int)),"reset backward update flag");
        g.workspace.reserve(tensor::bytes(w,tensor::width(w))/sizeof(C));
    }
    g.t.reserve(size_t(q)*q);
    checked(cudaMemset(g.t.ptr,0,sizeof(C)*size_t(q)*q),"zero projected sum");
    // Restore incident solutions back to front and accumulate P_i X_i.
    // Once a solution is known it replaces the stored Y_i in host memory.
    for(int i=count-1;i>=0;--i) {
        auto& row=host[i];
        const int start=i*w,m=row.nr;
        auto* y=row.col(row.nc-q);
        auto before=seconds();
        upload(g.b,y,size_t(m)*q);
        for(int j=i+1;j<count;++j) {
            auto& past=host[j];
            const int k=past.nr,offset=j*w-(start+m);
            upload(g.a,row.col(offset),size_t(m)*k);
            upload(g.obs,past.col(past.nc-q),size_t(k)*q);
            // The right operand may be much wider than the row block.
            for(int p=0;p<q;p+=w)
                stream_update(g,m,std::min(w,q-p),k,g.a.ptr,g.obs.ptr+size_t(k)*p,
                              g.b.ptr+size_t(m)*p,g.fast);
        }
        if(i)save(y,size_t(m)*q);
        if(job.check<0) {
            checked(cudaMemcpy2D(b.col(0)+start,n*sizeof(C),g.b.ptr,m*sizeof(C),
                                  m*sizeof(C),q,cudaMemcpyDeviceToHost),"download solution for audit");
            channel.received+=size_t(m)*q*sizeof(C);
        } else capture(compressed,g.b.ptr,start,m);
        time.back+=seconds()-before;
        before=seconds();
        prepare_modes(job,mesh,g,q,q,start/4,m/4);
        dense_waves(g.waves,q,g.modes.ptr,nullptr,g.obs.ptr,false);
        time.waves+=seconds()-before;
        before=seconds();
        checked(cublasCgemm(g.ctx.blas,CUBLAS_OP_C,CUBLAS_OP_N,q,q,m,&tensor::one,
                           g.raw(g.obs),m,g.raw(g.b),m,&tensor::one,g.raw(g.t),q),
                "sum block projections");
        checked(cudaDeviceSynchronize(),"block projection");
        time.projection+=seconds()-before;
        peak();
    }
    if(g.fast) {
        int flag=0;
        g.info.get(&flag,1);
        if(flag)throw TensorRetry("out of range streamed back substitution");
    }
    time.updates+=time.back;
    time.uploaded=channel.sent;time.downloaded=channel.received;
    const double drop=seconds();
    host.clear();
    time.release=seconds()-drop;
    const double before=seconds();
    t=Matrix<C>(q,q);
    g.t.get(t.raw(),t.data.size());
    time.projection+=seconds()-before;
    g.release_arrays();
    return time;
}
} // namespace prism::facets
