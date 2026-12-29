// General-boundary row streaming. Included after the CUDA wave and
// residual helpers. Only normalized upper blocks and Y reside on host.
#pragma once
#include <cstdlib>
#include <future>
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
            // stripes. Touch pages in parallel before pinning.
            if(register_pages) {
                const size_t len=bytes();
                void* raw=mmap(nullptr,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
                if(raw!=MAP_FAILED) {
                    auto ptr=static_cast<unsigned char*>(raw);
                    madvise(raw,len,MADV_HUGEPAGE);
                    constexpr size_t step=2<<20;
                    #pragma omp parallel for schedule(static) if(len>=8*step)
                    for(size_t p=0;p<len;p+=step) {
                        // Private anonymous memory is already zeroed. First
                        // touch each physical page, also when THP is absent.
                        for(size_t j=p;j<std::min(p+step,len);j+=4096)ptr[j]=0;
                    }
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
    size_t pinned=0,pin_limit=0,registered=0,prefetched=0,drained=0;
    size_t upper=0,uploaded=0,downloaded=0;
    int gauss_width=0;
    bool gauss_project=false,gauss_back=false,gauss_tri=false;
    size_t cached=0,cached_rows=0,saved_upload=0,saved_download=0;
};

// The diagonal and RHS slots are both idle during left-looking updates.
// Fill them in turn, retaining the usual default-stream GEMM ordering.
// Only the copy stream touches the packed transfer window during overlapped
// transfers. At the end of each stripe the packed data is fully drained.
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
                          const C* left,const C* right,C* dest,bool tensor_update,int ldr=0) {
    if(!ldr)ldr=k;
    auto l=reinterpret_cast<const cuComplex*>(left);
    auto r=reinterpret_cast<const cuComplex*>(right);
    auto d=reinterpret_cast<cuComplex*>(dest);
    if(tensor_update) {
        int block=tensor::width(ldr);
        if(g.workspace.capacity*sizeof(cuComplex)<tensor::bytes(std::max(m,n),block))block=128;
        if(g.workspace.capacity*sizeof(cuComplex)<tensor::bytes(std::max(m,n),block))
            throw std::runtime_error("insufficient block update scratch");
        for(int p=0;p<k;p+=block)
            compensated_update(g.ctx.blas,m,n,std::min(block,k-p),l+size_t(p)*m,
                               r+p,m,d,g.workspace.ptr,g.info.ptr,ldr);
    } else {
        const cuComplex minus{-1.f,0.f};
        checked(cublasCgemm(g.ctx.blas,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&minus,l,m,r,ldr,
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
    const bool async_pin=time.pin_limit && stream_option("BEM_STREAM_ASYNC_PIN");
    int device=0;
    if(async_pin)checked(cudaGetDevice(&device),"stream device");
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
    DeviceBuffer<unsigned char> cached_rhs;
    auto peak=[&](size_t transient=0) {
        const auto words=stripe.capacity+g.a.capacity+g.b.capacity+g.obs.capacity+
                         g.t.capacity+g.workspace.capacity;
        g.peak=std::max(g.peak,sizeof(C)*words+sizeof(int)*(g.info.capacity+g.piv.capacity)+
                       g.geometry_bytes()+transient+stage.capacity+sizeof(int)*status.capacity+
                       cached_rhs.capacity);
    };
    auto upload=[&](DeviceBuffer<C>& to,const unsigned char* data,size_t items,
                    cudaStream_t stream=nullptr,size_t offset=0) {
        to.reserve(offset+items);
        const double tic=seconds();
        auto send=[&](unsigned char* dst,const unsigned char* src,size_t len) {
            if(!stream)channel.send(dst,src,len);
            else {
                checked(cudaMemcpyAsync(dst,src,len,cudaMemcpyHostToDevice,stream),"prefetch row");
                channel.sent+=len;
                time.prefetched+=len;
            }
        };
        if(!packed)send(reinterpret_cast<unsigned char*>(to.ptr+offset),data,items*sizeof(C));
        else for(size_t k=0;k<items;k+=cells) {
            const size_t batch=std::min(cells,items-k);
            send(stage.ptr,data+22*k/4,22*batch/4);
            unpack_rows(stage.ptr,to.ptr+offset+k,int(batch),stream);
        }
        const double dt=seconds()-tic;
        time.transfer+=dt;
        time.send+=dt;
    };
    auto verify_packed=[&]() {
        int flag=0;
        status.get(&flag,1);
        if(flag)throw std::runtime_error("row exceeds 22-bit range, use --stream-bits 32");
    };
    auto save=[&](unsigned char* dst,size_t items,bool cached=false,const C* rhs=nullptr) {
        const double tic=seconds();
        const C* src=rhs?rhs:g.b.ptr;
        cudaStream_t stream=rhs?prefetch.copy:nullptr;
        auto download=[&](unsigned char* out,const unsigned char* data,size_t bytes) {
            if(!stream)channel.get(out,data,bytes);
            else {
                checked(cudaMemcpyAsync(out,data,bytes,cudaMemcpyDeviceToHost,stream),"drain upper row");
                channel.received+=bytes;
                time.drained+=bytes;
            }
        };
        if(!packed) {
            if(cached)checked(cudaMemcpyAsync(dst,src,items*sizeof(C),cudaMemcpyDeviceToDevice),
                              "cache solution row");
            else download(dst,reinterpret_cast<const unsigned char*>(src),items*sizeof(C));
        }
        else {
            for(size_t k=0;k<items;k+=cells) {
                const size_t batch=std::min(cells,items-k);
                auto* out=dst+22*k/4;
                pack_rows(src+k,cached?out:stage.ptr,int(batch),status.ptr,stream);
                if(!cached)download(out,stage.ptr,22*batch/4);
            }
            if(!stream)verify_packed();
        }
        const double dt=seconds()-tic;
        time.transfer+=dt;
        time.get+=dt;
    };
    const size_t square=size_t(w)*w;
    const bool gauss=g.fast && w>=8192 && stream_option("BEM_STREAM_GAUSS");
    if(gauss)time.gauss_width=w>=10240?3072:2048;
    time.gauss_project=g.fast && w>=8192 && q<=65535 && stream_option("BEM_STREAM_GAUSS_PROJECT");
    time.gauss_back=g.fast && w>=10240 && q<=65535 && stream_option("BEM_STREAM_GAUSS_BACK");
    const bool gauss_tri=g.fast && w>=8192 && stream_option("BEM_STREAM_GAUSS_TRI");
    stripe.reserve(size_t(w)*(n+q));
    g.a.reserve(square);
    g.b.reserve(square);
    for(int i=0;i<count;++i) {
        const int start=i*w,m=std::min(n-start,w),end=start+m;
        // Register only this stripe, in parallel with its assembly and LU.
        // A new CPU thread must use the solver's CUDA device and thread budget.
        const int cols=n-end+q,bits=job.stream_bits,threads=job.threads;
        const size_t budget=time.pin_limit-time.pinned;
        std::future<HostStripe> pending;
        if(async_pin && size_t(m)*cols*bits/4<=budget)
            pending=std::async(std::launch::async,[=]() {
                checked(cudaSetDevice(device),"register stripe device");
                omp_set_num_threads(std::min(threads,2));
                return HostStripe(m,cols,bits,budget,register_pages);
            });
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
            // In three-product mode both prefetch slots fit in g.b.
            // The whole diagonal buffer is available for the three tiles.
            const int panel=gauss?w/2:w;
            for(int j=0;j<row.nc;j+=panel) {
                const int z=std::min(panel,row.nc-j);
                auto& next=slot && !gauss?g.a:g.b;
                const size_t off=gauss && slot?size_t(panel)*w:0;
                if(overlap)
                    checked(cudaStreamWaitEvent(prefetch.copy,prefetch.used[slot],0),"wait for row slot");
                upload(next,row.col(j),size_t(z)*w,overlap?prefetch.copy:nullptr,off);
                if(overlap) {
                    checked(cudaEventRecord(prefetch.ready,prefetch.copy),"record row ready");
                    checked(cudaStreamWaitEvent(nullptr,prefetch.ready,0),"wait for row upload");
                }
                C* dest=stripe.ptr+size_t(pos+j)*m;
                if(gauss)gauss_update(g.ctx.blas,m,z,w,reinterpret_cast<const cuComplex*>(left),
                            reinterpret_cast<const cuComplex*>(next.ptr+off),w,reinterpret_cast<cuComplex*>(dest),
                            g.a.ptr,sizeof(C)*square,g.info.ptr,time.gauss_width);
                else stream_update(g,m,z,w,left,next.ptr,dest,g.fast);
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
        if(pending.valid())host.push_back(pending.get());
        else host.emplace_back(m,cols,bits,budget,register_pages);
        time.alloc+=seconds()-before;
        auto& current=host.back();
        if(current.pinned())time.pinned+=current.bytes();
        if(current.registered())time.registered+=current.bytes();
        time.upper+=current.bytes();
        // The unprocessed part of this stripe already contains the upper
        // columns. Solve each panel in place so the previous panel remains
        // immutable until the separate pack/download stream has read it.
        const bool drain=prefetch.copy && current.pinned();
        for(int j=0;j<current.nc;j+=m) {
            const int z=std::min(m,current.nc-j);
            C* input=stripe.ptr+size_t(end+j)*m;
            if(drain) {
                const bool use_tri=gauss_tri && m>2048 && z>=2048;
                g.substitute(m,z,false,input,use_tri);
                time.gauss_tri|=use_tri;
                checked(cudaEventRecord(prefetch.ready,nullptr),"record normalized upper panel");
                checked(cudaStreamWaitEvent(prefetch.copy,prefetch.ready,0),"wait for normalized panel");
                save(current.col(j),size_t(m)*z,false,input);
            } else {
                checked(cudaMemcpy(g.b.ptr,input,sizeof(C)*size_t(m)*z,
                                   cudaMemcpyDeviceToDevice),"copy block columns");
                g.substitute(m,z);
                save(current.col(j),size_t(m)*z);
            }
        }
        if(drain) {
            const double tic=seconds();
            checked(cudaStreamSynchronize(prefetch.copy),"finish upper row");
            if(packed)verify_packed();
            const double dt=seconds()-tic;
            time.transfer+=dt;
            time.get+=dt;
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
    // The front stripe and diagonal have expired. Reuse only the slack
    // left by the two full wave panels, left factor and projection. Never
    // spend the quadrature reserve or rely on reclaiming library workspace.
    const size_t front=size_t(w)*(n+q)+2*square,back=size_t(w+q)*(w+q);
    if(job.rhs_cache>sizeof(C)*(front>back?front-back:0))
        throw std::invalid_argument("solution cache exceeds released workspace");
    if(job.rhs_cache) {
        g.a.reserve(square);
        g.b.reserve(size_t(w)*q);
        g.obs.reserve(size_t(w)*q);
    }
    std::vector<unsigned char*> solutions(count,nullptr);
    if(job.rhs_cache) {
        const size_t free=g.available_bytes(),reserve=(256ULL<<20)+g.geometry_bytes();
        const size_t limit=std::min(job.rhs_cache,free>reserve?free-reserve:0);
        size_t used=0;
        int first=count;
        for(int i=count-1;i>0;--i) {
            const size_t bytes=size_t(host[i].nr)*q*job.stream_bits/4;
            if(bytes>limit-used)break;
            used+=bytes;
            first=i;
        }
        while(used) {
            auto code=cudaMalloc(reinterpret_cast<void**>(&cached_rhs.ptr),used);
            if(code==cudaSuccess) {
                time.cached=cached_rhs.capacity=used;
                for(int i=first;i<count;++i) {
                    used-=size_t(host[i].nr)*q*job.stream_bits/4;
                    solutions[i]=cached_rhs.ptr+used;
                    ++time.cached_rows;
                }
                break;
            }
            if(code!=cudaErrorMemoryAllocation)checked(code,"reserve solution cache");
            cudaGetLastError();
            used-=size_t(host[first++].nr)*q*job.stream_bits/4;
        }
    }
    // Restore incident solutions back to front and accumulate P_i X_i.
    // Once a solution is known it replaces the stored Y_i in host memory.
    std::future<void> releasing;
    // Disjoint columns in the existing left buffer let the copy engine
    // run ahead of substitution. Keep every GEMM reduction boundary and
    // the full, possibly ragged, leading dimension of the right operand.
    const bool pipeline=g.fast && prefetch.copy && time.pinned==time.upper &&
                        stream_option("BEM_STREAM_BACK_PREFETCH");
    const int chunk=time.gauss_back?2048:1024;
    if(pipeline || time.gauss_project || time.gauss_back)g.a.reserve(square);
    for(int i=count-1;i>=0;--i) {
        auto& row=host[i];
        const int start=i*w,m=row.nr;
        auto* y=row.col(row.nc-q);
        auto before=seconds();
        upload(g.b,y,size_t(m)*q);
        for(int j=i+1;j<count;++j) {
            auto& past=host[j];
            const int k=past.nr,offset=j*w-(start+m);
            if(!pipeline && !time.gauss_back)upload(g.a,row.col(offset),size_t(m)*k);
            const size_t items=size_t(k)*q;
            const C* solved=nullptr;
            if(solutions[j]) {
                // Use exactly the same stored precision as the host. A
                // fresh, unrounded FP32 solution would change the U22 solve.
                time.saved_upload+=items*job.stream_bits/4;
                if(packed) {
                    for(size_t off=0;off<items;off+=cells)
                        unpack_rows(solutions[j]+22*off/4,g.obs.ptr+off,
                                    int(std::min(cells,items-off)));
                    solved=g.obs.ptr;
                } else solved=reinterpret_cast<const C*>(solutions[j]);
            } else {
                upload(g.obs,past.col(past.nc-q),items);
                solved=g.obs.ptr;
            }
            if(pipeline) {
                checked(cudaEventRecord(prefetch.used[0],nullptr),"release previous left factor");
                checked(cudaStreamWaitEvent(prefetch.copy,prefetch.used[0],0),"wait for left factor");
            }
            const int step=pipeline || time.gauss_back?chunk:k;
            for(int s=0;s<k;s+=step) {
                const int z=std::min(step,k-s);
                const int slot=time.gauss_back?(s/chunk)%2:0;
                const size_t base=time.gauss_back?size_t(chunk)*m*slot:size_t(s)*m;
                if(pipeline) {
                    if(time.gauss_back && s>=2*chunk)
                        checked(cudaStreamWaitEvent(prefetch.copy,prefetch.used[slot],0),"wait for left slot");
                    upload(g.a,row.col(offset+s),size_t(m)*z,prefetch.copy,base);
                    checked(cudaEventRecord(prefetch.ready,prefetch.copy),"record left factor");
                    checked(cudaStreamWaitEvent(nullptr,prefetch.ready,0),"wait for left upload");
                } else if(time.gauss_back)upload(g.a,row.col(offset+s),size_t(m)*z,nullptr,base);
                if(time.gauss_back) {
                    const size_t first=size_t(m)*2*chunk;
                    if(q>65535)throw std::runtime_error("invalid Gauss back width");
                    gauss_update(g.ctx.blas,m,q,z,g.raw(g.a)+base,
                                 reinterpret_cast<const cuComplex*>(solved)+s,k,g.raw(g.b),g.a.ptr+first,
                                 (square-first)*sizeof(C),g.info.ptr,chunk);
                    if(pipeline)
                        checked(cudaEventRecord(prefetch.used[slot],nullptr),"release left slot");
                    continue;
                }
                // The right operand may be much wider than the row block.
                for(int p=0;p<q;p+=w)
                    stream_update(g,m,std::min(w,q-p),z,g.a.ptr+size_t(m)*s,
                                  solved+size_t(k)*p+s,g.b.ptr+size_t(m)*p,g.fast,k);
            }
        }
        if(solutions[i]) {
            save(solutions[i],size_t(m)*q,true);
            time.saved_download+=size_t(m)*q*job.stream_bits/4;
        } else if(i)save(y,size_t(m)*q);
        if(job.check<0) {
            checked(cudaMemcpy2D(b.col(0)+start,n*sizeof(C),g.b.ptr,m*sizeof(C),
                                  m*sizeof(C),q,cudaMemcpyDeviceToHost),"download solution for audit");
            channel.received+=size_t(m)*q*sizeof(C);
        } else capture(compressed,g.b.ptr,start,m);
        time.back+=seconds()-before;
        // After the final solution has been captured no DMA or solver
        // touches the host stripes. Join before allocating the CPU T matrix.
        if(i==0 && async_pin && time.pinned)
            releasing=std::async(std::launch::async,[device,rows=std::move(host)]() mutable {
                checked(cudaSetDevice(device),"release stripe device");
                rows.clear();
            });
        before=seconds();
        prepare_modes(job,mesh,g,q,q,start/4,m/4);
        dense_waves(g.waves,q,g.modes.ptr,nullptr,g.obs.ptr,false);
        time.waves+=seconds()-before;
        before=seconds();
        if(time.gauss_project)
            gauss_update(g.ctx.blas,q,q,m,g.raw(g.obs),g.raw(g.b),m,g.raw(g.t),g.a.ptr,
                         sizeof(C)*square,g.info.ptr,768,true);
        else checked(cublasCgemm(g.ctx.blas,CUBLAS_OP_C,CUBLAS_OP_N,q,q,m,&tensor::one,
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
    if(releasing.valid())releasing.get();
    else host.clear();
    time.release=seconds()-drop;
    const double before=seconds();
    t=Matrix<C>(q,q);
    g.t.get(t.raw(),t.data.size());
    time.projection+=seconds()-before;
    g.release_arrays();
    return time;
}
} // namespace prism::facets
