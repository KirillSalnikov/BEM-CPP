#pragma once
#include "illumination.hpp"
#include "packing.hpp"
#include "source_panels.hpp"
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <iostream>
#include <chrono>
#include <memory>
#include <type_traits>
#include <cstring>

namespace prism {

inline void checked(cudaError_t status,const char* op) {
    if(status!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
inline void checked(cusolverStatus_t status,const char* op) {
    if(status!=CUSOLVER_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op)+": cuSOLVER "+std::to_string(int(status)));
}
inline void checked(cublasStatus_t status,const char* op) {
    if(status!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op)+": cuBLAS "+std::to_string(int(status)));
}

// A single optional pinned window for transfers between the GPU and
// pageable or file-backed LU panels. The same bytes back pread/pwrite.
// Never pin the large panel arrays themselves.
template<class T> struct HostWindow {
    T* pinned=nullptr;
    std::vector<T> spare;
    size_t capacity=0,sent=0,received=0;
    HostWindow()=default;
    HostWindow(const HostWindow&)=delete;
    HostWindow& operator=(const HostWindow&)=delete;
    ~HostWindow() {if(pinned) cudaFreeHost(pinned);}
    void enable(size_t bytes) {
        if(pinned || !bytes || bytes%sizeof(T)) throw std::invalid_argument("invalid pinned window");
        checked(cudaMallocHost(reinterpret_cast<void**>(&pinned),bytes),"allocate pinned LU window");
        capacity=bytes/sizeof(T);
    }
    size_t size() const {return pinned?capacity:spare.size();}
    T* data() {return pinned?pinned:spare.data();}
    void resize(size_t n) {
        if(!pinned) spare.resize(n);
        else if(n>capacity) throw std::out_of_range("LU window too small");
    }
    void send(T* gpu,const T* host,size_t n) {
        sent+=n*sizeof(T);
        while(n) {
            const size_t count=pinned?std::min(n,capacity):n;
            if(pinned && host!=pinned) std::memcpy(pinned,host,count*sizeof(T));
            checked(cudaMemcpy(gpu,pinned?pinned:host,count*sizeof(T),cudaMemcpyHostToDevice),
                    "upload LU data");
            gpu+=count;host+=count;n-=count;
        }
    }
    void get(T* host,const T* gpu,size_t n) {
        received+=n*sizeof(T);
        while(n) {
            const size_t count=pinned?std::min(n,capacity):n;
            checked(cudaMemcpy(pinned?pinned:host,gpu,count*sizeof(T),cudaMemcpyDeviceToHost),
                    "download LU data");
            if(pinned && host!=pinned) std::memcpy(host,pinned,count*sizeof(T));
            gpu+=count;host+=count;n-=count;
        }
    }
};

template<class T> struct DeviceBuffer {
    T *ptr=nullptr;
    size_t capacity=0;
    DeviceBuffer()=default;
    DeviceBuffer(const DeviceBuffer&)=delete;
    DeviceBuffer& operator=(const DeviceBuffer&)=delete;
    ~DeviceBuffer(){if(ptr) cudaFree(ptr);}
    void release() {
        if(ptr) checked(cudaFree(ptr),"release buffer");
        ptr=nullptr;
        capacity=0;
    }
    void reserve(size_t count) {
        if(count<=capacity) return;
        release();
        checked(cudaMalloc(reinterpret_cast<void**>(&ptr),sizeof(T)*count),"allocate GPU buffer");
        capacity=count;
    }
    void put(const T *host,size_t count) {
        reserve(count);
        checked(cudaMemcpy(ptr,host,sizeof(T)*count,cudaMemcpyHostToDevice),"upload");
    }
    void get(T *host,size_t count,size_t off=0) const {
        if(off+count>capacity) throw std::out_of_range("GPU buffer");
        checked(cudaMemcpy(host,ptr+off,sizeof(T)*count,cudaMemcpyDeviceToHost),"download");
    }
};

struct Handles {
    cusolverDnHandle_t solver=nullptr;
    cublasHandle_t blas=nullptr;
    Handles() {
        int id=0;
        checked(cudaGetDevice(&id),"CUDA device");
        cudaDeviceProp p;
        checked(cudaGetDeviceProperties(&p,id),"device properties");
        std::cout<<"CUDA "<<p.name<<" sm_"<<p.major<<p.minor<<std::endl;
        checked(cusolverDnCreate(&solver),"create cuSOLVER");
        try {
            checked(cublasCreate(&blas),"create cuBLAS");
            checked(cublasSetMathMode(blas,CUBLAS_DEFAULT_MATH),"set cuBLAS math mode");
        } catch(...) {
            if(blas)cublasDestroy(blas);
            cusolverDnDestroy(solver);
            throw;
        }
    }
    ~Handles() {
        if(blas)cublasDestroy(blas);
        if(solver)cusolverDnDestroy(solver);
    }
    Handles(const Handles&)=delete;
    Handles& operator=(const Handles&)=delete;
};

template<class T>
void launch_sum(int,int,int,int,int,int,const ComplexPair<T>*,
                const ComplexPair<double>*,ComplexPair<double>*);

// Factor and solve each symmetry block once. Only the small T block and
// optional plane-wave columns return to the CPU. The workspace survives
// across parities and sectors. All device arrays are column-major.
template<class T> struct CudaSolver {
    static constexpr bool single=std::is_same_v<T,C>;
    using G=std::conditional_t<single,cuComplex,cuDoubleComplex>;
    static_assert(sizeof(G)==sizeof(T));
    Handles ctx;
    DeviceBuffer<T> a,b,obs,t;
    DeviceBuffer<G> workspace;
    DeviceBuffer<int> piv,info;
    bool paired=false,split_pairs=false;
    DeviceBuffer<T> companion;
    int partner_s=-1,partner_h=-1;
    DeviceBuffer<DeviceSite> points;
    DeviceBuffer<DeviceImage> images;
    DeviceBuffer<double> weights;
    DeviceBuffer<float> reduced;
    FlatView geometry{};
    WaveView waves{};
    DeviceBuffer<WaveSite> sites;
    DeviceBuffer<WaveLevel> radial;
    DeviceBuffer<WaveConstant> constants;
    DeviceBuffer<double> legendre;
    DeviceBuffer<Mode> modes;
    DeviceBuffer<float> accumulator;
    DeviceBuffer<angular::Moments> moments;
    std::unique_ptr<WaveInput> host_waves;
    int smallest_tile=0;
    size_t peak=0;
    bool resident=false;
    std::unique_ptr<SourceGroups> groups;
    HostWindow<T> window;
    size_t transferred=0,uploads=0;
    DeviceBuffer<Z> phases,combinations;
    int total_modes=0,total_rows=0;
    void start_codes(const Matrix<Z>& codes,int n) {
        total_rows=n;total_modes=codes.nr;
        phases.put(codes.data.data(),codes.data.size());
        combinations.reserve(size_t(2)*n);
        checked(cudaMemset(combinations.ptr,0,2*sizeof(Z)*n),"zero phase combinations");
    }
    void combine(const T* src,int n,int first,int width,int row=0) {
        if(!total_modes) return;
        if(first<0 || first+width>total_modes || row<0 || row+n>total_rows)
            throw std::invalid_argument("phase combination range");
        launch_sum(n,width,first,total_modes,row,total_rows,
                   reinterpret_cast<const ComplexPair<typename T::value_type>*>(src),
                   reinterpret_cast<const ComplexPair<double>*>(phases.ptr),
                   reinterpret_cast<ComplexPair<double>*>(combinations.ptr));
        checked(cudaGetLastError(),"accumulate phase combinations");
    }
    void finish_codes(Matrix<Z>& compressed) {
        combinations.get(compressed.raw(),compressed.data.size());
        total_modes=total_rows=0;
    }
    double max_difference=0.,wave_difference=0.;
    void release_geometry() {
        if(resident) return;
        points.release();images.release();weights.release();reduced.release();
        geometry={};
    }
    void release_arrays() {
        companion.release();
        partner_s=partner_h=-1;
        a.release(); b.release(); obs.release(); t.release(); workspace.release();
        piv.release(); info.release(); release_geometry();
        sites.release(); radial.release(); constants.release(); legendre.release(); modes.release();
        moments.release();
        waves={};
    }
    size_t geometry_bytes() const {
        return sizeof(DeviceSite)*points.capacity+sizeof(DeviceImage)*images.capacity+
               sizeof(double)*(weights.capacity+legendre.capacity)+sites.capacity*sizeof(WaveSite)+
               radial.capacity*sizeof(WaveLevel)+constants.capacity*sizeof(WaveConstant)+modes.capacity*sizeof(Mode)+
               sizeof(float)*(accumulator.capacity+reduced.capacity)+sizeof(angular::Moments)*moments.capacity+
               sizeof(Z)*(phases.capacity+combinations.capacity);
    }
    void upload(const Near& tables,int first=0,int last=-1,bool metadata=false) {
        if(last<0) last=tables.mesh.n;
        if(resident) {
            if(first<0 || last<=first || last>tables.mesh.n || images.capacity<18*size_t(last))
                throw std::invalid_argument("invalid resident geometry slice");
            geometry={points.ptr,images.ptr+18*first,weights.ptr,tables.mesh.n,tables.m,first,last-first,
                      tables.reduced?reduced.ptr:nullptr};
            return;
        }
        PackedGeometry input(tables,first,last,metadata);
        if(metadata && (tables.reduced?reduced.capacity:weights.capacity)<input.entries)
            throw std::out_of_range("resident quadrature allocation");
        ++uploads;
        transferred+=input.points.size()*sizeof(DeviceSite)+input.images.size()*sizeof(DeviceImage)
                   +input.weights.size()*sizeof(double)+input.reduced.size()*sizeof(float);
        points.put(input.points.data(),input.points.size());
        images.put(input.images.data(),input.images.size());
        if(!input.weights.empty()) weights.put(input.weights.data(),input.weights.size());
        if(!input.reduced.empty()) reduced.put(input.reduced.data(),input.reduced.size());
        geometry={points.ptr,images.ptr,weights.ptr,tables.mesh.n,tables.m,first,last-first,
                  tables.reduced?reduced.ptr:nullptr};
    }
    int upload_group(const Near& near,Slab rows,Slab cols,int mirror,int first,int end,size_t budget) {
        const auto& group=groups->select(cols);
        int last=first+1;
        while(last<end && group.bytes(first,last+1,mirror)<=budget) ++last;
        if(first==rows.first) {
            points.put(group.points.data(),group.points.size());
            transferred+=group.points.size()*sizeof(DeviceSite);
        }
        const auto band=group.slice(first,last,mirror);
        images.put(band.data(),band.size());
        const size_t offset=group.offsets[first],length=group.offsets[last]-offset;
        auto send=[&](auto& dst,const auto& src) {
            if(!length) return;
            const int signs=mirror?2:1;
            dst.reserve(length*signs);
            for(int f=0;f<signs;++f) {
                const int index=mirror?f:int(rows.side!=cols.side);
                checked(cudaMemcpy(dst.ptr+length*f,src[index].data()+offset,length*sizeof(*dst.ptr),
                                   cudaMemcpyHostToDevice),"upload source panel");
            }
        };
        if(group.compact) send(reduced,group.reduced);
        else send(weights,group.weights);
        transferred+=group.bytes(first,last,mirror);
        ++uploads;
        geometry={points.ptr,images.ptr,weights.ptr,near.mesh.n,near.m,first,last-first,
                  group.compact?reduced.ptr:nullptr,mirror?18*(last-first):0};
        return last;
    }
    void prepare_waves(const Mesh& mesh,int L,int M) {
        WaveInput x(mesh,L,M);
        upload_waves(x,true);
    }
    void upload_waves(const WaveInput& x,bool store) {
        sites.put(x.sites.data(),x.sites.size());
        radial.put(x.radial.data(),x.radial.size());
        constants.put(x.constants.data(),x.constants.size());
        if(store) legendre.reserve(x.shape.pairs()*x.shape.n);
        else legendre.release();
        waves={x.shape,sites.ptr,radial.ptr,constants.ptr,legendre.ptr};
        if(store) {
            launch_legendre(waves);
            checked(cudaGetLastError(),"Legendre table");
        }
    }
    float* prepare_average(angular::Layout d,int probes) {
        size_t free_bytes,total;
        checked(cudaMemGetInfo(&free_bytes,&total),"free CUDA memory before contraction");
        const size_t n=size_t(geometry.n)*8;
        size_t q=0;
        for(int s=0;s<4;++s)
            q=std::max(q,Basis(d.L,s,0).subset(0,d.M).size());
        const size_t future=sizeof(T)*(n*(n+2*q+4*probes)+q*q);
        const size_t bytes=d.coefficients()*sizeof(float);
        // Keep the host packing path available when device memory is tight.
        if(future+future/10+bytes+(384ULL<<20)>free_bytes) return nullptr;
        accumulator.reserve(d.coefficients());
        checked(cudaMemset(accumulator.ptr,0,bytes),"initialize angular coefficients");
        moments.reserve(q);
        return accumulator.ptr;
    }
    void accumulate(angular::Coefficients& table,const Basis& basis,const std::vector<int>& ids,
                    int mirror,bool project,std::vector<angular::Moments>& columns) {
        using Element=ComplexPair<typename T::value_type>;
        const int q=int(ids.size());
        if(!table.device||size_t(q)>moments.capacity) throw std::runtime_error("missing angular buffers");
        angular::launch_pack(table.device,table.layout,modes.ptr,mirror,project,q,
                             reinterpret_cast<const Element*>(t.ptr),moments.ptr);
        checked(cudaGetLastError(),"angular packing");
        std::vector<angular::Moments> sub(q);
        moments.get(sub.data(),q);
        angular::merge(columns,sub,basis,ids,mirror);
    }
    void illuminate(const Basis& basis,const std::vector<int>& ids,int mirror,Matrix<T>& extra,
                    const Mesh& mesh,bool check) {
        const int q=int(ids.size()),n=extra.nr;
        std::vector<Mode> selected;
        selected.reserve(q);
        for(int id:ids) selected.push_back(basis.waves[id]);
        modes.put(selected.data(),q);
        b.reserve(size_t(n)*(q+extra.nc));
        obs.reserve(size_t(n)*q);
        if(extra.nc)
            checked(cudaMemcpy(b.ptr+size_t(n)*q,extra.raw(),extra.data.size()*sizeof(T),
                               cudaMemcpyHostToDevice),"upload probes");
        using Element=ComplexPair<typename T::value_type>;
        launch_waves(waves,mirror,q,modes.ptr,reinterpret_cast<Element*>(b.ptr),
                     reinterpret_cast<Element*>(obs.ptr));
        checked(cudaGetLastError(),"regular vector waves");
        checked(cudaDeviceSynchronize(),"illumination");
        if(check) {
            Matrix<T> ref(n,q),proj(q,n);
            illuminations(mesh,basis,ids,mirror,ref,proj);
            std::vector<T> buffer(size_t(n)*16);
            double diff[2]={},power[2]={};
            for(int w=0;w<2;++w) {
                for(int start=0;start<q;start+=16) {
                    const int count=std::min(q-start,16);
                    (w?obs:b).get(buffer.data(),size_t(n)*count,size_t(n)*start);
                    for(int j=0;j<count;++j) for(int i=0;i<n;++i) {
                        const Z v=w?std::conj(proj(j+start,i)):ref(i,j+start);
                        power[w]+=std::norm(v);
                        diff[w]+=std::norm(v-Z(buffer[i+size_t(n)*j]));
                    }
                }
                const double err=std::sqrt(diff[w]/power[w]);
                if(!(err<(single?2.e-6:5.e-12))) throw std::runtime_error("GPU illumination mismatch");
                wave_difference=std::max(wave_difference,err);
            }
        }
    }
    void assemble(int s,int h,int mirror,Matrix<T>& reference,bool mixed=false) {
        const int n=geometry.n*(mirror?4:8);
        const size_t count=size_t(n)*n;
        const bool pair=paired && (mirror==0 || split_pairs);
        if(pair && mirror<0) {
            if(partner_s!=s || partner_h!=h || companion.capacity<count)
                throw std::runtime_error("missing mirror partner");
            std::swap(a.ptr,companion.ptr);
            std::swap(a.capacity,companion.capacity);
            partner_s=partner_h=-1;
        } else {
            if(mirror==0) companion.release();
            if(pair && mirror>0 && a.capacity>count) a.release();
            a.reserve(count);
            using Element=ComplexPair<typename T::value_type>;
            static_assert(sizeof(Element)==sizeof(T));
            if(pair) {
                if(!mixed || !single) throw std::runtime_error("paired assembly requires mixed precision");
                if(mirror) {
                    companion.reserve(count);
                    partner_s=s;partner_h=h;
                }
                launch_dual_matrix(geometry,s,h,mirror,reinterpret_cast<ComplexPair<float>*>(a.ptr),
                                   reinterpret_cast<ComplexPair<float>*>(companion.ptr));
            } else launch_matrix(geometry,s,h,mirror,reinterpret_cast<Element*>(a.ptr),mixed);
            checked(cudaGetLastError(),"matrix kernel launch");
            checked(cudaDeviceSynchronize(),"matrix assembly");
        }
        if(reference.nr) {
            if(reference.data.size()!=count) throw std::runtime_error("wrong host matrix size");
            const size_t chunk=std::min(count,size_t(1)<<20);
            std::vector<T> buffer(chunk);
            double diff=0,power=0;
            for(size_t off=0;off<count;off+=chunk) {
                size_t len=std::min(chunk,count-off);
                a.get(buffer.data(),len,off);
                for(size_t i=0;i<len;++i) {
                    const Z exact=reference.data[off+i];
                    diff+=std::norm(Z(buffer[i])-exact);
                    power+=std::norm(exact);
                }
            }
            const double error=std::sqrt(diff/power);
            if(!(error<(single?2.e-6:5.e-12))) throw std::runtime_error("GPU assembly mismatch");
            max_difference=std::max(max_difference,error);
            reference=Matrix<T>(0,0);
        }
    }
    static G* raw(DeviceBuffer<T>& v) {return reinterpret_cast<G*>(v.ptr);}
    void status(const char *op) {
        int err;
        info.get(&err,1);
        if(err!=0) throw std::runtime_error(std::string(op)+" info="+std::to_string(err));
    }
    void decompose(int n) {
        if(a.capacity<size_t(n)*n) throw std::runtime_error("missing CUDA matrix");
        piv.reserve(n);
        info.reserve(1);
        int lwork=0;
        if constexpr(single)
            checked(cusolverDnCgetrf_bufferSize(ctx.solver,n,n,raw(a),n,&lwork),"Cgetrf size");
        else
            checked(cusolverDnZgetrf_bufferSize(ctx.solver,n,n,raw(a),n,&lwork),"Zgetrf size");
        if(lwork<0) throw std::runtime_error("cuSOLVER workspace exceeds 32-bit size");
        workspace.reserve(lwork);
        if constexpr(single)
            checked(cusolverDnCgetrf(ctx.solver,n,n,raw(a),n,workspace.ptr,piv.ptr,info.ptr),"Cgetrf");
        else
            checked(cusolverDnZgetrf(ctx.solver,n,n,raw(a),n,workspace.ptr,piv.ptr,info.ptr),"Zgetrf");
        status("getrf");
    }
    void substitute(int n,int k) {
        if(b.capacity<size_t(n)*k) throw std::runtime_error("missing incident vectors");
        if constexpr(single)
            checked(cusolverDnCgetrs(ctx.solver,CUBLAS_OP_N,n,k,raw(a),n,piv.ptr,raw(b),n,info.ptr),"Cgetrs");
        else
            checked(cusolverDnZgetrs(ctx.solver,CUBLAS_OP_N,n,k,raw(a),n,piv.ptr,raw(b),n,info.ptr),"Zgetrs");
        status("getrs");
    }
    static size_t available_bytes() {
        size_t free_bytes,total;
        checked(cudaMemGetInfo(&free_bytes,&total),"query CUDA memory");
        return free_bytes;
    }
    void record_peak() {
        peak=std::max(peak,geometry_bytes()+sizeof(T)*(a.capacity+b.capacity+workspace.capacity+obs.capacity+t.capacity+companion.capacity)
                      +sizeof(int)*(piv.capacity+info.capacity));
    }
    // Contract one incoming and one outgoing wave panel. Both operands
    // contain n rows, the adjoint is applied by cuBLAS exactly once.
    void contract_panel(int n,int ni,int nj,int offset,int ld) {
        if(n<=0 || ni<=0 || nj<=0 || offset<0 || ld<ni || offset>ld-ni ||
           obs.capacity<size_t(n)*ni || b.capacity<size_t(n)*nj || t.capacity<size_t(ld)*nj)
            throw std::invalid_argument("invalid wave panel");
        const G one{1,0},zero{0,0};
        if constexpr(single)
            checked(cublasCgemm(ctx.blas,CUBLAS_OP_C,CUBLAS_OP_N,ni,nj,n,
                    &one,raw(obs),n,raw(b),n,&zero,raw(t)+offset,ld),"panel GEMM");
        else
            checked(cublasZgemm(ctx.blas,CUBLAS_OP_C,CUBLAS_OP_N,ni,nj,n,
                    &one,raw(obs),n,raw(b),n,&zero,raw(t)+offset,ld),"double panel GEMM");
    }
    // Slice only the targets. The global indices and all sources remain
    // unchanged. No individual row is split between launches.
    void assemble_tiled(const Near& tables,int s,int h,int mirror,bool mixed) {
        release_arrays();
        const int n=tables.mesh.n,ld=(mirror?4:8)*n;
        const size_t required=size_t(ld)*ld;
        const size_t free_bytes=available_bytes();
        if(free_bytes<sizeof(T)*required+(96ULL<<20))
            throw std::runtime_error("insufficient GPU memory for even one dense LU block");
        a.reserve(required);
        const size_t limit=std::min<size_t>(128ULL<<20,available_bytes()/2);
        Matrix<T> empty(0,0);
        for(int first=0;first<n;) {
            size_t bytes=0;
            int last=resident?n:first;
            while(last<n) {
                size_t add=18*sizeof(DeviceImage);
                for(const auto& item:tables.rows[last]) add+=item.weights.bytes();
                if(last>first && bytes+add>limit) break;
                bytes+=add;
                ++last;
            }
            upload(tables,first,last);
            assemble(s,h,mirror,empty,mixed);
            record_peak();
            first=last;
        }
        release_geometry();
    }
    // Restrict both the incident and the outgoing mode panels. Regenerate
    // missing adjoint columns from the regular-wave recurrence. For q modes
    // one n-by-n LU is shared by all ceil(q/width) solves.
    double project_tiled(const Basis& basis,const std::vector<int>& ids,int mirror,
                        Matrix<T>& probes,Matrix<T>& result,int cap) {
        using Element=ComplexPair<typename T::value_type>;
        const int n=probes.nr,q=int(ids.size());
        if(!host_waves || result.nr!=q || result.nc!=q)
            throw std::runtime_error("missing tiled wave inputs");
        record_peak();
        workspace.release();
        std::vector<Mode> selected;
        selected.reserve(q);
        for(int id:ids) selected.push_back(basis.waves[id]);
        modes.put(selected.data(),q);
        const auto shape=host_waves->shape;
        const size_t table=shape.pairs()*shape.n*sizeof(double);
        const size_t base=shape.bytes()-table;
        const size_t safety=128ULL<<20;
        const size_t per_column=sizeof(T)*size_t(2*n+q);
        const size_t free_bytes=available_bytes();
        if(free_bytes<base+safety+per_column)
            throw std::runtime_error("not enough device memory for a single wave pair");
        const bool cache=free_bytes>=base+table+safety+per_column*std::min({q,cap,512});
        upload_waves(*host_waves,cache);
        const size_t space=available_bytes();
        if(space<safety+per_column)
            throw std::runtime_error("insufficient GPU memory for the wave panels");
        const size_t usable=space-safety;
        const int max_width=int(std::min<size_t>(q,usable/per_column));
        int width=std::min(max_width,cap);
        if(width<q && width>64) width=width/32*32;
        // A complete observation table saves repeated synthesis when it fits.
        const bool whole=q<=cap && sizeof(T)*(size_t(n+q)*width+size_t(q)*n)<=usable;
        const int span=whole?q:width;
        smallest_tile=smallest_tile?std::min(smallest_tile,width):width;
        std::cout<<"panel width "<<width<<" adjoint "<<span<<" Legendre cache "<<cache<<std::endl;
        b.reserve(size_t(n)*width);
        obs.reserve(size_t(n)*span);
        t.reserve(size_t(q)*width);
        record_peak();
        auto generate=[&](int first,int count,bool right,bool left) {
            launch_waves(waves,mirror,count,modes.ptr+first,
                         right?reinterpret_cast<Element*>(b.ptr):nullptr,
                         left?reinterpret_cast<Element*>(obs.ptr):nullptr);
            checked(cudaGetLastError(),"generate wave panel");
        };
        double tri=0.;
        auto solve_panel=[&](int count) {
            checked(cudaDeviceSynchronize(),"prepare wave panel");
            const auto start=std::chrono::steady_clock::now();
            substitute(n,count);
            tri+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        };
        if(whole) generate(0,q,false,true);
        for(int j=0;j<q;j+=width) {
            const int nj=std::min(width,q-j);
            generate(j,nj,true,false);
            solve_panel(nj);
            combine(b.ptr,n,j,nj);
            for(int i=0;i<q;i+=span) {
                const int ni=std::min(span,q-i);
                if(!whole) generate(i,ni,false,true);
                contract_panel(n,ni,nj,i,q);
            }
            t.get(result.col(j),size_t(q)*nj);
        }
        for(int j=0;j<probes.nc;j+=width) {
            const int count=std::min(width,probes.nc-j);
            b.put(probes.col(j),size_t(n)*count);
            solve_panel(count);
            b.get(probes.col(j),size_t(n)*count);
        }
        return tri;
    }
    void factor(Matrix<T>& mat,Matrix<T>& rhs,int on_device) {
        if(mat.nr) a.put(mat.raw(),mat.data.size());
        if(!on_device) b.put(rhs.raw(),rhs.data.size());
        decompose(rhs.nr);
        substitute(rhs.nr,rhs.nc+on_device);
    }
    void project(Matrix<T>& observation,Matrix<T>& rhs,Matrix<T>& result,int q) {
        const int n=rhs.nr;
        combine(b.ptr,n,0,q);
        const bool direct=observation.nr==0;
        if(!direct) obs.put(observation.raw(),observation.data.size());
        if(obs.capacity<size_t(n)*q) throw std::runtime_error("missing observation vectors");
        const cublasOperation_t op=direct ? CUBLAS_OP_C:CUBLAS_OP_N;
        const int ld=direct?n:q;
        t.reserve(size_t(q)*q);
        const G one{1,0},zero{0,0};
        if constexpr(single)
            checked(cublasCgemm(ctx.blas,op,CUBLAS_OP_N,q,q,n,
                    &one,raw(obs),ld,raw(b),n,&zero,raw(t),q),"complex GEMM");
        else
            checked(cublasZgemm(ctx.blas,op,CUBLAS_OP_N,q,q,n,
                    &one,raw(obs),ld,raw(b),n,&zero,raw(t),q),"double complex GEMM");
        if(result.nr) t.get(result.raw(),result.data.size());
        else checked(cudaDeviceSynchronize(),"projection");
        const int off=direct?0:q;
        if(rhs.nc>off) b.get(rhs.col(off),size_t(n)*(rhs.nc-off),size_t(n)*q);
        record_peak();
    }
};
} // namespace prism
