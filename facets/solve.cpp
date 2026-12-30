// Generic surface backend. There is no body symmetry in the dense layout.
#include "patches.hpp"
#include "directions.hpp"
#include <iostream>
#include <memory>
#ifdef PRISM_CUDA
#include "../surface/cuda.hpp"
#include "device.hpp"
#include "tensor_lu.hpp"
#endif

namespace prism::facets {
struct Job {
    std::string dir;
    double m,loss,wavelength,reach;
    int faces,degree,order,quadrature,threads,bits,check,tile=0,stream=0,stream_bits=32;
    size_t rhs_cache=0;
    bool tensor_lu=false,lu_fallback=false;
    double retry_s=0.;
    bool krylov=false;
#ifdef PRISM_CUDA
    KrylovOptions gmres;
#endif
    std::vector<V> corners;
    std::unique_ptr<directions::Grid> grid;
#ifdef PRISM_CUDA
    void select_operator(OperatorSlot* slot) {
        const auto request=dir+"/gmres_operator";
        const auto initial=dir+"/gmres_seed";
        if(std::filesystem::exists(initial)) {
            std::string mode;
            if(!slot || !krylov || !gmres.tuned_waves || !gmres.schur || !grid ||
               gmres.coarse || gmres.refine || gmres.window || gmres.panels ||
               std::filesystem::exists(request) || !(std::ifstream(initial)>>mode) ||
               (mode!="keep" && mode!="consume"))
                throw std::invalid_argument("surface seeding needs a tuned Schur batch");
            // Mesh orders may differ. The oriented corner triples, material
            // and incident frames must agree exactly, including their order.
            std::ifstream in(dir+"/directions",std::ios::binary|std::ios::ate);
            in.exceptions(std::ios::badbit|std::ios::failbit);
            const auto bytes=in.tellg();
            if(bytes<0 || bytes>16*1024*1024)throw std::invalid_argument("seed direction table too large");
            std::string data(static_cast<size_t>(bytes),char(0));
            in.seekg(0);
            in.read(data.data(),bytes);
            const double medium[]={m,loss,wavelength};
            std::vector<std::string> inputs;
            inputs.emplace_back(reinterpret_cast<const char*>(medium),sizeof medium);
            inputs.emplace_back(reinterpret_cast<const char*>(corners.data()),corners.size()*sizeof(V));
            inputs.emplace_back(std::move(data));
            if(inputs!=slot->inputs)*slot={};
            slot->state.reset();
            slot->inputs=std::move(inputs);
            gmres.slot=slot;
            gmres.seed=true;
            gmres.save_seed=mode=="keep";
            return;
        }
        if(!std::filesystem::exists(request)) {
            if(slot)*slot={};
            return;
        }
        std::string mode;
        if(!slot || !krylov || !gmres.tuned_waves || gmres.coarse || gmres.panels ||
           gmres.refine || gmres.window || !(std::ifstream(request)>>mode) ||
           (mode!="keep" && mode!="consume"))
            throw std::invalid_argument("operator reuse requires a resident tuned MLFMA batch");
        // These files fully specify material, scale, surface, quadrature,
        // partition, near interactions, memory policy and block inverse.
        // Only the directions and requested observations may change.
        std::vector<std::string> inputs;
        for(const auto* name:{"options","patches","krylov"}) {
            std::ifstream in(dir+"/"+name,std::ios::binary|std::ios::ate);
            in.exceptions(std::ios::badbit|std::ios::failbit);
            const auto bytes=in.tellg();
            std::string data(static_cast<size_t>(bytes),char(0));
            in.seekg(0);
            in.read(data.data(),bytes);
            inputs.push_back(std::move(data));
        }
        inputs.emplace_back(reinterpret_cast<const char*>(corners.data()),corners.size()*sizeof(V));
        inputs.push_back(std::to_string(gmres.wave_leaf));
        slot->seed.reset();
        if(inputs!=slot->inputs)slot->state.reset();
        slot->inputs=std::move(inputs);
        gmres.slot=slot;
        gmres.retain=mode=="keep";
    }
#endif
    explicit Job(const std::string& path):dir(path) {
        std::ifstream f(dir+"/options");
        f.exceptions(std::ios::failbit|std::ios::badbit);
        f>>m>>loss>>wavelength>>faces>>degree>>order>>quadrature>>reach>>threads>>bits>>check;
        if(!(m>0. && loss>=0. && wavelength>0. && faces>0 && faces<=1000000 &&
             degree>=0 && degree<=3 && order>=0 && order<=256 && quadrature>=2 &&
             quadrature<=64 && reach>=0. && threads>0 && threads<=1024 &&
             (bits==32 || bits==64) && check>=-1))
            throw std::invalid_argument("invalid material or discretization");
        if(std::filesystem::exists(dir+"/gpu_tile")) {
#ifdef PRISM_CUDA
            std::ifstream panel(dir+"/gpu_tile");
            if(!(panel>>tile) || tile<=0 || tile>65535 || !order ||
               !std::filesystem::exists(dir+"/gpu_weights") ||
               std::filesystem::exists(dir+"/verify_gpu"))
                throw std::invalid_argument("invalid GPU wave panel");
#else
            throw std::invalid_argument("GPU wave panels require CUDA");
#endif
        }
        if(std::filesystem::exists(dir+"/tensor_lu")) {
#ifdef PRISM_CUDA
            if(bits!=32 || !order || (check>=0 && check<16) ||
               !std::filesystem::exists(dir+"/gpu_weights") ||
               std::filesystem::exists(dir+"/verify_gpu"))
                throw std::invalid_argument("invalid tensor LU configuration");
            tensor_lu=true;
#else
            throw std::invalid_argument("tensor LU requires CUDA");
#endif
        }
        if(std::filesystem::exists(dir+"/stream_lu")) {
#ifdef PRISM_CUDA
            std::ifstream input(dir+"/stream_lu");
            if(!(input>>stream>>stream_bits) || (stream_bits!=32 && stream_bits!=22) || stream<4 || stream>65532 || stream%4 || bits!=32 ||
               tile || !order || degree!=3 || (check>=0 && check<16) ||
               !std::filesystem::exists(dir+"/gpu_weights") ||
               std::filesystem::exists(dir+"/verify_gpu"))
                throw std::invalid_argument("invalid streamed LU configuration");
            input>>std::ws;
            if(!input.eof() && !(input>>rhs_cache))
                throw std::invalid_argument("invalid solution cache size");
#else
            throw std::invalid_argument("streamed LU requires CUDA");
#endif
        }
        if(std::filesystem::exists(dir+"/krylov")) {
#ifdef PRISM_CUDA
            std::ifstream input(dir+"/krylov");
            if(!(input>>gmres.restart>>gmres.limit>>gmres.tolerance>>gmres.budget)
                ||gmres.restart<2||gmres.restart>1024||gmres.limit<1||gmres.limit>100000
                ||!(gmres.tolerance>=1.e-8 && gmres.tolerance<=2.e-5)||!gmres.budget
                ||bits!=32||order||degree!=3||(check>=0 && check<16)
                ||!std::filesystem::exists(dir+"/gpu_weights")||std::filesystem::exists(dir+"/verify_gpu"))
                throw std::invalid_argument("invalid matrix-free GMRES configuration");
            gmres.compact_waves=std::filesystem::exists(dir+"/mlfma_compact");
            gmres.tuned_waves=std::filesystem::exists(dir+"/mlfma_tuned");
            if(gmres.tuned_waves && !gmres.compact_waves)
                throw std::invalid_argument("tuned waves require compact MLFMA");
            if(std::filesystem::exists(dir+"/mlfma_leaf")) {
                std::ifstream leaf(dir+"/mlfma_leaf");
                if(!gmres.compact_waves || !(leaf>>gmres.wave_leaf) || gmres.wave_leaf<8 || gmres.wave_leaf>32)
                    throw std::invalid_argument("invalid compact MLFMA leaf");
            }
#ifndef PRISM_MLFMA
            if(gmres.compact_waves)throw std::invalid_argument("compact waves require the MLFMA binary");
#endif
            // The tag precedes the integer patch hierarchy. Older binaries
            // reject the tag rather than silently ignoring a compressed plan.
            input>>std::ws;
            if(input.peek()=='p') {
                std::string tag;
                if(!(input>>tag>>gmres.recycle>>gmres.check_period>>gmres.block) || tag!="policy" ||
                   gmres.recycle<0 || gmres.recycle>gmres.restart/2 ||
                   gmres.block<0 || gmres.block>1024 ||
                   gmres.check_period<1 || gmres.check_period>32 ||
                   (gmres.recycle && gmres.check_period!=1))
                    throw std::invalid_argument("invalid GMRES restart policy");
            }
            input>>std::ws;
            if(input.peek()=='s') {
                std::string tag;
                if(!(input>>tag) || tag!="schur" || !gmres.tuned_waves ||
                   gmres.block<64 || gmres.block>512 || gmres.block%32)
                    throw std::invalid_argument("invalid Schur block configuration");
                gmres.schur=true;
                input>>std::ws;
            }
            if(input.peek()=='u') {
                std::string tag;
                if(!(input>>tag) || tag!="unite-rays" || !gmres.schur || gmres.recycle || gmres.check_period!=1)
                    throw std::invalid_argument("ray pairs require Schur with direct checks at each restart");
                gmres.paired=true;
                input>>std::ws;
            }
            if(input.peek()=='l') {
                std::string tag;
                int mixed;
                if(!(input>>tag>>gmres.coarse>>mixed) || tag!="levels" ||
                   gmres.coarse<0 || gmres.coarse>256 || (mixed!=0 && mixed!=1))
                    throw std::invalid_argument("invalid GMRES levels or quadrature");
                gmres.mixed=mixed;
            }
            input>>std::ws;
            if(input.peek()=='r') {
                std::string tag;
                if(!(input>>tag) || tag!="refine")throw std::invalid_argument("invalid GMRES refinement");
                gmres.refine=true;
            }
            input>>std::ws;
            if(input.peek()=='b') {
                std::string tag;
                if(!(input>>tag>>gmres.panels) || tag!="batches" || gmres.panels<1 || gmres.panels>4)
                    throw std::invalid_argument("invalid grouped GMRES panels");
            }
#ifdef PRISM_PFFT
            input>>std::ws;
            if(input.peek()=='f') {
                std::string tag;
                int backend;
                if(!(input>>tag>>gmres.fft_batch>>backend>>gmres.fft_step>>gmres.fft_width>>gmres.fft_radius)
                   || tag!="fft" || (gmres.fft_batch!=1 && gmres.fft_batch!=2) || backend<0 || backend>2
                   || !(gmres.fft_step>0. && gmres.fft_step*std::max(1.,m)<pi)
                   || !(gmres.fft_radius>=8. && gmres.fft_radius<=80.)
                   || gmres.fft_width<4 || gmres.fft_width>24 || gmres.fft_width%2)
                    throw std::invalid_argument("invalid pFFT execution mode");
                gmres.fft_grouped=backend>0;
                gmres.fft_fast=backend==2;
                input>>std::ws;
            }
            if(input.peek()=='d') {
                std::string mode;
                input>>mode;
                if(mode!="d6h-near" && mode!="d6h-lists")
                    throw std::invalid_argument("invalid pFFT orbit mode");
                if(gmres.block || gmres.coarse || gmres.panels)throw std::invalid_argument("blocks require uncompressed near intervals");
                gmres.near_orbits=true;
                gmres.correction_orbits=mode=="d6h-lists";
            }
#endif
            input>>std::ws;
            if(input.peek()=='a') {
                std::string tag;
                if(!gmres.schur || !(input>>tag) || tag!="adjacent")
                    throw std::invalid_argument("adjacent regions require Schur blocks");
                gmres.regions.resize(faces);
                for(int j=0;j<faces;++j) {
                    int& id=gmres.regions[j];
                    if(!(input>>id) || id<0 || id>j || gmres.regions[id]!=id)
                        throw std::invalid_argument("invalid Schur region label");
                }
            }
            gmres.parent.resize(faces);
            for(int j=0;j<faces;++j)
                if(!(input>>gmres.parent[j]) || gmres.parent[j]<0 ||
                   gmres.parent[j]>j || (j && gmres.parent[j]<gmres.parent[j-1]))
                    throw std::invalid_argument("invalid patch hierarchy");
            if(std::filesystem::exists(dir+"/gmres_window")) {
                std::ifstream window(dir+"/gmres_window");
                int mib;
                if(!(window>>mib)||mib<1||mib>8192)
                    throw std::invalid_argument("invalid GMRES near window");
                gmres.window=size_t(mib)<<20;
#ifdef PRISM_PFFT
                // Older standalone inputs contain just the window size.
                window>>std::ws;
                if(!window.eof() && (!(window>>gmres.fft_reserve)||gmres.fft_reserve>=gmres.budget))
                    throw std::invalid_argument("invalid pFFT workspace reservation");
#endif
            }
            if(gmres.schur && (gmres.window || gmres.panels || gmres.coarse || gmres.refine))
                throw std::invalid_argument("Schur blocks require resident, ungrouped near weights");
            krylov=true;
#else
            throw std::invalid_argument("matrix-free GMRES requires CUDA");
#endif
        }
        corners.resize(size_t(faces)*3);
        std::ifstream raw(dir+"/corners.bin",std::ios::binary);
        raw.exceptions(std::ios::badbit|std::ios::failbit);
        static_assert(sizeof(V)==3*sizeof(double));
        raw.read(reinterpret_cast<char*>(corners.data()),corners.size()*sizeof(V));
        if(order==0)grid=std::make_unique<directions::Grid>(dir+"/directions");
    }
};

inline V regular_site(V r) {
    // A one-sided limit at the polar axis avoids a 0/0 Legendre ratio.
    if(std::hypot(r.x,r.y)<=1e-13*std::max(1.,std::abs(r.z)))
        r.x=1e-13*std::max(1.,std::abs(r.z));
    return r;
}

template<class T,class Mesh> void incoming(const Job& job,const Mesh& g,Matrix<T>& b,Matrix<T>& observer,
                                            int first_ray=0) {
    #pragma omp parallel
    {
        Regular regular(job.order);
        #pragma omp for schedule(static)
        for(int i=0;i<int(g.points.size());++i) {
            const Point& node=g.points[i];
            const Frame& frame=node.f;
            const int row=4*i;
            if(job.order) {
                regular.prepare(regular_site(node.r),frame);
                int j=0;
                for(int l=1;l<=job.order;++l) for(int m=-l;m<=l;++m)
                    for(int pol=1;pol>=0;--pol,++j) {
                        auto v=regular.evaluate(l,m,pol);
                        b(row,j)=T(-v[3]);b(row+1,j)=T(v[2]);
                        b(row+2,j)=T(v[1]);b(row+3,j)=T(-v[0]);
                        if(observer.nr)
                            for(int k=0;k<4;++k)observer(j,row+k)=T(std::conj(v[k])*(-node.area/(4*pi)));
                    }
            } else {
                for(int j=0;j<b.nc;++j) {
                    const auto& ray=job.grid->rays[first_ray+j/2];
                    const V e=j%2?ray.b:ray.a,h=ray.d.cross(e);
                    const Z phase=std::polar(1.,ray.d.dot(node.r));
                    b(row,j)=T(-phase*frame.b.dot(h));b(row+1,j)=T(phase*frame.a.dot(h));
                    b(row+2,j)=T(phase*frame.b.dot(e));b(row+3,j)=T(-phase*frame.a.dot(e));
                }
            }
        }
    }
}

inline std::array<Z,2> codes(int j) {
    const unsigned h=unsigned(j+1)*2654435761u;
    const Z a[4]={1.,I,-1.,-I};
    return {a[h>>30],a[((h^(h>>11))*2246822519u)>>30]};
}

#ifdef PRISM_CUDA
template<class T> Matrix<Z> reduce_device(CudaSolver<T>& solver,int n,int q,int offset=0,const T* src=nullptr) {
    Matrix<Z> phase(q,2),z(n,2);
    for(int j=0;j<q;++j) {
        const auto c=codes(offset+j);
        phase(j,0)=c[0];phase(j,1)=c[1];
    }
    solver.start_codes(phase,n);
    solver.combine(src?src:solver.b.ptr,n,0,q);
    solver.finish_codes(z);
    return z;
}

// Generate all regular waves in device memory. Only the O(np*L) radial
// samples and Legendre seeds are prepared on the host. A^H in the final
// cuBLAS product restores the conjugation of the observation vectors.
template<class T,class Mesh> void prepare_modes(const Job& job,const Mesh& mesh,
                                CudaSolver<T>& solver,int q,int width,int first=0,int sites=-1) {
    const int L=job.order,np=sites<0?int(mesh.points.size()):sites,n=4*np;
    WaveInput input(np,L,L);
    #pragma omp parallel
    {
        Regular wave(L);
        #pragma omp for schedule(static)
        for(int i=0;i<np;++i) {
            const auto& p=mesh.points[first+i];
            wave.prepare(regular_site(p.r),p.f,true);
            input.store(i,wave,p.area);
        }
    }
    std::vector<Mode> modes;
    modes.reserve(q);
    for(int l=1;l<=L;++l)for(int m=-l;m<=l;++m)
        for(int p=1;p>=0;--p)modes.push_back({l,m,p,-1});
    solver.b.reserve(size_t(n)*width);
    solver.obs.reserve(size_t(n)*width);
    solver.modes.put(modes.data(),modes.size());
    const bool cache=solver.available_bytes()>input.shape.bytes()+(128ULL<<20);
    solver.upload_waves(input,cache);
}
template<class T,class Mesh> double incoming_device(const Job& job,const Mesh& mesh,
                                CudaSolver<T>& solver,int q,bool compare) {
    const int n=4*int(mesh.points.size());
    prepare_modes(job,mesh,solver,q,q);
    dense_waves(solver.waves,q,solver.modes.ptr,solver.b.ptr,solver.obs.ptr,job.bits==64);
    solver.record_peak();
    solver.sites.release();solver.radial.release();solver.modes.release();
    solver.constants.release();solver.legendre.release();solver.waves={};
    if(!compare)return 0.;
    double norm=0.,gap=0.;
    Matrix<T> b(n,q),obs(q,n);
    incoming(job,mesh,b,obs);
    std::vector<T> input_col(n),adjoint(n);
    for(int j=0;j<q;++j) {
        solver.b.get(input_col.data(),n,size_t(j)*n);
        solver.obs.get(adjoint.data(),n,size_t(j)*n);
        for(int i=0;i<n;++i) {
            norm+=std::norm(Z(b(i,j)))+std::norm(Z(obs(j,i)));
            gap+=std::norm(Z(input_col[i])-Z(b(i,j)))+std::norm(std::conj(Z(adjoint[i]))-Z(obs(j,i)));
        }
    }
    const double error=std::sqrt(gap/std::max(norm,1.e-300));
    if(!std::isfinite(error)) throw std::runtime_error("nonfinite GPU input/observation waves");
    return error;
}

// Keep one LU in VRAM. A width-w panel holds each of the two rectangular
// operands and q*w coefficients of T. No angular mode is discarded.
struct PanelTimes { double waves=0.,projection=0.; };
template<class T,class Mesh> PanelTimes panel_solve(
        const Job& job,const Mesh& mesh,FacetSolver<T>& solver,Matrix<T>& b,Matrix<T>& t,
        Matrix<Z>& right,Matrix<Z>& compressed) {
    const int n=b.nr,q=t.nc,width=std::min(q,job.tile);
    if(width<=0 || t.nr!=q || (job.check<0 && b.nc!=q))
        throw std::invalid_argument("invalid panel dimensions");
    PanelTimes elapsed;
    solver.decompose(n);
    solver.record_peak();
    solver.workspace.release();
    const double start=seconds();
    solver.t.reserve(size_t(q)*width);
    prepare_modes(job,mesh,solver,q,width);
    if(job.check>0) {
        right=Matrix<Z>(n,2);
        compressed=Matrix<Z>(n,2);
    }
    auto add=[&](Matrix<Z>& target,int first,int count) {
        // Use the global incident mode index to preserve the phase check
        // even at the last, shorter panel. Accumulation stays in FP64.
        auto part=reduce_device(solver,n,count,first);
        for(size_t k=0;k<part.data.size();++k)target.data[k]+=part.data[k];
    };
    elapsed.waves=seconds()-start;
    for(int j=0;j<q;j+=width) {
        const int nj=std::min(width,q-j);
        const double wave_start=seconds();
        const bool reuse=solver.fast && width>=576 && nj>=512 && nj<=n;
        dense_waves(solver.waves,nj,solver.modes.ptr+j,solver.b.ptr,
                    reuse?nullptr:solver.obs.ptr,job.bits==64);
        if(job.check>0)add(right,j,nj);
        elapsed.waves+=seconds()-wave_start;
        solver.substitute(n,nj,reuse);
        if(job.check>0)add(compressed,j,nj);
        if(job.check<0)solver.b.get(b.col(j),size_t(n)*nj);
        const double project_start=seconds();
        // Tensor solves can use the observer as scratch until this point.
        if(reuse)dense_waves(solver.waves,nj,solver.modes.ptr+j,nullptr,solver.obs.ptr,false);
        solver.contract_panel(n,nj,nj,j,q);
        for(int i=0;i<q;i+=width)if(i!=j) {
            const int ni=std::min(width,q-i);
            dense_waves(solver.waves,ni,solver.modes.ptr+i,nullptr,solver.obs.ptr,job.bits==64);
            solver.contract_panel(n,ni,nj,i,q);
        }
        solver.t.get(t.col(j),size_t(q)*nj);
        elapsed.projection+=seconds()-project_start;
    }
    solver.record_peak();
    solver.release_arrays();
    return elapsed;
}
} // namespace prism::facets
#include "stream_lu.hpp"
namespace prism::facets {
#endif

// Two deterministic phase combinations control all excitations together.
// A separate FP64 operator evaluation covers the requested rows.
template<class T> void add_codes(const Matrix<T>& b,Matrix<Z>& result,int offset) {
    if(!result.nc)result=Matrix<Z>(b.nr,2);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<b.nr;++i) {
        Z x=result(i,0),y=result(i,1);
        for(int j=0;j<b.nc;++j) {
            const auto c=codes(offset+j);
            x+=Z(b(i,j))*c[0];
            y+=Z(b(i,j))*c[1];
        }
        result(i,0)=x;result(i,1)=y;
    }
}

template<class T> Matrix<Z> reduce(const Matrix<T>& b) {
    Matrix<Z> result(0,0);
    add_codes(b,result,0);
    return result;
}
// With --check all, recompute the incident fields and the entire operator
// in FP64. No linear combinations or statistical estimates are used.
struct Verification {double largest=0.,frobenius=0.;int columns=0;};
template<class T,class Mesh>
Verification residual(const Job& job,const Mesh& mesh,Matrix<Z>& source,const Matrix<T>& b,int ncheck,
                      Matrix<Z> x) {
    const bool full=job.check<0;
    if(full) {
        x=Matrix<Z>(b.nr,b.nc);
        std::copy(b.data.begin(),b.data.end(),x.data.begin());
        source=Matrix<Z>(b.nr,b.nc);
        Matrix<Z> unused(0,0);
        incoming(job,mesh,source,unused);
    } else if(!x.nc)x=reduce(b);
    std::vector<double> b2(x.nc),r2(x.nc);
    const int ns=int(mesh.points.size());
    // At several million sites a 64-site FP64 check alone can exceed RAM.
    // Keep every selected target and reduce only the working set.
    const int batch=job.krylov?8:64;
    for(int first=0;first<ncheck;first+=batch) {
        const int count=std::min(batch,ncheck-first);
        Matrix<Z> matrix(4*count,b.nr),computed(4*count,x.nc);
        #pragma omp parallel for schedule(dynamic)
        for(int j=0;j<int(mesh.triangles.size());++j)
            mesh.rows(j,matrix,first,count,ns,ncheck);
        multiply(matrix,x,computed);
        for(int k=0;k<x.nc;++k) for(int i=0;i<4*count;++i) {
            const int sample=4*int((static_cast<long long>(first+i/4)*ns+ns/2)/ncheck)+i%4;
            const Z v=source(sample,k);
            r2[k]+=std::norm(v-computed(i,k));
            b2[k]+=std::norm(v);
        }
    }
    Verification report;
    report.columns=x.nc;
    double numerator=0.,denominator=0.;
    for(int k=0;k<x.nc;++k) {
        if(!std::isfinite(r2[k]) || !std::isfinite(b2[k])) {
#ifdef PRISM_CUDA
            if(job.tensor_lu)throw TensorRetry("nonfinite FP64 residual");
#endif
            throw std::runtime_error("nonfinite FP64 residual");
        }
        report.largest=std::max(report.largest,std::sqrt(r2[k]/std::max(1.e-300,b2[k])));
        numerator+=r2[k];denominator+=b2[k];
    }
    report.frobenius=std::sqrt(numerator/std::max(1.e-300,denominator));
    return report;
}

#ifdef PRISM_CUDA
// One FP64 defect per incident wave. Apply the physical CPU operator to both
// columns before scaling the correction. Never round the combined solution
// back to the precision of the Arnoldi basis.
struct Refinement {
    Matrix<Z> solution{0,0},input{0,0},pair{0,0};
    double factor=1.;
    void setup(int n,int q) {
        solution=Matrix<Z>(n,q);input=Matrix<Z>(n,2);pair=Matrix<Z>(n,2);
    }
    double defect(const Products& geom,C* data) {
        const int n=int(geom.points.size());
        std::copy_n(data,pair.data.size(),pair.raw());
        double numerator[2]{},denominator[2]{};
        for(int first=0;first<n;first+=8) {
            const int count=std::min(n-first,8);
            auto rows=geom.build<Z>(first,count);
            Matrix<Z> y(4*count,2);
            multiply(rows,pair,y);
            for(int p=0;p<2;++p)for(int j=0;j<4*count;++j) {
                auto& b=input(4*first+j,p);
                denominator[p]+=std::norm(b);
                b-=y(j,p);
                numerator[p]+=std::norm(b);
            }
        }
        double norm=0.;
        for(int p=0;p<2;++p) {
            const double error=std::sqrt(numerator[p]/denominator[p]);
            if(!std::isfinite(error))throw std::runtime_error("invalid physical FP64 defect");
            norm=std::max(norm,error);
        }
        factor=norm>0.?std::ldexp(1.,std::clamp(-std::ilogb(norm),-120,120)):1.;
        for(size_t h=0;h<pair.data.size();++h)data[h]=C(input.data[h]*factor);
        return norm;
    }
    void combine(int first,C* data) {
        Z* dst=solution.col(first);
        for(size_t h=0;h<pair.data.size();++h)dst[h]=pair.data[h]+Z(data[h])/factor;
    }
};
#endif

template<class T,class Mesh> void compute(const Job& job,const Mesh& geom,double start) {
    omp_set_num_threads(job.threads);
    const int np=int(geom.points.size()),n=4*np;
    const int q=job.order?2*job.order*(job.order+2):2*int(job.grid->rays.size());
    const int count=job.check<0?np:std::min(np,job.check);
    const int width=job.tile?std::min(job.tile,q):q;
    double panel_waves=0.,panel_projection=0.;
    Matrix<T> panels(0,0);
#ifdef PRISM_CUDA
    FacetSolver<T> device;
    device.fast=job.tensor_lu;
    size_t need=sizeof(T)*(size_t(n)*n+size_t(width)*n*(job.order?2:1)+(job.order?size_t(width)*q:0));
    StreamTimes streamed{};
    KrylovStats iterative{};
    Refinement refinement;
    const bool refine=job.krylov && job.gmres.refine;
    if(job.krylov) {
        if((job.grid->replicas==1 && (q!=2 || !job.grid->explicit_beams)) || q>8192)
            throw std::invalid_argument("GMRES requires one incidence or up to 4096 sampled rays");
        if(job.gmres.paired && (job.check<=0 || job.grid->replicas<=1 || q%4))
            throw std::invalid_argument("ray pairs require an even sampled stream with physical checks");
        need=0;
    } else if(job.stream) {
        const size_t w=job.stream;
        const size_t front=w*(n+q)+2*w*w;
        const size_t back=w*w+2*w*q+size_t(q)*q;
        need=sizeof(T)*std::max(front,back)+tensor::bytes(int(w),tensor::width(int(w)));
        if(job.stream_bits==22)need+=4+22*std::min(size_t(8)<<20,w*std::max(w,size_t(q)))/4;
    } else if(device.fast) {
        const size_t rhs=job.tile?0:2*size_t(n)*q;
        need=std::max(need,sizeof(T)*(size_t(n)*n+rhs)+tensor::bytes(n,tensor::width(n)));
    }
    if(need+(192ULL<<20)>device.available_bytes())throw std::runtime_error("insufficient free VRAM for dense facets");
#endif
    const double setup=seconds();
    Matrix<T> a(0,0);
    bool accelerated=false;
#ifdef PRISM_CUDA
    QuadratureStats stats{};
    double matrix_error=0.,component_error=0.;
    const bool compare=std::filesystem::exists(job.dir+"/verify_gpu");
    accelerated=std::filesystem::exists(job.dir+"/gpu_weights");
    if(accelerated && !job.stream && !job.krylov) {
        if(!supported_on_device(geom))
            throw std::invalid_argument("unsupported GPU triangles, try --no-gpu-weights");
        device.a.reserve(size_t(n)*n);
        stats=build_on_device(geom,device.a.ptr,job.bits==64);
        device.peak=std::max(device.peak,stats.temporary_bytes+size_t(n)*n*sizeof(T));
        if(compare) {
            // Bounded row groups. Compare every coefficient before factorization.
            double norm=0.,delta=0.;
            for(int first=0;first<np;first+=128) {
                const int rows=std::min(128,np-first);
                auto reference=geom.template build<T>(first,rows);
                Matrix<T> section(4*rows,n);
                checked(cudaMemcpy2D(section.raw(),sizeof(T)*4*rows,device.a.ptr+4*first,
                        sizeof(T)*n,sizeof(T)*4*rows,n,cudaMemcpyDeviceToHost),"download operator rows");
                for(size_t j=0;j<section.data.size();++j) {
                    const Z x=reference.data[j],d=Z(section.data[j])-x;
                    norm+=std::norm(x);delta+=std::norm(d);
                    component_error=std::max(component_error,std::abs(d)/(1.+std::abs(x)));
                }
            }
            matrix_error=std::sqrt(delta/norm);
            if(!std::isfinite(matrix_error)) throw std::runtime_error("nonfinite GPU operator");
        }
    }
#endif
    if(!accelerated)a=geom.template build<T>(0,np);
    double assembly=seconds();
    const bool gpu_waves=accelerated && job.order>0 && (job.check>=0 || job.tile || job.stream || job.tensor_lu || job.lu_fallback);
    // A full check still needs the individual columns. Phase-coded checks
    // accumulate the same FP64 sums in order while reusing a single ray.
    const bool pipe=job.krylov && job.check>0 && job.grid->replicas>1;
    Matrix<T> b(n,pipe?2:(gpu_waves && job.check>=0?0:q)),obs(job.order && !gpu_waves?q:0,n);
    std::vector<directions::Mueller> sampled;
    Matrix<Z> right(0,0),compressed(0,0);
#ifdef PRISM_CUDA
    double wave_error=0.;
    if(job.tile || job.stream) {
        if(!gpu_waves)throw std::invalid_argument("missing panel geometry");
        if(job.tile)panels=Matrix<T>(q,q);
    } else if(gpu_waves) {
        wave_error=incoming_device(job,geom,device,q,compare);
        if(job.check>0)right=reduce_device(device,n,q);
    } else
#endif
    if(!pipe) {
        incoming(job,geom,b,obs);
        if(job.check>0)right=reduce(b);
    }
    double inputs=seconds();
    std::cerr<<np<<" nodes, "<<n<<" rows, "<<q<<" inputs, assembly "<<assembly-setup<<" s\n";
#ifdef PRISM_CUDA
    if(job.krylov) {
        if constexpr(std::is_same_v<T,C> && std::is_same_v<Mesh,Products>) {
            std::vector<directions::Position> pts;
            KrylovRay ray;
            if(refine) {
                refinement.setup(n,b.nc);
                if(job.check>0)right=Matrix<Z>(0,0);
                ray.defect=[&](int i,C* data) {
                    Matrix<Z> unused(0,0);
                    incoming(job,geom,refinement.input,unused,i);
                    if(job.check>0)add_codes(refinement.input,right,2*i);
                    return refinement.defect(geom,data);
                };
                ray.combine=[&](int i,C* data) {refinement.combine(pipe?0:2*i,data);};
            }
            if(pipe) {
                sampled.resize(job.grid->bins());
                ray.incident=[&](int i) {
                    const double tic=seconds();
                    incoming(job,geom,b,obs,i);
                    if(!refine)add_codes(b,right,2*i);
                    panel_waves+=seconds()-tic;
                };
                ray.observe=[&](int i) {
                    const double tic=seconds();
                    if(refine)add_codes(refinement.solution,compressed,2*i);
                    else add_codes(b,compressed,2*i);
                    if(!i) {
                        pts.reserve(np);
                        for(const auto& p:geom.points)pts.push_back({p.r,p.f.a,p.f.b,p.area});
                    }
                    const void* input=refine?static_cast<void*>(refinement.solution.raw()):static_cast<void*>(b.raw());
                    const auto bytes=directions::device_radiation_ray(*job.grid,pts,input,
                                                                     job.wavelength,i,sampled,!refine);
                    panel_projection+=seconds()-tic;
                    return bytes;
                };
            }
            iterative=krylov_solve(geom,b.raw(),job.gmres,device.ctx.blas,device.ctx.solver,stats,q/2,(pipe||refine)?&ray:nullptr);
            assembly+=iterative.assembly;
            inputs+=iterative.assembly;
            device.peak=std::max(device.peak,iterative.peak);
        } else throw std::invalid_argument("GMRES requires an FP32 patch solve");
    } else if(job.stream) {
        if constexpr(std::is_same_v<T,C> && std::is_same_v<Mesh,Products>) {
            streamed=stream_project(job,geom,device,q,b,panels,right,compressed,stats);
            panel_waves=streamed.waves;
            panel_projection=streamed.projection;
            assembly+=streamed.assembly;
            inputs+=streamed.assembly;
        } else throw std::invalid_argument("streamed LU requires an FP32 patch solve");
    } else if(job.tile) {
        const auto times=panel_solve(job,geom,device,b,panels,right,compressed);
        panel_waves=times.waves;
        panel_projection=times.projection;
    } else if(gpu_waves) {
        device.decompose(n);
        device.substitute(n,q);
        if(job.check>0)compressed=reduce_device(device,n,q);
        if(job.check<0)device.b.get(b.raw(),b.data.size());
    } else {
        if(a.nr)device.a.put(a.raw(),a.data.size());
        device.b.put(b.raw(),b.data.size());
        device.decompose(n);
        device.substitute(n,q);
        if(count || !job.order)device.b.get(b.raw(),b.data.size());
    }
    device.record_peak();
#else
    solve(a,b);
#endif
    const double solution=seconds();
    std::vector<T>().swap(a.data);
#ifdef PRISM_CUDA
    device.a.release();device.workspace.release();
#endif
    Verification error;
    if(count) {
#ifdef PRISM_CUDA
        if(refine)error=residual(job,geom,right,refinement.solution,count,std::move(compressed));
        else
#endif
        error=residual(job,geom,right,b,count,std::move(compressed));
    }
    std::vector<Z>().swap(right.data);
    const double checks=seconds();
#ifdef PRISM_CUDA
    if(!(error.largest<=tensor_residual_limit) || !std::isfinite(error.frobenius)) {
        if(job.tensor_lu)throw TensorRetry("FP64 residual exceeds tolerance");
        if(job.krylov)throw std::runtime_error("FP64 residual exceeds tolerance after GMRES");
        if(job.stream || job.lu_fallback)throw std::runtime_error("FP64 residual exceeds tolerance after pivoting");
    }
#endif
    if(!std::isfinite(error.largest))throw std::runtime_error("invalid residual");
    double csca=0.,cext=0.,reciprocity=0.,column_defect=0.;
    const bool native_t=std::filesystem::exists(job.dir+"/native_t");
    if(native_t && (!job.order || !std::is_same_v<T,C>))
        throw std::invalid_argument("native scratch requires an FP32 T matrix");
    if(job.order) {
        Matrix<T> t=(job.tile || job.stream)?std::move(panels):Matrix<T>(q,q);
#ifdef PRISM_CUDA
        if(!job.tile && !job.stream) {
            // In direct GPU mode project() treats host RHS columns as
            // extra incident beams. A complete audit only needed a copy
            // of the q solved modes, which has already been checked.
            if(gpu_waves && b.nc)b=Matrix<T>(n,0);
            device.project(obs,b,t,q);
        }
#else
        multiply(obs,b,t);
#endif
        std::vector<int> opposite(q),sign(q);
        for(int l=1,j=0;l<=job.order;++l)for(int m=-l;m<=l;++m)
            for(int pol=1;pol>=0;--pol,++j) {
                opposite[j]=j-4*m;
                // Y_lp(-d) = (-1)^(m+1) conjugate(Y_l,-m,p(d)).
                sign[j]=parity(m);
            }
        double norm=0.,ext=0.,gap=0.;
        std::ofstream out(job.dir+"/t.bin",std::ios::binary);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        // Read short adjacent strips of the reciprocal transpose while
        // converting the T columns. Keep one bounded, ordered output buffer.
        constexpr int tile=8;
        const int width=std::min(q,std::max(tile,std::min(16*tile,
            int((size_t(32)<<20)/(sizeof(Z)*q*tile))*tile)));
        // A private scratch file can retain the original complex<float>
        // representation. All audit reductions still use double precision.
        std::vector<Z> cols(native_t?0:size_t(width)*q);
        std::vector<double> power(width),errors(width);
        for(int start=0;start<q;start+=width) {
            const int count=std::min(width,q-start);
            #pragma omp parallel for schedule(static) if(q>=512 && count>tile)
            for(int off=0;off<count;off+=tile) {
                double norm2[tile]={},diff2[tile]={};
                const int num=std::min(tile,count-off);
                for(int i=0;i<q;++i) {
                    auto mirror=t.col(opposite[i]);
                    for(int s=0;s<num;++s) {
                        const int j=start+off+s;
                        const Z value(t(i,j));
                        if(!native_t)cols[size_t(off+s)*q+i]=value;
                        norm2[s]+=std::norm(value);
                        diff2[s]+=std::norm(value-double(sign[i]*sign[j])*Z(mirror[opposite[j]]));
                    }
                }
                for(int s=0;s<num;++s) {
                    power[off+s]=norm2[s];
                    errors[off+s]=diff2[s];
                }
            }
            for(int s=0;s<count;++s) {
                const double diag=t(start+s,start+s).real();
                norm+=power[s];ext-=diag;gap+=errors[s];
                const auto v=power[s]+diag;
                column_defect=std::max(column_defect,(job.loss?std::max(0.,v):std::abs(v))/(1.+power[s]));
            }
            if(native_t)out.write(reinterpret_cast<const char*>(t.col(start)),sizeof(T)*q*count);
            else out.write(reinterpret_cast<const char*>(cols.data()),sizeof(Z)*q*count);
        }
        out.close();
        reciprocity=std::sqrt(gap/std::max(norm,1.e-300));
        csca=norm*sq(job.wavelength)/(2*pi);
        cext=ext*sq(job.wavelength)/(2*pi);
#ifdef PRISM_CUDA
        if(job.tensor_lu && !(std::isfinite(cext) && std::isfinite(csca) && std::isfinite(reciprocity)))
            throw TensorRetry("nonfinite T-matrix");
#endif
    } else if(pipe) {
        // Only publish the accumulated matrices after the independent
        // FP64 operator check has succeeded.
        directions::dump(job.dir+"/mean.bin",sampled.data(),sampled.size());
    } else {
        std::vector<directions::Position> pts;
        pts.reserve(np);
        for(const auto& pt:geom.points)pts.push_back({pt.r,pt.f.a,pt.f.b,pt.area});
#ifdef PRISM_CUDA
        device.release_arrays();
        if(refine)directions::device_radiation(*job.grid,pts,refinement.solution.raw(),false,false,
                                                job.wavelength,job.dir);
        else directions::device_radiation(*job.grid,pts,b.raw(),job.bits==32,
            job.bits==32 && !job.grid->single() && !job.grid->explicit_beams,job.wavelength,job.dir);
#else
        directions::radiation(*job.grid,pts,b,job.wavelength,job.dir);
#endif
    }
    const double stop=seconds();
    std::ofstream out(job.dir+"/solver.json");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(16)<<"{\n";
    auto field=[&](const char* key,auto value){out<<"  \""<<key<<"\": "<<value<<",\n";};
    field("points",np);field("unknowns",n);field("columns",q);
    if(native_t)field("native_t_bytes",sizeof(T)*size_t(q)*q);
    field("residual_sites",count);field("residual_max",error.largest);
    field("residual_columns",error.columns);field("residual_frobenius",error.frobenius);
    field("residual_mode",job.check<0?"\"full\"":count?"\"phase_coded\"":"\"off\"");
    if(job.grid && job.grid->replicas>1)field("rqmc_batches",job.grid->replicas);
    if(job.tile)field("gpu_tile",width);
    field("setup_s",setup-start);field("assembly_s",assembly-setup);field("waves_s",inputs-assembly+panel_waves);
    field("solve_s",solution-inputs-panel_waves-panel_projection);
    field("residual_s",checks-solution);field("projection_s",stop-checks+panel_projection);
    if(job.order) {
        field("csca",csca);field("cext",cext);field("reciprocity",reciprocity);
        field("column_defect",column_defect);
    }
#ifdef PRISM_CUDA
    field("tensor_lu",job.tensor_lu?"true":"false");
    field("lu_fallback",job.lu_fallback?"true":"false");
    field("factor_s",device.factor_s);field("triangular_s",device.triangular_s);
    if(job.lu_fallback)field("retry_s",job.retry_s);
    if(job.tensor_lu)field("lu_block",tensor::width(job.stream?job.stream:n));
    if(job.stream) {
        field("stream_bits",job.stream_bits);
        field("stream_gauss_width",streamed.gauss_width);
        field("stream_gauss_project",streamed.gauss_project?"true":"false");
        field("stream_gauss_back",streamed.gauss_back?"true":"false");
        field("stream_gauss_tri",streamed.gauss_tri?"true":"false");
        field("stream_rows",job.stream);field("stream_blocks",(n+job.stream-1)/job.stream);
        field("stream_upper_bytes",streamed.upper);field("stream_update_s",streamed.updates);
        field("stream_pinned_bytes",streamed.pinned);field("stream_back_s",streamed.back);
        field("stream_transfer_wait_s",streamed.transfer);
        field("stream_send_s",streamed.send);field("stream_get_s",streamed.get);
        field("stream_pin_limit_bytes",streamed.pin_limit);
        field("stream_registered_bytes",streamed.registered);
        field("stream_prefetch_bytes",streamed.prefetched);
        field("stream_drain_bytes",streamed.drained);
        field("stream_rhs_cache_request_bytes",job.rhs_cache);
        field("stream_rhs_cache_bytes",streamed.cached);
        field("stream_rhs_cache_rows",streamed.cached_rows);
        field("stream_rhs_upload_saved_bytes",streamed.saved_upload);
        field("stream_rhs_download_saved_bytes",streamed.saved_download);
        field("stream_pin_alloc_s",streamed.alloc);field("stream_pin_free_s",streamed.release);
        field("stream_upload_bytes",streamed.uploaded);field("stream_download_bytes",streamed.downloaded);
    }
    if(job.krylov) {
#ifdef PRISM_MLFMA
        field("mlfma_applications",iterative.ml_applications);
        field("mlfma_compact",job.gmres.compact_waves?"true":"false");
        field("mlfma_tuned",job.gmres.tuned_waves?"true":"false");
        field("mlfma_early_checks",iterative.early_checks);
        field("mlfma_leaf",job.gmres.wave_leaf);
        field("mlfma_audit_rejected",iterative.ml_rejected?"true":"false");
        field("mlfma_timed_audit",iterative.ml_timed_audit?"true":"false");
        if(iterative.ml_gap>=0.)field("mlfma_first_gap",iterative.ml_gap);
        if(iterative.probe_pairs) {
            field("mlfma_timing_rejected",iterative.ml_slower?"true":"false");
            field("mlfma_probe_pairs",iterative.probe_pairs);
            field("mlfma_probe_s",iterative.ml_probe);
            field("direct_probe_s",iterative.direct_probe);
        }
        field("mlfma_levels",iterative.ml_levels);
        field("mlfma_local_pairs",iterative.ml_direct);
        field("mlfma_bytes",iterative.ml_bytes);
#endif
#ifdef PRISM_PFFT
        field("pfft_applications",iterative.fft_applications);
        field("pfft_batch_used",job.gmres.fft_batch);
        field("pfft_step_used",job.gmres.fft_step);
        field("pfft_width_used",job.gmres.fft_width);
        field("pfft_radius_used",job.gmres.fft_radius);
        field("pfft_grouped",job.gmres.fft_grouped?"true":"false");
        field("pfft_fused_axes",iterative.fft_fused);
        if(job.gmres.near_orbits) {
            field("pfft_near_group",24);
            field("pfft_correction_group",job.gmres.correction_orbits?24:1);
        }
        field("pfft_correction_pairs",iterative.fft_pairs);
        field("pfft_bytes",iterative.fft_bytes);
#endif
        field("gmres_split_phase",iterative.fast?"true":"false");
        field("gmres_ray_stream",pipe?"true":"false");
        field("gmres_rhs_columns",b.nc);
        field("gmres_iterations",iterative.iterations);field("gmres_cycles",iterative.cycles);
        field("gmres_recycle_requested",job.gmres.recycle);
        field("gmres_check_period_requested",job.gmres.check_period);
        field("gmres_block_requested",job.gmres.block);
        field("gmres_schur_used",job.gmres.schur?"true":"false");
        if(!job.gmres.regions.empty())field("gmres_joined_regions",iterative.regions);
        field("gmres_panel_mode",job.gmres.panels);
        field("gmres_panel_bytes",iterative.panel_bytes);
        field("gmres_panel_tiles",iterative.panel_tiles);
        field("gmres_panel_applications",iterative.panel_calls);
        field("gmres_coarse_requested",job.gmres.coarse);
        field("gmres_coarse_sites",iterative.coarse_sites);
        field("gmres_coarse_bytes",iterative.coarse_bytes);
        field("gmres_coarse_setup_bytes",iterative.coarse_setup_bytes);
        field("gmres_coarse_setup_s",iterative.coarse_setup);
        field("gmres_mixed_quadrature",job.gmres.mixed?"true":"false");
        if(refine) {
            field("defect_sites",np);field("defect_rays",iterative.defect_rays);
            field("defect_relative",iterative.defect_relative);field("defect_s",iterative.defect_s);
            field("correction_s",iterative.correction_s);field("correction_rtol",KrylovOptions::correction_rtol);
            field("correction_iterations",iterative.correction_iterations);
            field("correction_relative",iterative.correction_relative);field("accumulation_bits",64);
        }
        field("gmres_blocks",iterative.blocks);field("gmres_block_bytes",iterative.block_bytes);
        field("gmres_block_setup_bytes",iterative.block_setup_bytes);
        field("gmres_block_setup_s",iterative.block_setup);
        field("gmres_operator_retained",job.gmres.retain?"true":"false");
        field("gmres_operator_reused",iterative.operator_reused?"true":"false");
        if(job.gmres.paired) {
            field("gmres_paired_products",iterative.paired_products);
            field("gmres_paired_bytes",iterative.paired_bytes);
        }
        if(job.gmres.seed) {
            field("gmres_seed_retained",job.gmres.save_seed?"true":"false");
            field("gmres_initial_products",iterative.initial_products);
            field("gmres_initial_rejected",iterative.initial_rejected);
            field("gmres_interpolate_s",iterative.interpolate_s);
        }
        field("gmres_reused",iterative.reused);field("gmres_estimated",iterative.estimated);
        field("gmres_applications",iterative.applications);field("gmres_apply_s",iterative.apply);
        field("gmres_residual",iterative.residual);field("gmres_storage_bytes",iterative.storage);
        field("gmres_near_pairs",iterative.near);field("gmres_planar_pairs",iterative.planar);
        field("gmres_host_bytes",iterative.host);field("gmres_window_bytes",iterative.window);
        field("gmres_windows",iterative.windows);field("gmres_upload_bytes",iterative.uploaded);
    }
    field("gpu_array_bytes",device.peak);
    field("gpu_weights",accelerated?"true":"false");
    field("gpu_waves",gpu_waves?"true":"false");
    if(compare && gpu_waves)field("waves_relative_error",wave_error);
    if(accelerated) {
        field("near_pairs",stats.pairs);field("near_strips",stats.strips);field("near_samples",stats.samples);
        field("near_batches",stats.batches);field("near_temporary_bytes",stats.temporary_bytes);
        field("far_pairs_s",stats.far);field("near_plan_s",stats.prepare);field("near_integrate_s",stats.integrate);
        if(compare) {
            field("operator_relative_error",matrix_error);
            field("operator_max_component",component_error);
        }
    }
#endif
    out<<"  \"total_s\": "<<stop-start+job.retry_s<<"\n}\n";
}
template<class T> void run(const Job& job) {
    const double start=seconds();
    const Z index(job.m,job.loss);
    if(job.degree==3) {
        Products geom(job.corners,job.dir+"/patches",index,job.quadrature,job.reach);
        compute<T>(job,geom,start);
    } else {
        Geometry geom(job.corners,job.degree,index,job.quadrature,job.reach);
        compute<T>(job,geom,start);
    }
}
} // namespace prism::facets

#ifdef PRISM_CUDA
using BatchSlot=prism::facets::OperatorSlot;
#else
struct BatchSlot {};
#endif
static void execute(const std::string& path,[[maybe_unused]] BatchSlot* slot=nullptr) {
    prism::facets::Job job(path);
#ifdef PRISM_CUDA
    job.select_operator(slot);
    if(job.tensor_lu) {
        const double start=prism::seconds();
        try {
            prism::facets::run<prism::C>(job);
            return;
        } catch(const prism::facets::TensorRetry& e) {
            // The input remains immutable. Never pivot the partially factored buffer.
            std::cerr<<e.what()<<", rebuilding with pivoted cuSOLVER\n";
            job.tensor_lu=false;
            job.lu_fallback=true;
            job.retry_s=prism::seconds()-start;
        }
    }
#endif
    if(job.bits==64)prism::facets::run<prism::Z>(job);
    else prism::facets::run<prism::C>(job);
}

int main(int argc,char** argv) {
    try {
        if(argc!=2)throw std::invalid_argument("usage: facets input_directory | --batch");
        if(std::string(argv[1])=="--batch") {
            std::string path;
            BatchSlot slot;
            while(std::getline(std::cin,path)) {
                execute(path,&slot);
                std::cout<<"BEM_JOB_COMPLETE"<<std::endl;
            }
        } else execute(argv[1]);
    } catch(const std::exception& e){ std::cerr<<e.what()<<"\n";return 1; }
}
