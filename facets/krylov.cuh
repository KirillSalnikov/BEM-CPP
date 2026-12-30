// Matrix-free application of the same four-current Müller discretization.
// This file is included inside prism::facets, after the mapped quadrature.
// A single residual polynomial acts on both polarizations. Their common
// geometry and Green functions are evaluated once per source/target pair.
#pragma once
namespace mfree {

#include "surface_seed.hpp"
#include "matvec.cuh"
#include "near_orbit.hpp"
#include "panel_products.cuh"
template<bool reuse=false,bool paired=false>
__global__ void corrected_field(Layout g,const F* in,F* out,int first,int end,const unsigned* rev=nullptr,
                                const F* second=nullptr,F* other=nullptr) {
    constexpr int polarizations=paired?4:2;
    const int i=first+blockDim.y*blockIdx.x+threadIdx.y,lane=threadIdx.x;
    if(i>=end)return;
    const auto t=g.sites[i];
    const bool reflected=reuse && (rev[i]&NearOrbit::flip);
    const float sign=reflected?-1.f:1.f;
    F val[polarizations][4]{};
    for(int p=t.start;p<t.end;++p) {
        const auto s=g.intervals[p];
        const bool self=s.slot<0;
        const size_t start=self?-1-s.slot:s.slot;
        for(int j=s.begin+lane;j<s.end;j+=32) {
            const F* row=g.saved+4*(start+(self?1:3)*(j-s.begin));
            #pragma unroll
            for(int u=0;u<2;++u) {
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const int o=2*u+v;
                    const F c=self?F{}:row[o],cc=self?F{}:row[4+o],a=row[(self?0:8)+o].times_i();
                    #pragma unroll
                    for(int h=0;h<polarizations;++h) {
                        // Pull the four current components into the representative
                        // basis. J is polar, K axial. Their local parities are
                        // (det Q,1) and (1,det Q), respectively.
                        const int l=reflected?int(rev[j]&~NearOrbit::flip):j;
                        const F* input=(h<2?in:second)+4*(l+(h%2)*g.nodes);
                        const F electric=reuse && !v ? input[v]*sign : input[v];
                        const F magnetic=reuse && v ? input[v+2]*sign : input[v+2];
                        val[h][u]=val[h][u]-c*electric-a*magnetic;
                        val[h][u+2]=val[h][u+2]-cc*magnetic+a*electric;
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int h=0;h<polarizations;++h) {
        const int addr=4*(i+(h%2)*g.nodes);
        const F* x=h<2?in:second;
        F* y=h<2?out:other;
        #pragma unroll
        for(int u=0;u<4;++u) {
            const F total=sum(val[h][u]);
            if(!lane) {
                const auto f=y[addr+u]+(reuse && (u==0||u==3)?total*sign:total);
                y[addr+u]=x[addr+u]+(u>=2?g.mat.scale*f:f);
            }
        }
    }
}
#ifdef PRISM_MLFMA
#include "../experiments/mlfma/waves.cuh"
#endif

struct Operator {
#ifdef PRISM_MLFMA
    std::unique_ptr<wave::Solver> ml_solver;
    bool compact=false;
#endif
#ifdef PRISM_PFFT
    std::unique_ptr<DeviceFFT> fft;
    int fft_batch=2;
    float fft_radius=Correction::radius;
    DeviceBuffer<NativeGrid::Offset> offsets_fft;
    DeviceBuffer<Correction> corrections;
#endif
    Layout view{};
    DeviceBuffer<PointData> sites;
    DeviceBuffer<Plane> planes;
    DeviceBuffer<Range> intervals;
    DeviceBuffer<unsigned> rev;
    DeviceBuffer<int> target_row,source_image;
    DeviceBuffer<float4> source;
    bool fast=false,solving_defect=false;
    DeviceBuffer<float2> saved;
    // Each band owns entire targets. Slot indices restart at zero per band.
    struct Band {int first,end;size_t offset,items;TileRange tiles{};};
    PanelProducts panels;
    std::vector<Band> bands;
    struct Patch {int first,count;};
    std::vector<Patch> patches;
    std::vector<std::vector<Patch>> regions;
    std::unique_ptr<float2[]> host;
    size_t resident=0,tables=0;
    int block_batch=0;
    KrylovStats& stats;

    Operator(const Products& g,const KrylovOptions& opts,QuadratureStats& info,KrylovStats& stats)
        : stats(stats) {
        const double tic=seconds();
        const int np=int(g.points.size());
        if(!supported_patches(g)||np<=0||np>10000000)
            throw std::invalid_argument("unsupported GPU patch geometry for GMRES");
        const auto& m=g.material;
        const auto jump=.5*(Z(1.)+m.eps),scale=1./jump;
        auto pair=[](Z z)->F{return {float(z.real()),float(z.imag())};};
        mapped::Medium mat{{m.m.real(),m.m.imag()},{m.eps.real(),m.eps.imag()},m.scale};
        if(opts.parent.size()!=g.triangles.size())
            throw std::invalid_argument("missing planar parents");
        std::vector<int> parent(np);
        for(size_t j=0;j<g.triangles.size();++j) {
            const auto& s=g.triangles[j];
            std::fill_n(parent.data()+s.first,s.count,opts.parent[j]);
        }
        std::vector<std::vector<mapped::JobPair>> near(np);
        {
            const NearIndex index(g.triangles,g.reach);
            #pragma omp parallel for schedule(dynamic,32)
            for(int i=0;i<np;++i) {
                const auto r=g.points[i].r;
                index.query(r,[&](int j) {
                    const auto& s=g.triangles[j];
                    const bool self=i>=s.first && i<s.first+s.count;
                    V x=s.f.local(r-s.a);
                    if(self)x.z=0.;
                    const V foot=self?x:s.closest(x);
                    if(self || (x-foot).norm2()<sq(g.reach))near[i].push_back({x,foot,i,j,self});
                });
            }
        }
#ifdef PRISM_MLFMA
        compact=opts.compact_waves;
        ml::Tree tree(g,near,compact,opts.wave_leaf,opts.tuned_waves);
#endif
        // Once the intervals are known, build bands from the same byte
        // counts as the external planner. Keeping whole targets in one
        // band preserves both the accumulation order and diagonal term.
        constexpr size_t unit=4*sizeof(float2);
        std::vector<size_t> lengths(np);
        size_t used=0,nranges=0,maps=0;
        for(const auto& tri:g.triangles) {
            maps+=sizeof(mapped::Details)+sizeof(mapped::Node)*tri.width;
            for(const auto& row:tri.transfer)maps+=sizeof(double)*row.size();
        }
        for(int i=0;i<np;++i) {
            nranges+=near[i].size();
            for(const auto& k:near[i]) {
                const auto& s=g.triangles[k.patch];
                const bool flat=parent[i]==opts.parent[k.patch];
                lengths[i]+=(flat?1:3)*s.count;
                stats.near+=s.count;
                if(flat)stats.planar+=s.count;
            }
            used+=lengths[i];
        }
        if(nranges>2147483647ULL)
            throw std::runtime_error("too many near intervals for GMRES");
        NearOrbit orbit;
        const bool shared=opts.near_orbits;
        if(shared) {
            const size_t uncompressed=used;
            used=orbit.build(g,opts.parent,near,uncompressed,opts.correction_orbits);
            std::cerr<<"D6h near "<<uncompressed*unit<<" -> "<<used*unit<<" + "
                <<orbit.reverse.size()*sizeof(unsigned)<<" bytes for maps"<<std::endl;
        }
        stats.storage=used*unit;
        if(shared && opts.panels)throw std::invalid_argument("grouped panels require uncompressed intervals");
        stats.panel_bytes=panels.plan(opts.panels,nranges,stats.storage);
        const size_t metadata=stats.panel_bytes+size_t(np)*(sizeof(PointData)+sizeof(Plane))+nranges*sizeof(Range)
                             +orbit.reverse.size()*sizeof(unsigned)
                             +(orbit.target_row.size()+orbit.source_image.size())*sizeof(int);
        const int steps=opts.restart+opts.recycle;
        const int vectors=steps+3+2*opts.recycle+int(opts.recycle>0)
                          +int(opts.block>0 || opts.coarse>0)*(1+int(opts.check_period>1));
        const size_t arnoldi=(size_t(vectors)*8*np+steps)*sizeof(float2)+size_t(np)*8*sizeof(float4);
        if(opts.block) {
            if(opts.block<1 || opts.block>1024 || opts.near_orbits)
                throw std::invalid_argument("invalid local GMRES block size or compressed intervals");
            const size_t b=opts.block,width=2*b;
            // Bisection lists children of a planar facet consecutively.
            // Grouping them here changes only the right inverse. Correction
            // intervals and the physical quadrature stay on the original mesh.
            if(!opts.regions.empty()) {
                if(!opts.schur || opts.regions.size()!=g.triangles.size())
                    throw std::invalid_argument("inconsistent Schur regions");
                // Regions need not be contiguous. Store ranges, not a second node list.
                regions.resize(g.triangles.size());
                for(size_t j=0;j<g.triangles.size();++j) {
                    const auto& s=g.triangles[j];
                    regions.at(opts.regions[j]).push_back({s.first,s.count});
                }
                for(const auto& region:regions)if(!region.empty()) {
                    size_t nodes=0;
                    for(const auto& patch:region)nodes+=patch.count;
                    stats.blocks+=(nodes+b-1)/b;
                    ++stats.regions;
                }
            } else {
                for(size_t j=0;j<g.triangles.size();j++) {
                    const auto& s=g.triangles[j];
                    if(opts.tuned_waves && j && opts.parent[j]==opts.parent[j-1])
                        patches.back().count+=s.count;
                    else patches.push_back({s.first,s.count});
                }
                for(const auto& patch:patches)stats.blocks+=(patch.count+b-1)/b;
            }
            const size_t matrix=width*width*sizeof(float2),systems=2*stats.blocks;
            if(opts.schur && (b<64 || b>512 || b%32 || stats.blocks>65535))
                throw std::invalid_argument("unsupported Schur block layout");
            stats.block_bytes=systems*(opts.schur?matrix/2:matrix)+stats.blocks*b*(16*sizeof(float2)+sizeof(int));
            const size_t bytes=(opts.schur?2:1)*matrix+(width+1)*sizeof(int)+2*sizeof(float2*);
            size_t chunk=std::min(systems,(size_t(32)<<20)/matrix);
            if(opts.schur && b==512) {
                // Arnoldi storage is absent during setup. Fit more independent
                // systems in that same budget for the largest blocks. Retain
                // the existing batched BLAS path on smaller blocks.
                const size_t room=std::min(arnoldi,size_t(256)<<20)/bytes;
                chunk=std::min(systems,std::max(chunk,room));
            }
            if(opts.schur)chunk-=chunk%2;
            block_batch=int(chunk);
            stats.block_setup_bytes=stats.block_bytes+chunk*bytes;
        }
        if(opts.coarse) {
            if(opts.coarse<1 || opts.coarse>256 || shared)
                throw std::invalid_argument("invalid coarse group size or compressed intervals");
            const size_t span=opts.coarse;
            for(const auto& s:g.triangles)stats.coarse_sites+=(s.count+span-1)/span;
            if(stats.coarse_sites>4096)throw std::runtime_error("increase --gmres-coarse to reduce the coarse system");
            const size_t width=4*stats.coarse_sites, matrix=width*width*sizeof(float2);
            stats.coarse_bytes=stats.coarse_sites*span*8+matrix+6*width*sizeof(float2);
            stats.coarse_setup_bytes=stats.coarse_bytes+2*matrix+(width+1)*sizeof(int);
        }
        // Invert the coarse matrix first. Its temporary LU and workspace
        // are released before allocating the local block inverses.
        const size_t work=std::max(stats.coarse_bytes+std::max(arnoldi+stats.block_bytes,
                                     stats.block_setup_bytes),stats.coarse_setup_bytes);
        const size_t scratch=std::max(work,(size_t(256)<<20)+maps);
        size_t available,total;
        checked(cudaMemGetInfo(&available,&total),"query GMRES memory");
        // Account for the angular tree BEFORE choosing the resident prefix.
        // Otherwise a host window can fill the budget and crowd out MLFMA.
#ifdef PRISM_MLFMA
        constexpr size_t reserve=128ULL<<20;
        const size_t cap=std::min(opts.budget,available>reserve?available-reserve:0);
        if(cap<=metadata+scratch)throw std::runtime_error("insufficient memory for MLFMA");
        ml_solver=std::make_unique<wave::Solver>(g,tree,cap-metadata-scratch);
        stats.ml_levels=int(tree.levels.size());
        stats.ml_bytes=ml_solver->bytes;
        stats.ml_direct=tree.direct;
        std::cerr<<"MLFMA "<<stats.ml_levels<<" levels, "<<stats.ml_bytes
                 <<" bytes, "<<tree.direct<<" local pairs\n";
#endif
        // The pFFT grid is allocated after near assembly. Leave its planned
        // space free now. Count the measured allocation only once in peak.
        const size_t fixed=metadata+scratch+stats.ml_bytes;
        if(opts.fft_reserve>=opts.budget)throw std::runtime_error("insufficient memory for pFFT");
        const size_t near_budget=opts.budget-opts.fft_reserve;
        // Compact panels keep all original weights in RAM. Only direct
        // checks (and preconditioner setup) read those FP32 bands.
        size_t limit=panels.small()?0:used;
        if(!panels.small() && opts.window && fixed+stats.storage>near_budget) {
            limit=near_budget>fixed+opts.window?(near_budget-fixed-opts.window)/unit:0;
        }
        int first=0;
        if(shared) {
            if(used>limit)throw std::runtime_error("D6h near corrections must fit GPU budget");
            first=np;resident=used;
        } else while(first<np && resident+lengths[first]<=limit)resident+=lengths[first++];
        if(resident)bands.push_back({0,first,0,resident});
        size_t offset=resident;
        while(first<np) {
            const int begin=first;
            size_t items=0;
            while(first<np && items+lengths[first]<=opts.window/unit)items+=lengths[first++];
            if(!items)throw std::runtime_error("a GMRES near target exceeds the window");
            bands.push_back({begin,first,offset,items});
            offset+=items;
            stats.window=std::max(stats.window,items*unit);
            ++stats.windows;
        }
        stats.host=stats.storage-resident*unit;
        tables=metadata+resident*unit+stats.window+stats.ml_bytes;
        const size_t need=tables+scratch;
        std::cerr<<"packed "<<stats.near<<" corrected pairs, "<<stats.storage<<" bytes, "
                 <<stats.host<<" on host, "<<need<<" total required on GPU\n";
        if(need>near_budget || need+opts.fft_reserve+(128ULL<<20)>available)
            throw std::runtime_error("insufficient GPU memory for near interactions and GMRES basis");
        std::vector<Range> offsets;
        std::vector<PointData> coordinates;
        std::vector<Plane> frames;
        coordinates.reserve(np);frames.reserve(np);offsets.reserve(nranges);
        std::vector<int> last_tile(opts.panels?2*g.triangles.size():0);
        for(auto& band:bands) {
            const int start_row=int(offsets.size());
            if(band.items>2147483647ULL)throw std::runtime_error("GMRES band exceeds packed indexing limit");
            size_t slot=0;
            for(int i=band.first;i<band.end;++i) {
                const auto& p=g.points[i];
                const int start=int(offsets.size());
                bool diagonal=false;
                for(auto& k:near[i]) {
                    const auto& s=g.triangles[k.patch];
                    const bool flat=parent[i]==opts.parent[k.patch];
                    if(!shared)k.slot=flat?-1-int(slot):int(slot);
                    diagonal|=k.self;
                    offsets.push_back({s.first,s.first+s.count,k.slot});
                    if(!shared||orbit.owner[i])slot+=(flat?1:3)*s.count;
                }
                if(!diagonal)throw std::runtime_error("missing self interaction");
                coordinates.push_back({p.r.x,p.r.y,p.r.z,float(p.area/(4*pi)),start,int(offsets.size())});
                const auto a=p.f.a,b=p.f.b;
                frames.push_back({{float(a.x),float(a.y),float(a.z)},{float(b.x),float(b.y),float(b.z)}});
            }
            if(slot!=band.items)throw std::logic_error("inconsistent GMRES near band");
            if(opts.panels)band.tiles=panels.append(last_tile,near,band.first,band.end,start_row);
        }
        if(opts.panels) {
            stats.panel_tiles=panels.list.size();
            // Preflight budgets allow one tile per interval. Report actual array sizes.
            const size_t unused=(nranges-stats.panel_tiles)*sizeof(Tile);
            stats.panel_bytes-=unused;
            tables-=unused;
            panels.allocate(nranges,stats.storage);
        }
        if(shared)rev.put(orbit.reverse.data(),orbit.reverse.size());
        mapped::upload(sites,coordinates);mapped::upload(planes,frames);mapped::upload(intervals,offsets);
        std::vector<Range>().swap(offsets);
        std::vector<Plane>().swap(frames);
        std::vector<PointData>().swap(coordinates);
        saved.reserve(4*resident+stats.window/sizeof(float2));
        if(stats.host)host.reset(new float2[stats.host/sizeof(float2)]);
        mapped::Engine engine;
        engine.setup(g);
        // Slots already encode which curl components vanish. Integrate
        // single-face jobs separately, without permuting the final rows.
        std::vector<mapped::JobPair> jobs[2];
        for(const auto& band:bands) {
            const bool streamed=band.offset>=resident;
            float2* dst=saved.ptr+(streamed?4*resident:0);
            auto flush=[&](bool flat) {
                if(flat)engine.near<float,true>(g,nullptr,mat,jobs[1],info,0,np,dst,opts.mixed);
                else engine.near<float>(g,nullptr,mat,jobs[0],info,0,np,dst,opts.mixed);
                jobs[flat].clear();
            };
            for(int i=band.first;i<band.end;++i) {
                if(!shared || orbit.owner[i]) {
                    for(const auto& job:near[i]) {
                        const bool flat=job.slot<0;
                        jobs[flat].push_back(job);
                        if(jobs[flat].size()>=8192)flush(flat);
                    }
                }
                std::vector<mapped::JobPair>().swap(near[i]);
            }
            for(bool flat:{false,true})if(!jobs[flat].empty())flush(flat);
            if(panels.small()) {
                Layout tmp{};
                tmp.intervals=intervals.ptr;
                tmp.saved=reinterpret_cast<F*>(dst);
                panels.pack(tmp,band.offset,band.tiles);
            }
            if(streamed)saved.get(host.get()+4*(band.offset-resident),4*band.items,4*resident);
        }
        stats.peak=tables+std::max(info.temporary_bytes,work);
        if(stats.peak>opts.budget)throw std::runtime_error("GMRES arrays exceed budget");
#ifdef PRISM_PFFT
        const size_t fft_cap=std::min<size_t>(opts.budget,available-(128ULL<<20));
        if(stats.peak>=fft_cap)throw std::runtime_error("insufficient GPU memory for pFFT");
        if(opts.correction_orbits) {
            target_row.put(orbit.target_row.data(),orbit.target_row.size());
            source_image.put(orbit.source_image.data(),orbit.source_image.size());
            std::vector<int>().swap(orbit.source_image);
        }
        fft_batch=opts.fft_batch;
        fft_radius=float(opts.fft_radius);
        NativeGrid grid(g,fft_cap-stats.peak,opts.correction_orbits?orbit.owner.data():nullptr,opts);
        if(opts.correction_orbits)std::cerr<<"D6h pFFT stored "<<grid.pairs.size()<<" corrections"<<std::endl;
        fft=std::move(grid.fft);
        stats.fft_fused=fft->fused_axes();
        offsets_fft.put(grid.offsets.data(),grid.offsets.size());
        if(!grid.pairs.empty())corrections.put(grid.pairs.data(),grid.pairs.size());
        stats.fft_pairs=grid.pairs.size();
        stats.fft_bytes=fft->bytes()+grid.pairs.size()*sizeof(Correction)+grid.offsets.size()*sizeof(NativeGrid::Offset);
        stats.peak+=stats.fft_bytes;
        tables+=stats.fft_bytes;
#endif
        stats.assembly=seconds()-tic;
        info.prepare=stats.assembly-info.integrate;
        double bound2=0.;
        for(const auto& p:g.points)bound2=std::max(bound2,p.r.norm2());
        const double step=std::exp2(std::ceil(std::log2(std::max(1.,std::sqrt(bound2))/2046.)));
        fast=step<=.5 && g.reach>=std::max(.5,2.*step) && m.scale<=3.;
        stats.fast=fast;
        view={np,sites.ptr,planes.ptr,intervals.ptr,reinterpret_cast<F*>(saved.ptr),nullptr,
              {pair(m.m),pair(m.eps),pair(scale),m.m.real(),float(m.m.real()-float(m.m.real())),float(step)}};
    }
    void direct_field(F* b){
        const int n=view.nodes;
        // Bound each launch on display GPUs. Every stripe owns all
        // source contributions for its targets, with no cross-launch sum.
        constexpr int warps=8;
        const int tile=std::max(warps,int(std::min<size_t>(n+warps-1,(size_t(1)<<32)/n)) & ~(warps-1));
        for(int first=0;first<n;first+=tile) {
            const int blocks=(std::min(n-first,tile)+warps-1)/warps;
            if(fast)distant_field<true><<<blocks,dim3(32,warps)>>>(view,b,first);
            else distant_field<false><<<blocks,dim3(32,warps)>>>(view,b,first);
        }
    }
#ifdef PRISM_MLFMA
    void wave_field(F* b) {
        const int n=view.nodes;
        auto& ml=*ml_solver;
        auto owner=ml.layers[0][0]->owner.ptr;
        auto order=ml.layers[0][0]->a.ids;
        const dim3 threads(32,4);
        if(fast)ml.local_field(view,b);
        else distant_field<false,false,true><<<(n+3)/4,threads>>>(view,b,0,ml.offset.ptr,nullptr,ml.local.ptr,owner,order);
        ml.apply(view,b);
    }

    // The audit computes both products regardless of the timing policy.
    // Time only the GPU work. A decisively cheaper wave product on a
    // large surface needs no second O(N^2) pass just to make that decision.
    // Keep the warmed measurements if startup or close timings could matter.
    void check_wave_field(F* b) {
        std::vector<C> trial(size_t(8)*view.nodes),ref(trial.size());
        const size_t bytes=trial.size()*sizeof(C);
        checked(cudaDeviceSynchronize(),"prepare wave audit");
        const double start=seconds();
        wave_field(b);
        checked(cudaDeviceSynchronize(),"time wave audit");
        const double initial_wave=seconds()-start;
        checked(cudaMemcpy(trial.data(),b,bytes,cudaMemcpyDeviceToHost),"MLFMA audit");
        const double next=seconds();
        direct_field(b);
        checked(cudaDeviceSynchronize(),"time direct audit");
        const double initial_direct=seconds()-next;
        checked(cudaMemcpy(ref.data(),b,bytes,cudaMemcpyDeviceToHost),"MLFMA reference");
        double err=0.,scale=0.;
        for(size_t j=0;j<trial.size();j++){
            err+=std::norm(Z(trial[j])-Z(ref[j]));
            scale+=std::norm(Z(ref[j]));
        }
        stats.ml_gap=std::sqrt(err/std::max(scale,1.e-300));
        if(!std::isfinite(stats.ml_gap))throw std::runtime_error("nonfinite MLFMA audit");
        stats.ml_rejected=compact && stats.ml_gap>1.e-4;
        if(compact && !stats.ml_rejected) {
            double wave[3]={initial_wave},direct[3]={initial_direct};
            stats.ml_timed_audit=view.nodes>=80000 && initial_direct>.05 &&
                                 initial_wave>0. && initial_wave<.25*initial_direct;
            if(stats.ml_timed_audit)stats.probe_pairs=1;
            else for(int i=0;i<3;i++) {
                const double t=seconds();
                wave_field(b);
                checked(cudaDeviceSynchronize(),"time wave product");
                const double mid=seconds();
                direct_field(b);
                checked(cudaDeviceSynchronize(),"time direct product");
                wave[i]=mid-t;direct[i]=seconds()-mid;
                stats.probe_pairs=i+1;
                // Avoid spending several expensive direct products in a
                // regime with a decisive win already on the warm measurements.
                if(!i && ((direct[0]>.05 && wave[0]<.65*direct[0]) ||
                          (direct[0]>.01 && wave[0]<.45*direct[0])))break;
            }
            std::sort(wave,wave+stats.probe_pairs);
            std::sort(direct,direct+stats.probe_pairs);
            stats.ml_probe=wave[stats.probe_pairs/2];
            stats.direct_probe=direct[stats.probe_pairs/2];
            stats.ml_slower=stats.ml_probe>=.98*stats.direct_probe;
            std::cerr<<"MLFMA probe "<<stats.ml_probe<<" s, direct "<<stats.direct_probe
                     <<" s ("<<stats.probe_pairs
                     <<(stats.ml_timed_audit?" audit pair)\n":" warm pairs)\n");
        }
        if(!stats.ml_rejected && !stats.ml_slower)
            checked(cudaMemcpy(b,trial.data(),bytes,cudaMemcpyHostToDevice),"restore MLFMA");
        std::cerr<<"MLFMA first relative difference "<<stats.ml_gap
                 <<(stats.ml_rejected?", accuracy fallback":stats.ml_slower?", time fallback":"")<<"\n";
    }
#endif
    void apply(const float2* x,float2* y,bool exact=false) {
        const double tic=seconds();
        const int n=view.nodes;
        source.reserve(size_t(n)*8);view.source=source.ptr;
        const auto a=reinterpret_cast<const F*>(x);
        auto b=reinterpret_cast<F*>(y);
        expand_currents<<<(n+127)/128,128>>>(view,a);
#ifdef PRISM_MLFMA
        if(!exact && !stats.ml_rejected && !stats.ml_slower) {
            if(!stats.ml_applications && (compact || std::getenv("BEM_MLFMA_AUDIT")))
                check_wave_field(b);
            else wave_field(b);
            ++stats.ml_applications;
        } else
#endif
#ifdef PRISM_PFFT
        if(!exact){
            auto fields=static_cast<F*>(fft->device_fields());
            for(int p=0;p<2;p+=fft_batch) {
                const int pol=fft_batch==1?p:-1;
                pack_fft<<<(n+127)/128,128>>>(view,fields,pol);
                checked(cudaGetLastError(),"pack pFFT");
                fft->convolve();
                unpack_fft<<<(n+127)/128,128>>>(view,fields,b,pol);
            }
            const dim3 threads(32,4);
            if(target_row.ptr) {
                if(fast)distant_field<true,true,false,NativeGrid::Offset,true><<<(n+3)/4,threads>>>(
                    view,b,0,offsets_fft.ptr,corrections.ptr,source_image.ptr,target_row.ptr,nullptr,fft_radius);
                else distant_field<false,true,false,NativeGrid::Offset,true><<<(n+3)/4,threads>>>(
                    view,b,0,offsets_fft.ptr,corrections.ptr,source_image.ptr,target_row.ptr,nullptr,fft_radius);
            } else if(fast)distant_field<true,true><<<(n+3)/4,threads>>>(
                    view,b,0,offsets_fft.ptr,corrections.ptr,nullptr,nullptr,nullptr,fft_radius);
            else distant_field<false,true><<<(n+3)/4,threads>>>(
                    view,b,0,offsets_fft.ptr,corrections.ptr,nullptr,nullptr,nullptr,fft_radius);
            ++stats.fft_applications;
        } else
#endif
        {
            direct_field(b);
        }
        // Use the unrounded weights for the defect solve too. Their
        // dynamic range can matter far more than that of the initial RHS.
        const bool grouped=panels.mode && !exact && !solving_defect;
        if(grouped)++stats.panel_calls;
        for(const auto& band:bands) {
            Layout local=view;
            if(band.offset>=resident && !(grouped && panels.small())) {
                float2* dst=saved.ptr+4*resident;
                const auto* src=host.get()+4*(band.offset-resident);
                const size_t bytes=band.items*4*sizeof(float2);
                // Copy and kernel use the same default stream. Reuse this
                // staging memory only after its previous targets are done.
                checked(cudaMemcpy(dst,src,bytes,cudaMemcpyHostToDevice),"upload GMRES near band");
                stats.uploaded+=bytes;
                local.saved=reinterpret_cast<F*>(dst);
            }
            if(grouped) {
                panels.multiply(local,band.offset,band.tiles,band.first,band.end,a,b);
                continue;
            }
            const int blocks=(band.end-band.first+3)/4;
            if(rev.ptr)corrected_field<true><<<blocks,dim3(32,4)>>>(local,a,b,band.first,band.end,rev.ptr);
            else corrected_field<false><<<blocks,dim3(32,4)>>>(local,a,b,band.first,band.end);
        }
        checked(cudaGetLastError(),"matrix-free surface operator");
        checked(cudaDeviceSynchronize(),"matrix-free evaluation");
        stats.apply+=seconds()-tic;
        ++stats.applications;
    }
};

#include "local_blocks.cuh"
#include "coarse.cuh"
#include "gmres.cuh"
#ifdef PRISM_MLFMA
#include "paired_rays.cuh"
#endif

// The operator points at its own counters. Reuse an immutable snapshot of
// the setup statistics, never a previous right-hand side or convergence state.
struct Prepared {
    KrylovStats current{},setup{};
    Operator op;
    RightInverse pre;
    Prepared(const Products& g,const KrylovOptions& opts,QuadratureStats& info,
             cublasHandle_t handle,cusolverDnHandle_t solver):op(g,opts,info,current) {
        if(opts.coarse)pre.coarse=std::make_unique<Coarse>(op,g,opts.coarse,handle,solver);
        if(opts.block)pre.local=std::make_unique<LocalBlocks>(op,g,opts.block,handle,opts.schur);
        setup=current;
    }
    void reset(cublasHandle_t handle) {
        current=setup;
        current.assembly=current.block_setup=0.;
        current.operator_reused=true;
        if(pre.local)pre.local->blas=handle;
    }
};
} // namespace mfree

KrylovStats krylov_solve(const Products& g,C* field,const KrylovOptions& opts,void* blas,void* solver,
                         QuadratureStats& info,int rays,const KrylovRay* stream) {
    auto handle=static_cast<cublasHandle_t>(blas);
    std::shared_ptr<mfree::Prepared> state;
    std::shared_ptr<mfree::SurfaceSeed> previous,next;
    std::vector<C> initial;
    if(opts.seed) {
        if(!opts.slot || !opts.schur || opts.refine ||
           (512ULL+64ULL*rays)*g.points.size()>(512ULL<<20))
            throw std::invalid_argument("invalid or oversized surface seed");
        previous=std::move(opts.slot->seed);
        if(previous && previous->nodes==int(g.points.size()))previous.reset();
        if(previous)initial.resize(8ULL*g.points.size());
        if(opts.save_seed)next=std::make_shared<mfree::SurfaceSeed>(g,rays);
    } else if(opts.slot)state=std::move(opts.slot->state);
    if(state)state->reset(handle);
    else state=std::make_shared<mfree::Prepared>(g,opts,info,handle,static_cast<cusolverDnHandle_t>(solver));
    auto& result=state->current;
    auto& op=state->op;
    auto& pre=state->pre;
    int total=0;
    double worst=0.;
    int start=0;
#ifdef PRISM_MLFMA
    if(opts.paired && mfree::paired_batch(op,pre,field,rays,stream,opts,handle,g,
                                          previous.get(),next.get(),total,worst))start=rays;
#endif
    for(int i=start;i<rays;++i) {
        result.iterations=0;
        const bool streaming=stream && stream->incident;
        if(streaming)stream->incident(i);
        C* data=streaming?field:field+8ULL*g.points.size()*i;
        if(previous) {
            const double tic=seconds();
            previous->interpolate(g,i,initial.data());
            result.interpolate_s+=seconds()-tic;
        }
        auto run=[&](const KrylovOptions& mode) {
            if(pre.local || pre.coarse)mfree::solve(op,handle,data,mode,&pre,previous?initial.data():nullptr);
            else mfree::solve(op,handle,data,mode);
        };
        run(opts);
        if(next)next->save(i,data);
        total+=result.iterations;
        worst=std::max(worst,result.residual);
        if(opts.refine) {
            if(!stream || !stream->defect || !stream->combine)
                throw std::logic_error("missing refinement hooks");
            const double tic=seconds(),norm=stream->defect(i,data);
            const double start=seconds();
            result.defect_s+=start-tic;
            result.defect_relative=std::max(result.defect_relative,norm);
            ++result.defect_rays;
            if(norm>0.) {
                KrylovOptions corr=opts;
                corr.tolerance=KrylovOptions::correction_rtol;
                corr.check_period=1;
                result.iterations=0;
                op.solving_defect=true;
                run(corr);
                op.solving_defect=false;
                result.correction_iterations+=result.iterations;
                result.correction_relative=std::max(result.correction_relative,result.residual);
            }
            stream->combine(i,data);
            result.correction_s+=seconds()-start;
        }
        if(streaming) {
            const size_t projection=stream->observe(i);
            result.peak=std::max(result.peak,op.tables+result.block_bytes+result.coarse_bytes+
                                 sizeof(float4)*op.source.capacity+projection);
            if(result.peak>opts.budget)throw std::runtime_error("GMRES arrays exceed budget in radiation");
        }
    }
    result.iterations=total;
    result.residual=worst;
    if(opts.seed)opts.slot->seed=std::move(next);
    if(opts.retain) {
        if(pre.local)pre.local->blas=nullptr;
        opts.slot->state=state;
    }
    return result;
}
