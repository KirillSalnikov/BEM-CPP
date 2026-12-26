#pragma once
#include "block_lu.hpp"
#include "azimuth.hpp"
#include <future>
#include <map>
#include <sstream>

namespace prism {
// Direct quadrature with many directions. CPU RAM is bounded by the chosen
// LU cache. Irreducible currents spill at most once to unlinked files.
// The detector reads consecutive groups of beams and expands the D6h orbit
// only on device, without rounding the stored coefficients any further.
struct OrbitPhase { double re[12],im[12]; };
void launch_incidence(Slab part,int n,int mirror,OrbitPhase phase,
                      const Probes::Position* sites,const Probes::Source* incident,
                      int count,int first,int columns,void* values);
void launch_unfold(int n,int mirror,OrbitPhase phase,Slab part,const C* a,const C* b,size_t partner,void* out);

struct PolarTerms {
    int count;
    const C* inputs[2*PolarStencil::max_half];
    double polar[2*PolarStencil::max_half],azimuthal[2*PolarStencil::max_half];
};
void launch_polar(const PolarTerms& mix,size_t offset,int rows,int columns,C* dst);

class TraceStream {
    struct Strip {
        Slab part;
        std::unique_ptr<Saved<C>> data;
        size_t offset=0;
    };
    struct Sector {
        int sector=0,mirror=0,vertical=0;
        OrbitPhase phase;
        std::vector<Strip> strips;
    };
    int n,rays,span,begin=-1,number=0;
    size_t retained;
    Staging pool;
    HostWindow<C> window;
    DeviceBuffer<Probes::Position> positions;
    DeviceBuffer<Probes::Source> incident;
    DeviceBuffer<C> bundle,interpolated,weights;
    const AzimuthPlan* azimuth;
    cublasHandle_t blas;
    int group=0;
    std::vector<Sector> sectors;
    // A single host group is enough. Its upload completes before the next
    // asynchronous read starts. The GPU consumes the preceding group while
    // the worker performs only host I/O, and never calls the CUDA runtime.
    std::vector<C> ahead,spare;
    std::future<void> pending; // destroyed before its input and output buffers
    AzimuthPlan::Ring batch(int first) const {
        if(azimuth) return azimuth->rings.at(first);
        const int count=std::min(span,rays-first);
        return {first,count,first,count,-1};
    }
    void prefetch(AzimuthPlan::Ring ring) {
        const int first=ring.start;
        const size_t count=ring.inputs;
        const size_t total=size_t(n)*192*count;
        ahead.resize(total);
        size_t offset=0;
        for(const auto& sys:sectors) {
            for(const auto& s:sys.strips) {
                const size_t block=2*s.part.rows(),words=block*count;
                for(int partner=0;partner<(sys.mirror?1:2);++partner) {
                    if(offset+words>total) throw std::logic_error("oversized current group");
                    s.data->transfer<false>(block*(first+partner*rays),words,spare,
                      [&](const C* ptr,size_t j,size_t z) {
                        std::memcpy(ahead.data()+offset+j,ptr,z*sizeof(C));
                      });
                    offset+=words;
                }
            }
        }
        if(offset!=total) throw std::logic_error("incomplete current group");
    }
    void reconstruct(const AzimuthPlan::Ring& ring,const C* values,bool add) {
        interpolated.reserve(size_t(n)*192*ring.count);
        int last_s=-1,last_m=0;
        const cuComplex one{1.f,0.f},zero{};
        for(const auto& sys:sectors) {
            if(last_s!=sys.sector || last_m!=sys.mirror) {
                const auto matrix=azimuth->weights(ring,sys.sector,sys.mirror);
                weights.put(matrix.data(),matrix.size());
                last_s=sys.sector;last_m=sys.mirror;
            }
            const int pol=sys.mirror?2:4,k=pol*ring.inputs,m=pol*ring.count;
            for(const auto& strip:sys.strips) {
                const int rows=strip.part.rows();
                const auto src=values+strip.offset*ring.inputs;
                auto dst=interpolated.ptr+strip.offset*ring.count;
                checked(cublasCgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,rows,m,k,&one,
                    reinterpret_cast<const cuComplex*>(src),rows,
                    reinterpret_cast<const cuComplex*>(weights.ptr),k,add?&one:&zero,
                    reinterpret_cast<cuComplex*>(dst),rows),"azimuth interpolation");
            }
        }
    }
    // Each even ring enters the sliding window once. Odd rings carry just
    // an independent direct check. Retain the anchors in compressed form:
    // reconstruct the polar midpoint before expanding its azimuths.
    struct Slot {
        DeviceBuffer<C> values;
        int index=-1;
    };
    std::unique_ptr<Slot[]> anchors;
    DeviceBuffer<C> control;
    const C* held_out=nullptr;
    int next_anchor=0;
    Slot& slot(int i) {
        return anchors[(i/2)%(2*azimuth->polar.half())];
    }
    void receive(int i,DeviceBuffer<C>& destination) {
        if(pending.valid()) pending.get();
        else prefetch(azimuth->rings[i]);
        const size_t words=size_t(n)*192*azimuth->rings[i].inputs;
        if(words!=ahead.size()) throw std::logic_error("wrong polar current transfer");
        destination.reserve(words);
        window.send(destination.ptr,ahead.data(),words);
    }
    void ring_window(int i,const AzimuthPlan::Ring& target) {
        const auto& plan=*azimuth;
        const int half=plan.polar.half(),end=plan.polar.intervals;
        if(!anchors) anchors=std::make_unique<Slot[]>(2*half);
        if(i%2) {
            receive(i,control);
            held_out=control.ptr;
        } else {
            while(next_anchor<=std::min(end,i+2*half)) {
                auto& s=slot(next_anchor);
                // Fix slot capacity once to avoid reallocating on each
                // change in the azimuth sampling order.
                s.values.reserve(size_t(n)*192*plan.max_inputs);
                receive(next_anchor,s.values);
                s.index=next_anchor;
                next_anchor+=2;
            }
            held_out=slot(i).values.ptr;
        }
        const int wanted=i%2 ? next_anchor : i+1;
        if(wanted<=end) {
            const auto future=plan.rings[wanted];
            pending=std::async(std::launch::async,[this,future]{prefetch(future);});
        }
        if(!(i%2)) {
            reconstruct(target,held_out,false);
            return;
        }

        // All anchors with equal q share the same azimuth cardinal matrix.
        // First combine those currents with real polar weights in FP64. For
        // varying q, sum one azimuth transform per distinct sample count.
        struct Term {const C* ptr; double coefficient; int reflection;};
        std::map<int,std::vector<Term>> groups;
        plan.polar.neighbors(i,[&](int j,double w,int sign) {
            auto& s=slot(j);
            if(s.index!=j) throw std::logic_error("polar window lost an anchor");
            groups[plan.rings[j].inputs].push_back({s.values.ptr,w,sign});
        });
        bool add=false;
        for(const auto& item:groups) {
            const int count=item.first;
            bundle.reserve(size_t(n)*192*count);
            for(const auto& sys:sectors) {
                PolarTerms mix{};
                for(const auto& v:item.second) {
                    const int k=mix.count++;
                    mix.inputs[k]=v.ptr;
                    const double a=v.coefficient;
                    const double w=v.reflection<0?-parity(sys.sector)*a:
                                     v.reflection>0?parity(sys.vertical)*a:a;
                    mix.polar[k]=w;
                    mix.azimuthal[k]=v.reflection>0?-w:w;
                }
                for(const auto& strip:sys.strips)
                    launch_polar(mix,strip.offset*count,strip.part.rows(),(sys.mirror?2:4)*count,bundle.ptr);
            }
            auto column_set=target;
            column_set.inputs=count;
            reconstruct(column_set,bundle.ptr,add);
            add=true;
        }
    }
    AzimuthPlan::Ring read_group(int first) {
        const auto ring=batch(azimuth?group++:first);
        if(first!=ring.first) throw std::logic_error("nonsequential current request");
        if(begin>=0 && first!=begin+number) throw std::logic_error("nonsequential current request");
        begin=first;
        number=ring.count;
        if(azimuth && azimuth->polar.half()) {
            ring_window(group-1,ring);
            return ring;
        }
        if(pending.valid()) pending.get();
        else prefetch(ring);
        if(size_t(n)*192*ring.inputs!=ahead.size()) throw std::logic_error("inconsistent current transfer");
        bundle.reserve(ahead.size());
        window.send(bundle.ptr,ahead.data(),ahead.size());
        const int next=begin+number;
        if(next<outputs) {
            const auto future=batch(azimuth?group:next);
            pending=std::async(std::launch::async,[this,future]{prefetch(future);});
        }
        held_out=bundle.ptr;
        if(ring.check>=0) reconstruct(ring,bundle.ptr,false);
        return ring;
    }
    int outputs;
    AzimuthPlan::Ring active{};
public:
    std::vector<C> audit;
    int verified=0;
    double max_gap=0.;
    TraceStream(const Probes& p,const std::string& path,size_t keep,
                const AzimuthPlan* plan,cublasHandle_t handle,int count):
        n(p.n),rays(p.count/2),retained(keep),pool(path,0),
        azimuth(plan),blas(handle),outputs(count) {
        positions.put(p.cloud.data(),p.cloud.size());
        incident.put(p.rays.data(),p.rays.size());
        window.enable(Staging::chunk);
        span=std::min<size_t>(128,std::max<size_t>(1,(512ULL<<20)/(192*n*sizeof(C))));
    }
    PlaneIO open(const Basis& group,int mirror) {
        sectors.emplace_back();
        auto& sys=sectors.back();
        sys.sector=group.s;sys.vertical=group.h;
        sys.mirror=mirror;
        if(mirror) pool.limit=retained;
        else if(pool.limit) throw std::logic_error("large systems must precede mirror sectors");
        for(int g=0;g<12;++g) {
            const auto v=Probes::phase(g,group);
            sys.phase.re[g]=v.real();sys.phase.im[g]=v.imag();
        }
        const int cols=(mirror?2:4)*rays;
        for(auto part:slabs(n,mirror)) {
            const size_t words=size_t(part.rows())*cols;
            sys.strips.push_back({part,std::make_unique<Saved<C>>(pool,words)});
        }
        return {cols,
            [this](int i,int first,int count,void* dst) {
                const auto& s=sectors.back();
                launch_incidence(s.strips[i].part,n,s.mirror,s.phase,positions.ptr,incident.ptr,
                                 2*rays,first,count,dst);
            },
            [this](int i,int first,int count,const void* src) {
                auto& strip=sectors.back().strips[i];
                const size_t rows=strip.part.rows();
                strip.data->transfer<true>(first*rows,count*rows,window,
                    [&](C* dst,size_t off,size_t z) {
                        window.get(dst,static_cast<const C*>(src)+off,z);
                    });
            },
            azimuth && azimuth->compressed>0
        };
    }
    void unfold(const C* values,int count,int index,void* output) {
        checked(cudaMemset(output,0,size_t(n)*192*sizeof(C)),"zero unfolded currents");
        for(const auto& sys:sectors) {
            const int pairs=sys.mirror?sys.strips.size():sys.strips.size()/2;
            for(int i=0;i<pairs;++i) {
                const auto& s=sys.strips[i];
                const size_t delta=2*size_t(s.part.rows())*index;
                auto* a=values+s.offset*count+delta;
                auto* b=sys.mirror?nullptr:values+sys.strips[i+pairs].offset*count+delta;
                // Partner columns begin immediately after the first polarizations.
                const size_t partner=2*size_t(s.part.rows())*count;
                launch_unfold(n,sys.mirror,sys.phase,s.part,a,b,partner,output);
            }
        }
    }
    void release_groups() {
        anchors.reset();control.release();bundle.release();interpolated.release();weights.release();
    }
    void load(int ray,void* output) {
        const size_t words=size_t(n)*192;
        if(begin<0) {
            if(pool.used!=retained || pool.written+pool.used!=words*rays*sizeof(C))
                throw std::logic_error("missing wave coefficients");
            // Match Probes::collect summation order for bitwise reproducibility.
            std::stable_sort(sectors.begin(),sectors.end(),
                             [](const auto& a,const auto& b){return a.sector<b.sector;});
            size_t offset=0;
            for(auto& sys:sectors) for(auto& s:sys.strips) {
                s.offset=offset;
                offset+=(sys.mirror?2:4)*size_t(s.part.rows());
            }
            if(offset!=words) throw std::logic_error("inconsistent current layout");
            positions.release();incident.release();
        }
        if(ray<begin || ray>=begin+number) active=read_group(ray);
        const int local=ray-begin;
        if(local==active.check) {
            // The final RHS pair is independent of every interpolation weight.
            // Compare all components after expanding the complete group orbit.
            unfold(held_out,active.inputs,active.inputs-1,output);
            std::vector<C> direct(words),predicted(words);
            window.get(direct.data(),static_cast<const C*>(output),words);
            unfold(interpolated.ptr,number,local,output);
            window.get(predicted.data(),static_cast<const C*>(output),words);
            double diff=0.,scale=0.;
            #pragma omp parallel for reduction(+:diff,scale) if(words>65536)
            for(size_t j=0;j<words;++j) {
                scale+=std::norm(Z(direct[j]));
                diff+=std::norm(Z(direct[j])-Z(predicted[j]));
            }
            const double gap=std::sqrt(diff/scale);
            if(!std::isfinite(gap) || gap>2.e-4) {
                std::ostringstream error;
                error<<"interpolated current check failed at ray "<<ray<<" (ring "<<group-1
                     <<", relative L2 "<<gap<<", limit 0.0002), repeat without compression";
                throw std::runtime_error(error.str());
            }
            max_gap=std::max(max_gap,gap);
            ++verified;
        } else unfold(active.check>=0?interpolated.ptr:bundle.ptr,number,local,output);
        if(ray==outputs/2) {
            audit.resize(words);
            window.get(audit.data(),static_cast<const C*>(output),words);
        }
    }
};
} // namespace prism
