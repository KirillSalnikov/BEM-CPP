// Currents for incident plane waves and both transverse polarizations.
// No spherical-wave expansions or T-matrix blocks are needed here.
#include "solver.hpp"
#include "flat.hpp"
#include "azimuth.hpp"
#include "axial.hpp"
#include "panel_plan.hpp"
#include "../facets/directions.hpp"
#include <memory>
#include <limits>
#include <iostream>
#ifdef PRISM_CUDA
#include "direct_weights.hpp"
#include "stream_traces.hpp"
#endif

namespace prism {
template<class T>
void fixed(char** argv,double cavity_mu,size_t cache) {
    const double ka=std::stod(argv[1]),m=std::stod(argv[2]),aspect=std::stod(argv[3]),
                 wave=std::stod(argv[4]),step=std::stod(argv[5]),edge=std::stod(argv[6]),
                 near=std::stod(argv[7]),beta=std::stod(argv[9])*pi/180.,
                 phi=std::stod(argv[10])*pi/180.,psi=std::stod(argv[11])*pi/180.;
    const int margin=std::stoi(argv[8]),threads=std::stoi(argv[12]);
    const int flags=std::stoi(argv[14]);
    const bool paired=flags&1, low_memory=flags&2, plan=flags&4, gpu_weights=flags&8;
    const bool blocked=flags&32, mixed=flags&64, pinned=flags&128, panel_fft=flags&256;
    const bool reciprocal=flags&8192;
    const bool streamed=flags&512,spectral=flags&1024,fast_panel=flags&2048,polar=flags&4096;
    if((blocked && (paired || !std::is_same_v<T,C>)) || ((mixed || pinned || cache!=size_t(-1)) && !blocked))
        throw std::invalid_argument("plane wave block LU requires CUDA FP32 without paired assembly");
    const std::string dir=argv[15];
    if(!(ka>0. && ka<500 && m>0 && aspect>0 && wave>0 && step>0 && edge>0 && near>=0 &&
         margin>=2 && margin<=300 && threads>=1 && threads<=1024 && edge<=60 &&
         std::isfinite(step) && std::isfinite(m) && std::isfinite(aspect) &&
         std::isfinite(wave) && std::isfinite(near) &&
         beta>=0 && beta<=pi && std::isfinite(phi) && std::isfinite(psi)))
        throw std::invalid_argument("invalid fixed-direction parameters");
    omp_set_num_threads(threads);
    const double start=seconds();
    Mesh mesh(ka,aspect,step,edge,6,1.,cavity_mu);
    std::unique_ptr<directions::Grid> grid;
    if(std::filesystem::exists(dir+"/directions"))
        grid=std::make_unique<directions::Grid>(dir+"/directions");
    const int requested=grid?int(grid->rays.size()):1;
    // At either pole the spatial phase is invariant under the six rotations.
    // The two transverse vectors span exactly the s=1 and s=-1 pair. The
    // unstreamed accumulator starts at zero, so all other systems can be
    // omitted. Keep both vertical parities, including for nonzero roll.
    const bool axial=!streamed && (grid
        ? std::all_of(grid->rays.begin(),grid->rays.end(),[](const auto& beam) {
              return std::abs(beam.d.z)==1. &&
                     std::hypot(beam.d.x,beam.d.y)<=std::numeric_limits<double>::epsilon();
          })
        : beta==0. || beta==pi);
    if(reciprocal && (!axial || !grid || !grid->single() || !grid->explicit_beams ||
                      grid->members || grid->rolls[0]!=0.))
        throw std::invalid_argument("reciprocal projection requires a single axial plane wave");
    if(polar && (!spectral || !grid || !grid->nested_rolls))
        throw std::invalid_argument("polar compression needs a nested spectral grid");
    if(spectral && (!streamed || !grid)) throw std::invalid_argument("azimuth compression requires streamed currents");
    std::unique_ptr<AzimuthPlan> azimuth;
    if(spectral) azimuth=std::make_unique<AzimuthPlan>(*grid,mesh,polar);
    const int rays=azimuth?int(azimuth->solved.size()):requested+(reciprocal?int(grid->angles.size()):0);
    // The full orientation grid may involve thousands of beams. Keep one
    // FP32 set of currents for it when the underlying solution is FP32.
    const bool compact=grid && !grid->single() && !grid->explicit_beams && std::is_same_v<T,C>;
    std::unique_ptr<AxialReverse> reverse_field;
    Near tables(mesh,m);
#ifdef PRISM_CUDA
    constexpr bool host=false;
#else
    const bool host=!(plan && (flags&16));
#endif
    const size_t n=size_t(8)*mesh.n;
    const size_t matrix=sizeof(T)*n*n, rhs=sizeof(T)*n*4*rays;
    if(fast_panel && (!panel_fft || !grid))
        throw std::invalid_argument("fast panel FFT requires a panel grid");
    if(panel_fft && (host || !compact || grid->rolls.size()*grid->angles.size()>1000000))
        throw std::invalid_argument("panel FFT needs a CUDA FP32 orientation grid with at most 1e6 detectors");
    if(streamed && (!blocked || !panel_fft || !grid || (!grid->nested_rolls && !spectral)))
        throw std::invalid_argument("streamed currents require a nested or spectral CUDA grid and block LU");
    if(blocked && host) throw std::invalid_argument("plane wave block LU requires CUDA");
    const size_t weights=tables.estimate(near)/((paired || mixed)?2:1);
    const size_t part=4*((size_t(mesh.n)+1)/2);
    const size_t staged=blocked?sizeof(T)*part*(9*part+16*size_t(rays)):0;
    const size_t ram=std::min(cache,staged);
    const size_t tiled_gpu=sizeof(T)*part*(3*part+std::min<size_t>(2048,part))+weights+
                           mesh.n*(sizeof(DeviceSite)+18*sizeof(DeviceImage))+(512ULL<<20);
    // After the two large sectors only the two-slab mirror systems remain.
    // Reuse the difference between the two staging peaks for their solutions.
    const size_t trace_bytes=streamed?size_t(mesh.n)*192*sizeof(C)*rays:0;
    const size_t mirror_peak=sizeof(T)*part*(2*part+4*size_t(rays));
    const size_t headroom=ram>mirror_peak?ram-mirror_peak:0;
    const size_t retained=std::min(trace_bytes/3,headroom-headroom%sizeof(C));
    const size_t trace_disk=trace_bytes-retained;
    const size_t wave_bytes=size_t(mesh.n)*192*sizeof(C);
    const size_t input_group=azimuth?wave_bytes*azimuth->max_inputs:std::max<size_t>(wave_bytes,512ULL<<20);
    const size_t reconstructed=azimuth?wave_bytes*azimuth->max_output
        +16ULL*azimuth->max_inputs*azimuth->max_output*sizeof(C):0;
    const size_t group=streamed?std::min(trace_bytes,input_group):0;
    const int half=polar?azimuth->polar.half():0;
    const size_t stencil=polar?size_t(2*half)*group+wave_bytes:0;
    const size_t current_gpu=group+reconstructed+stencil;
    const size_t detector=panel_fft?current_gpu+directions::panel::estimate(
        mesh,grid->angles.size(),grid->rolls.size(),fast_panel):0;
    const size_t audit=azimuth?2*wave_bytes:0;
    if(plan) {
        const size_t traces=size_t(mesh.n)*24*(8*(compact?sizeof(C):sizeof(Z))*((streamed||reciprocal)?1:rays)+2*sizeof(Probes::Position));
        const size_t reverse=reciprocal?32ULL*mesh.n*sizeof(Z)+size_t(rays)*
            (4*sizeof(Probes::Source)+sizeof(directions::Jones)):0;
        const size_t amplitudes=grid?grid->amplitudes()*sizeof(directions::Jones):0;
        const size_t ahead=streamed?group+audit+(32ULL<<20):0;
        const size_t cpu=(host?(low_memory?1:2)*matrix:0)+(streamed?0:rhs)+traces+amplitudes+reverse
            +(streamed?(32ULL<<20):0)
            +(blocked?std::max(ram,retained+ahead)+((pinned || ram<staged)?(32ULL<<20):0):weights*(host?1:2))
            +(!host && gpu_weights ? (256ULL<<20):0);
        std::cout<<"{\"points\":"<<mesh.n*24<<",\"unknowns\":"<<mesh.n*96
                 <<",\"largest_block\":"<<n<<",\"rays\":"<<requested
                 <<",\"axial_only\":"<<int(axial)<<",\"solved_rays\":"<<rays<<",\"azimuth_rings\":"<<(azimuth?azimuth->compressed:0)
                 <<",\"current_group_gpu_bytes\":"<<current_gpu
                 <<",\"gpu_panel_bytes_estimate\":"<<detector
                 <<",\"polar_half_width\":"<<half<<",\"polar_incident_bound\":"<<(polar?azimuth->polar.bound:0.)
                 <<",\"currents_bytes\":"<<traces<<",\"near_bytes\":"<<weights
                 <<",\"block_staged_bytes\":"<<ram<<",\"block_scratch_bytes\":"<<staged-ram
                 <<",\"trace_scratch_bytes\":"<<trace_disk<<",\"trace_cached_bytes\":"<<retained
                 <<",\"array_bytes\":"<<cpu<<",\"gpu_solver_bytes_min\":"
                 <<(host?0:blocked?tiled_gpu:std::max<size_t>(matrix+rhs,gpu_weights?weights+(448ULL<<20):0))<<"}\n";
        return;
    }
    Probes probe(mesh,reciprocal?1:rays,compact,streamed);
    if(grid) {
        for(int j=0;j<probe.count/2;++j) {
            const auto& beam=azimuth?azimuth->solved[j]:grid->rays[j];
            probe.rays[2*j]={beam.d,beam.a};
            probe.rays[2*j+1]={beam.d,beam.b};
        }
    } else {
        const V d{std::cos(phi)*std::sin(beta),std::sin(phi)*std::sin(beta),std::cos(beta)};
        const V v{-std::sin(phi),std::cos(phi),0};
        const V e=v.cross(d)*std::cos(psi)+v*std::sin(psi);
        probe.rays[0]={d,e};
        probe.rays[1]={d,d.cross(e)};
    }
#ifdef PRISM_CUDA
    CudaSolver<T> device;
    const size_t free=device.available_bytes();
    if((blocked?tiled_gpu:matrix+rhs+(96ULL<<20))>free)
        throw std::runtime_error("insufficient free GPU memory for a dense LU block");
    if(detector>free)
        throw std::runtime_error("insufficient free VRAM for panel FFT and current groups");
    const bool tile=!blocked && matrix+rhs+weights+(256ULL<<20)>free;
    Staging pool(cache==size_t(-1)?"":dir,cache);
    if((staged>ram || streamed) && std::filesystem::space(dir).available<staged-ram+trace_disk+(256ULL<<20))
        throw std::runtime_error("insufficient plane wave LU scratch space");
    std::unique_ptr<TraceStream> archive;
    if(streamed) archive=std::make_unique<TraceStream>(probe,dir,retained,azimuth.get(),
                                                       device.ctx.blas,requested);
    if(azimuth) std::cout<<"azimuth "<<rays<<" solved rays for "<<requested<<" directions in "
                         <<azimuth->compressed<<" compressed rings"<<std::endl;
    if(pinned) device.window.enable(Staging::chunk);
    device.paired=paired;
    device.split_pairs=!tile;
#endif
    if(reciprocal) reverse_field=std::make_unique<AxialReverse>(*grid,probe);
    if((paired || mixed) && (host || !std::is_same_v<T,C> || m<.8 || m>2 || std::abs(m-1.)<.02))
        throw std::invalid_argument("paired assembly requires CUDA, FP32 and adequate contrast");
#ifdef PRISM_CUDA
    direct_weights(device,tables,near,margin,paired || mixed,gpu_weights,tile);
    device.resident=blocked;
#else
    if(gpu_weights)throw std::invalid_argument("GPU weights require CUDA");
    tables.prepare(near,margin,paired);
#endif
    const double init=seconds()-start;
    const int streamed_order[4]={1,2,0,3};
    for(int pass=0;pass<4;++pass) for(int first=0;first<2;first+=low_memory?1:2) {
        const int s=streamed?streamed_order[pass]:pass;
        if(axial && s!=1) continue;
        auto systems=assemble<T>(tables,s,first,low_memory?first:1,host);
        for(auto& sys:systems) {
            const int mirror=sys.mirror,h=sys.parity_z;
            Basis group(0,s,h);
            Matrix<T> rhs(mesh.n*(mirror?4:8),streamed?0:probe.inputs(mirror));
            if(!streamed) probe.excite(rhs,0,mirror,group);
#ifdef PRISM_CUDA
            if(blocked) {
                Matrix<T> empty(0,0);
                PlaneIO io{};
                if(streamed) io=archive->open(group,mirror);
                block_project(device,tables,group,{},mirror,rhs,empty,mixed,2048,pool,streamed?&io:nullptr);
            } else {
                if(tile) device.assemble_tiled(tables,s,h,mirror,paired);
                else device.assemble(s,h,mirror,sys.a,paired);
                device.factor(sys.a,rhs,0);
                device.b.get(rhs.raw(),rhs.data.size());
            }
#else
            solve(sys.a,rhs);
#endif
            if(!streamed) probe.collect(rhs,0,mirror,group);
            if(reciprocal) reverse_field->project(probe,group,rhs,wave);
            if(blocked) std::cout<<"plane wave s"<<s<<"p"<<h<<" mirror "<<mirror
                               <<" elapsed "<<seconds()-start<<std::endl;
        }
    }
    const double currents=seconds()-start;
    if(grid) {
        std::vector<directions::Position> points;
        points.reserve(probe.cloud.size());
        for(const auto& p:probe.cloud)points.push_back({p.r,p.a,p.b,p.weight});
#ifdef PRISM_CUDA
        device.resident=false;
        device.release_arrays();
        const void* input=compact?static_cast<void*>(probe.compact.raw()):static_cast<void*>(probe.currents.raw());
        if(panel_fft) {
            if(detector>device.available_bytes())
                throw std::runtime_error("insufficient free VRAM for current groups");
            directions::LoadCurrent load;
            if(streamed) load=[&](int ray,void* out) {archive->load(ray,out);};
            directions::panel_radiation(*grid,points,input,wave,dir,load,fast_panel);
            if(archive) archive->release_groups();
            if(azimuth && archive->verified!=azimuth->compressed)
                throw std::logic_error("incomplete azimuth audit");
            // Compare a complete roll integral on one of the very same
            // solved currents. This does not read T or repeat a solve.
            if(grid->nested_rolls || fast_panel) {
                const int u=requested/2;
                auto test=*grid;
                test.rays.resize(1);
                test.rays[0]=grid->rays[u];
                test.rays[0].weight=1.;
                test.replicas=1;
                const auto folder=dir+"/direct-check";
                std::filesystem::create_directory(folder);
                auto* current=streamed?archive->audit.data():probe.compact.col(2*u);
                directions::device_radiation(test,points,current,true,true,wave,folder);
            }
        } else directions::device_radiation(*grid,points,input,compact,compact,wave,dir);
#else
        if(compact) directions::radiation(*grid,points,probe.compact,wave,dir);
        else directions::radiation(*grid,points,probe.currents,wave,dir);
#endif
    } else probe.save(dir);
    if(reciprocal) directions::dump(dir+"/reverse.bin",reverse_field->field.data(),reverse_field->field.size());
    std::ofstream out(dir+"/surface.json");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(16)<<"{\n";
    auto field=[&](const char* key,auto value) {out<<"  \""<<key<<"\": "<<value<<",\n";};
    field("ka",ka);field("index",m);field("aspect",aspect);field("wavelength",wave);
    field("axial_reciprocity",int(reciprocal));field("cavity_mu",cavity_mu);field("axial_only",int(axial));
    field("step",step);field("edge",edge);field("near",near);field("margin",margin);
    field("points",mesh.n*24);field("probes",requested);field("bits",int(sizeof(T))*4);
    field("threads",threads);field("cuda",!host);field("paired_assembly",paired);
    field("gpu_weights",gpu_weights);field("block_lu",blocked);field("mixed_assembly",mixed);
    field("pinned_transfer",pinned);field("staged_bytes",ram);
    field("block_scratch_bytes",staged-ram);
    field("trace_cached_bytes",retained);
    field("streamed_currents",streamed);field("trace_scratch_bytes",trace_disk);
    field("current_bits",compact?32:64);field("panel_fft",int(panel_fft));
    if(panel_fft) field("gpu_panel_bytes_estimate",detector);
    field("fast_panel",int(fast_panel));field("solved_rays",rays);field("spectral_azimuth",int(spectral));
#ifdef PRISM_CUDA
    if(azimuth) {
        field("azimuth_rings",azimuth->compressed);field("azimuth_checks",archive->verified);
        field("azimuth_current_relative_l2",archive->max_gap);field("azimuth_tail_limit",AzimuthPlan::limit);
        field("current_group_gpu_bytes",current_gpu);
        if(polar) {
            field("spectral_polar",true);field("polar_half_width",half);
            field("polar_incident_bound",azimuth->polar.bound);
        }
    }
#endif
    field("initial_s",init);field("currents_s",currents);
    field("low_memory",low_memory);
    out<<"  \"total_s\": "<<seconds()-start<<"\n}\n";
}
} // namespace prism

int main(int argc,char** argv) {
    try {
        if(argc<16 || argc>18) throw std::invalid_argument(
            "usage: fixed ka index aspect wave step edge near margin beta phi psi threads bits flags dir [cavity-mu [cache-bytes]]");
        const double mu=argc>=17 ? std::stod(argv[16]) : 0.;
        const size_t cache=argc>=18 ? std::stoull(argv[17]) : size_t(-1);
        if(std::stoi(argv[13])==64) prism::fixed<prism::Z>(argv,mu,cache);
        else prism::fixed<prism::C>(argv,mu,cache);
    } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
