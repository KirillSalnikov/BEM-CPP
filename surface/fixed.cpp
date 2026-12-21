// Currents for incident plane waves and both transverse polarizations.
// No spherical-wave expansions or T-matrix blocks are needed here.
#include "solver.hpp"
#include "probes.hpp"
#include "../facets/directions.hpp"
#include <memory>
#include <iostream>
#ifdef PRISM_CUDA
#include "direct_weights.hpp"
#endif

namespace prism {
template<class T>
void fixed(char** argv) {
    const double ka=std::stod(argv[1]),m=std::stod(argv[2]),aspect=std::stod(argv[3]),
                 wave=std::stod(argv[4]),step=std::stod(argv[5]),edge=std::stod(argv[6]),
                 near=std::stod(argv[7]),beta=std::stod(argv[9])*pi/180.,
                 phi=std::stod(argv[10])*pi/180.,psi=std::stod(argv[11])*pi/180.;
    const int margin=std::stoi(argv[8]),threads=std::stoi(argv[12]);
    const int flags=std::stoi(argv[14]);
    const bool paired=flags&1, low_memory=flags&2, plan=flags&4, gpu_weights=flags&8;
    const std::string dir=argv[15];
    if(!(ka>0. && ka<500 && m>0 && aspect>0 && wave>0 && step>0 && edge>0 && near>=0 &&
         margin>=2 && margin<=300 && threads>=1 && threads<=1024 && edge<=60 &&
         std::isfinite(step) && std::isfinite(m) && std::isfinite(aspect) &&
         std::isfinite(wave) && std::isfinite(near) &&
         beta>=0 && beta<=pi && std::isfinite(phi) && std::isfinite(psi)))
        throw std::invalid_argument("invalid fixed-direction parameters");
    omp_set_num_threads(threads);
    const double start=seconds();
    Mesh mesh(ka,aspect,step,edge,6);
    std::unique_ptr<directions::Grid> grid;
    if(std::filesystem::exists(dir+"/directions"))
        grid=std::make_unique<directions::Grid>(dir+"/directions");
    const int rays=grid?int(grid->rays.size()):1;
    // The full orientation grid may involve thousands of beams. Keep one
    // FP32 set of currents for it when the underlying solution is FP32.
    const bool compact=grid && !grid->single() && !grid->explicit_beams && std::is_same_v<T,C>;
    Near tables(mesh,m);
#ifdef PRISM_CUDA
    constexpr bool host=false;
#else
    const bool host=!(plan && (flags&16));
#endif
    const size_t n=size_t(8)*mesh.n;
    const size_t matrix=sizeof(T)*n*n, rhs=sizeof(T)*n*4*rays;
    const size_t weights=tables.estimate(near)/(paired?2:1);
    if(plan) {
        const size_t traces=size_t(mesh.n)*24*(8*(compact?sizeof(C):sizeof(Z))*rays+2*sizeof(Probes::Position));
        const size_t amplitudes=grid?grid->amplitudes()*sizeof(directions::Jones):0;
        const size_t cpu=(host?(low_memory?1:2)*matrix:0)+rhs+traces+weights*(host?1:2)+amplitudes
            +(!host && gpu_weights ? (256ULL<<20):0);
        std::cout<<"{\"points\":"<<mesh.n*24<<",\"unknowns\":"<<mesh.n*96
                 <<",\"largest_block\":"<<n<<",\"rays\":"<<rays
                 <<",\"currents_bytes\":"<<traces<<",\"near_bytes\":"<<weights
                 <<",\"array_bytes\":"<<cpu<<",\"gpu_solver_bytes_min\":"
                 <<(host?0:std::max<size_t>(matrix+rhs,gpu_weights?weights+(448ULL<<20):0))<<"}\n";
        return;
    }
    Probes probe(mesh,rays,compact);
    if(grid) {
        for(int j=0;j<rays;++j) {
            const auto& beam=grid->rays[j];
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
    if(matrix+rhs+(96ULL<<20)>free)
        throw std::runtime_error("insufficient free GPU memory for a dense LU block");
    const bool tile=matrix+rhs+weights+(256ULL<<20)>free;
    device.paired=paired;
    device.split_pairs=!tile;
#endif
    if(paired && (host || !std::is_same_v<T,C> || m<.8 || m>2 || std::abs(m-1.)<.02))
        throw std::invalid_argument("paired assembly requires CUDA, FP32 and adequate contrast");
#ifdef PRISM_CUDA
    direct_weights(device,tables,near,margin,paired,gpu_weights,tile);
#else
    if(gpu_weights)throw std::invalid_argument("GPU weights require CUDA");
    tables.prepare(near,margin,paired);
#endif
    const double init=seconds()-start;
    for(int s=0;s<4;++s) for(int first=0;first<2;first+=low_memory?1:2) {
        auto systems=assemble<T>(tables,s,first,low_memory?first:1,host);
        for(auto& sys:systems) {
            const int mirror=sys.mirror,h=sys.parity_z;
            Basis group(0,s,h);
            Matrix<T> rhs(mesh.n*(mirror?4:8),probe.inputs(mirror));
            probe.excite(rhs,0,mirror,group);
#ifdef PRISM_CUDA
            if(tile) device.assemble_tiled(tables,s,h,mirror,paired);
            else device.assemble(s,h,mirror,sys.a,paired);
            device.factor(sys.a,rhs,0);
            device.b.get(rhs.raw(),rhs.data.size());
#else
            solve(sys.a,rhs);
#endif
            probe.collect(rhs,0,mirror,group);
        }
    }
    const double currents=seconds()-start;
    if(grid) {
        std::vector<directions::Position> points;
        points.reserve(probe.cloud.size());
        for(const auto& p:probe.cloud)points.push_back({p.r,p.a,p.b,p.weight});
#ifdef PRISM_CUDA
        device.release_arrays();
        const void* input=compact?static_cast<void*>(probe.compact.raw()):static_cast<void*>(probe.currents.raw());
        directions::device_radiation(*grid,points,input,compact,compact,wave,dir);
#else
        if(compact) directions::radiation(*grid,points,probe.compact,wave,dir);
        else directions::radiation(*grid,points,probe.currents,wave,dir);
#endif
    } else probe.save(dir);
    std::ofstream out(dir+"/surface.json");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(16)<<"{\n";
    auto field=[&](const char* key,auto value) {out<<"  \""<<key<<"\": "<<value<<",\n";};
    field("ka",ka);field("index",m);field("aspect",aspect);field("wavelength",wave);
    field("step",step);field("edge",edge);field("near",near);field("margin",margin);
    field("points",mesh.n*24);field("probes",rays);field("bits",int(sizeof(T))*4);
    field("threads",threads);field("cuda",!host);field("paired_assembly",paired);
    field("gpu_weights",gpu_weights);
    field("current_bits",compact?32:64);
    field("initial_s",init);field("currents_s",currents);
    field("low_memory",low_memory);
    out<<"  \"total_s\": "<<seconds()-start<<"\n}\n";
}
} // namespace prism

int main(int argc,char** argv) {
    try {
        if(argc!=16) throw std::invalid_argument(
            "usage: fixed ka index aspect wave step edge near margin beta phi psi threads bits paired dir");
        if(std::stoi(argv[13])==64) prism::fixed<prism::Z>(argv);
        else prism::fixed<prism::C>(argv);
    } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
