#include "solver.hpp"
#include "probes.hpp"
#include "angular.hpp"
#include "packing.hpp"
#include "illumination.hpp"
#include "residual.hpp"
#include "lu_plan.hpp"
#include "sector_panels.hpp"
#include <memory>
#include <future>
#include <sstream>
#ifdef PRISM_CUDA
#include "cuda.hpp"
#include "block_lu.hpp"
#include "product.hpp"
#include "direct_weights.hpp"
#endif
#if defined(__GNUC__) && !defined(_WIN32)
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
#endif
#include <iostream>
#include <cstdlib>
namespace prism {
struct Input {
    double x=2.,m=1.3116,aspect=1.6495721976846451,wave=.532;
    double step=1.8,edge=7.,near=7.,cap=1.,cavity_mu=0.;
    int base=6,margin=10,threads=1,L=0,max_m=0,one=-1,probe=0;
    int batch=0,tile=0,groups=0,checks=0;
    bool keep=true,mixed=false,paired=false,schur=false,stream=false,blocked=false,pinned=false;
    bool gpu_weights=false;
    std::string scratch;
    std::string storage="auto";
    size_t cache=0,angular_host=0;
    LuOptions lu;
#ifdef PRISM_CUDA
    bool host=false,verify=false;
#else
    bool host=true,verify=false;
#endif
    bool emulate=false,plan=false,json=false,fp64=false,reciprocal=false,low_memory=false;
    std::string path="surface_run";
    bool gpu_build() const {
#ifdef PRISM_CUDA
        return true;
#else
        return emulate;
#endif
    }
    Input(int argc,char** argv) {
        for(int i=1;i<argc;++i) {
            std::string k=argv[i];
            if (k=="--plan-cuda") {plan=json=emulate=true;host=false;continue;}
            if (k=="--mixed-assembly") {mixed=true;continue;}
            if (k=="--gpu-weights") {gpu_weights=true;continue;}
            if (k=="--schur") {schur=true;continue;}
            if (k=="--schur-stream") {schur=stream=true;continue;}
            if (k=="--block-lu") {blocked=true;continue;}
            if (k=="--pinned-transfer") {pinned=true;continue;}
            if (k=="--paired-assembly") {paired=mixed=true;continue;}
            if (k=="--host-assembly") {host=true;continue;}
            if (k=="--check-assembly") {verify=true;continue;}
            if (k=="--plan-json") {json=true;plan=true;continue;}
            if (k=="--plan") {plan=true;continue;}
            if (k=="--fp64") {fp64=true;continue;}
            if (k=="--low-memory") {low_memory=true;continue;}
            if (k=="--reciprocal") {reciprocal=true;continue;}
            if (k=="--skip-t-files") {keep=false;continue;}
            if(++i>=argc) throw std::invalid_argument("missing value after "+k);
            const std::string val=argv[i];
            if(k=="--ka") x=std::stod(val);
            else if(k=="--index") m=std::stod(val);
            else if(k=="--aspect") aspect=std::stod(val);
            else if(k=="--cavity-mu") cavity_mu=std::stod(val);
            else if(k=="--wavelength") wave=std::stod(val);
            else if(k=="--step") step=std::stod(val);
            else if(k=="--edge") edge=std::stod(val);
            else if(k=="--near") near=std::stod(val);
            else if(k=="--cap") cap=std::stod(val);
            else if(k=="--base") base=std::stoi(val);
            else if(k=="--margin") margin=std::stoi(val);
            else if(k=="--threads") threads=std::stoi(val);
            else if(k=="--lmax") L=std::stoi(val);
            else if(k=="--mmax") max_m=std::stoi(val);
            else if(k=="--probes") probe=std::stoi(val);
            else if(k=="--residual-sites") checks=std::stoi(val);
            else if(k=="--angular-batch") batch=std::stoi(val);
            else if(k=="--azimuth-batch") groups=std::stoi(val);
            else if(k=="--gpu-tile") tile=std::stoi(val);
            else if(k=="--weight-storage") storage=val;
            else if(k=="--lu-scratch") scratch=val;
            else if(k=="--lu-cache-bytes") cache=std::stoull(val);
            else if(k=="--lu-vram-bytes") lu.vram=std::stoull(val);
            else if(k=="--angular-host-bytes") {
                angular_host=std::stoull(val);
                if(!angular_host || angular_host>(1ULL<<60))
                    throw std::invalid_argument("invalid angular host budget");
            }
            else if(k=="--economy-gpu-bytes") {
                lu.economy=std::stoull(val);
                if(!lu.economy || lu.economy>(1ULL<<60))
                    throw std::invalid_argument("invalid economy GPU budget");
            }
            else if(k=="--lu-gemm") lu.gemm=val;
            else if(k=="--block") one=std::stoi(val);
            else if(k=="--out") path=val;
            else throw std::invalid_argument("unknown option "+k);
        }
#ifndef PRISM_CUDA
        if(!emulate && (mixed||gpu_weights||schur||blocked||pinned||tile||verify||storage!="auto"||!scratch.empty()||cache))
            throw std::invalid_argument("CUDA arguments require a GPU build or --plan-cuda");
#endif
        for(double v:{x,m,aspect,wave,step,edge,cap})
            if(!(v>0 && std::isfinite(v))) throw std::invalid_argument("positive input expected");
        const int max_order=lu.economy?native_max_degree:440;
        if(!(near>=0 && std::isfinite(near))|| base<2 || margin<2 || threads<1||one>=8 ||one< -1||
           probe<0||probe>1000||(probe&&one!=-1)||L<0||L>max_order||edge>60||base>1000) throw std::invalid_argument("invalid integration or mode option");
        const double w=column_width(x,aspect,cavity_mu);
        const double r=std::hypot(w/sqrt3,.5*w*aspect);
        if(!L && r<max_order) L=int(std::ceil(r+2.6*std::cbrt(r)+2));
        if(!L || L>max_order || max_m<0 || max_m>L || x>500.) throw std::invalid_argument("invalid spherical order or size");
        if(!max_m) max_m=L;
        if(checks<0) throw std::invalid_argument("negative residual sample count");
        if(host && verify) throw std::invalid_argument("assembly flags conflict");
        if(host && gpu_weights) throw std::invalid_argument("GPU quadrature needs GPU assembly");
        if((schur||blocked) && (host||verify||paired || (schur&&blocked)))
            throw std::invalid_argument("choose one block algorithm with plain or mixed CUDA assembly");
        if((!scratch.empty()&&!blocked) || (scratch.empty()&&cache))
            throw std::invalid_argument("LU scratch requires block LU, a cache limit also needs a scratch directory");
        lu.validate(blocked,!fp64);
        if(angular_host && (!lu.economy || !keep || !batch))
            throw std::invalid_argument("angular host bands require economy mode with T output and Gauss averaging");
        if(lu.economy && (!gpu_build() || !blocked || !low_memory || !mixed || !gpu_weights ||
            scratch.empty() || storage!="stream" || probe || fp64))
            throw std::invalid_argument("T economy requires CUDA FP32 mixed block LU, low memory, "
                                        "streamed GPU weights, scratch and no auxiliary probes");
        if((schur||blocked) && !tile) tile=2048;
        if(storage!="auto" && (host||verify||(storage!="stream"&&storage!="resident"&&storage!="grouped")))
            throw std::invalid_argument("invalid weight storage policy");
        if(storage=="grouped" && !blocked) throw std::invalid_argument("grouped weights require block LU");
        if(pinned && !blocked) throw std::invalid_argument("pinned transfers require block LU");
        if(storage=="stream" && !tile) tile=2048;
        if(tile<0 || tile>65535 || (tile && (host||verify)))
            throw std::invalid_argument("GPU tile requires device assembly and 1 to 65535 columns");
        if(mixed&&(fp64||host||std::abs(m-1.)<.02||m<.8||m>2.))
            throw std::invalid_argument("mixed assembly needs GPU, single precision, 0.8 <= index <= 2 and |index-1| >= 0.02");
        if(m>100 || threads>1024 || margin>300 || path.empty() || !std::isfinite(r) || r>10000)
            throw std::invalid_argument("out of range");
        if(L<3 && one==-1) throw std::invalid_argument("full T matrix needs L >= 3");
        if(batch<0 || batch>64 || (batch && one!=-1) || (!batch && !keep))
            throw std::invalid_argument("angular quadrature needs a batch and all eight T blocks");
        if(groups<0 || groups>512 || (groups && !batch))
            throw std::invalid_argument("azimuth batches require Gauss integration");
    }
};

inline std::string sector_path(const Input& in,const Basis& b) {
    return in.path+"/s"+std::to_string(b.s)+"p"+std::to_string(b.h)+".bin";
}
inline std::string sector_header(const Input& in,const Basis& b) {
    std::ostringstream out;
    out << std::setprecision(17);
    if(in.cavity_mu>0) out << "IITMCAV2_" << in.cavity_mu;
    else out << "IITMPLN1";
    out << " " << in.x << " " << in.m << " " << in.aspect
        << " " << b.L << " 1 1 " << b.s << " " << b.h << " " << b.waves.size() << "\n1\n";
    return out.str();
}
inline void save(const Input& in, const Basis& b,Matrix<Z>& t) {
    const auto path=sector_path(in,b);
    std::ofstream out(path+".tmp",std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out<<sector_header(in,b);
    out.write(reinterpret_cast<const char*>(t.raw()),t.data.size()*sizeof(Z));
    out.close();
    std::filesystem::rename(path+".tmp",path);
}
// In economy mode with persistent blocks the angular table never coexists
// with the LU cache or the complex128 sector. Read only whole-column panels.
constexpr size_t replay_panel=32ULL<<20;
inline void read_sectors(const Input& in,angular::Coefficients& table) {
    std::vector<Z> panel(replay_panel/sizeof(Z));
    for(int s=0;s<4;++s) for(int h=0;h<2;++h) {
        Basis b(in.L,s,h);
        const int rows=int(b.waves.size());
        const std::string path=sector_path(in,b),expected=sector_header(in,b);
        std::ifstream file(path,std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        std::string header(expected.size(),' ');
        file.read(header.data(),header.size());
        if(header!=expected || std::filesystem::file_size(path)!=expected.size()+sizeof(Z)*rows*rows)
            throw std::runtime_error("invalid saved T sector during angular replay");
        table.accept(b);
        const int width=int(panel.size()/rows);
        for(int j=0;j<rows;j+=width) {
            const int count=std::min(width,rows-j);
            file.read(reinterpret_cast<char*>(panel.data()),sizeof(Z)*rows*count);
            table.add_columns(b,panel.data(),j,count);
        }
    }
}
// A single background write may overlap the following GPU solve. Both
// arrays are recycled between sectors. The final join reports I/O errors.
struct BlockWriter {
    const Input& in;
    Matrix<Z> spare{0,0};
    std::future<double> pending;
    double active=0,waiting=0;
    explicit BlockWriter(const Input& input):in(input) {}
    void finish() {
        if(!pending.valid()) return;
        const double started=seconds();
        active+=pending.get();
        waiting+=seconds()-started;
    }
    void submit(const Basis& b,Matrix<Z>& t) {
        if(!in.keep) return;
        if(in.host || in.low_memory || in.one!=-1) {
            double started=seconds();
            save(in,b,t);
            const double elapsed=seconds()-started;
            active+=elapsed; waiting+=elapsed;
        } else {
            finish();
            std::swap(t,spare);
            pending=std::async(std::launch::async,[this,b] {
                double started=seconds();
                save(in,b,spare);
                return seconds()-started;
            });
        }
    }
};
template<class T>
void run(Input in) {
    double start=seconds();
    Mesh mesh(in.x,in.aspect,in.step,in.edge,in.base,in.cap,in.cavity_mu);
    if(in.gpu_weights) for(const auto& panel:mesh.patches)
        check_product_size(panel);
    double n=mesh.n*8.;
    const bool reduced_weights=in.mixed&&!in.host&&!in.verify;
    const bool economy=in.lu.economy!=0;
    const bool deferred=economy && in.batch && in.keep;
    const bool panel_output=economy && in.keep;
    // The full-size complex sectors need the most temporary storage.
    // Finish them before the four smaller mirror sectors occupy the disk.
    // The file names and the angular contraction order remain canonical.
    const auto sector_order=panel_output?std::array<int,4>{1,2,0,3}:std::array<int,4>{0,1,2,3};
    const WaveLayout w{mesh.n,in.L,in.max_m};
    const size_t wave_input=w.bytes()-sizeof(double)*w.n*w.pairs();
    // Both mirror copies use the same cuts. Solve wide incident panels in
    // multiple passes and accumulate the projection across all cut rows.
    int divisions=2;
    auto slab_rows=[&] {return 4*((size_t(mesh.n)+divisions-1)/divisions);};
    auto slab_gpu=[&] {
        const size_t d=slab_rows(),width=lu_panel_width(d,in.tile);
        // Include the bounded quadrature band and room for pivots, codes,
        // triangular solves and the cuSOLVER workspace.
        return sizeof(T)*lu_base_words(d,d,width)+wave_input+mesh.n*sizeof(DeviceSite)+(768ULL<<20);
    };
    if(economy) {
        while(slab_gpu()>in.lu.economy) {
            if(++divisions>std::min(mesh.n,16))
                throw std::runtime_error("T economy GPU budget too small for 32 LU blocks");
        }
        in.lu.vram=std::min<size_t>(in.lu.vram,in.lu.economy-slab_gpu());
        if(in.batch && angular::Layout(in.L,in.max_m,1).slice(0,1).bytes()>in.lu.economy)
            throw std::runtime_error("T economy GPU budget too small for one angular slice");
    }
    const size_t part=slab_rows();
    const size_t factor_rows=in.blocked?part:size_t(mesh.n)*(in.schur?4:8);
    Near tables(mesh,in.m);
    const size_t near_size=tables.estimate(in.near)/(reduced_weights?2:1);
    // When the weights would occupy the entire cache, compare the cost
    // of paging them once and reading them 16 times (8 mirror systems
    // and 4 double-sided systems) with reuse in the four largest solves.
    size_t weight_cache=economy?std::min(near_size,in.cache/sizeof(float)*sizeof(float)):0;
    size_t lower_savings=0;
    if(weight_cache && in.cache<=near_size && in.one<0) {
        const auto parts=slabs(mesh.n,0,divisions);
        const size_t width=lu_panel_width(part,in.tile),budget=in.lu.vram/sizeof(T);
        for(int s:{1,2}) {
            // Both horizontal parities have the same number of columns.
            const size_t cols=Basis(in.L,s,0).subset(0,in.max_m).size();
            if(!cols) continue;
            const auto span=spherical_span(part,cols,budget);
            const auto charge=span>part?2*part*(span-part):0;
            const auto cache=lu_layout(2*divisions,part,cols,width,span,budget-charge,in.pinned);
            lower_savings+=2*sizeof(T)*lu_lower_savings(parts,cache,cols,in.cache/sizeof(T));
        }
        if(lower_savings>17*weight_cache) weight_cache=0;
    }
    const size_t weight_spill=economy?near_size-weight_cache:0;
    const size_t lu_cache=(in.cache-weight_cache)/sizeof(T)*sizeof(T);
    if(in.json) {
        size_t peak=0,disk=0,gpu_peak=0,t_payload=0,qmax=0,stage_bytes=0;
        size_t preferred=0,extra_gpu=0;
        size_t samples=mesh.n*24,staged=0,spilled=0;
        size_t traces=in.probe ? samples*(13*8+8*in.probe*16)+16+96*in.probe : 0;
        size_t shared_peak=0;
        for(int sector:sector_order) for(int h=0;h<2;++h) {
            const int idx=2*sector+h;
            if(in.one!=-1 && idx!=in.one) continue;
            Basis b(in.L,idx/2,idx%2);
            const size_t q=b.waves.size();
            const bool split=b.s==0 || b.s==3;
            const size_t modes=split ? std::max(b.subset(-1,in.max_m).size(),b.subset(1,in.max_m).size())
                                     : b.subset(0,in.max_m).size();
            const size_t N=(split?4:8)*mesh.n;
            const size_t copies=(split?2:1)*(in.low_memory||in.one>=0?1:2);
            const size_t extra=in.probe*(split?2:4);
            t_payload+=16*q*q;
            qmax=std::max(qmax,modes);
            if(!split) stage_bytes=std::max(stage_bytes,sizeof(T)*(N/2)*(N/2+2*(modes+extra)));
            const size_t files_before=disk;
            if(in.keep) disk+=16*q*q+std::max<size_t>(128,sector_header(in,b).size());
            const size_t matrices=(in.host || in.verify) ? N*copies : 0;
            const size_t waves=(in.host||in.verify) ? 2*modes : 0;
            const int buffers=panel_output || (!in.keep && in.m!=1.) ? 0 :
                              in.keep&&!in.host&&!in.low_memory&&in.one==-1 ? 2:1;
            size_t live=sizeof(T)*modes*modes;
            if(in.schur&&!split) live+=sizeof(T)*(N/2)*(N/2+2*(modes+extra));
            if(in.blocked) {
                // Count host / scratch costs conservatively even if VRAM is busy.
                const size_t width=lu_panel_width(part,in.tile);
                const size_t cols=modes+extra;
                const size_t parts=split?divisions:2*divisions;
                const size_t budget=in.lu.vram/sizeof(T);
                const size_t span=economy?spherical_span(part,cols,budget):cols;
                const size_t charged=economy && span>part?2*part*(span-part):0;
                const auto layout=lu_layout(parts,part,cols,width,span,budget-charged,in.pinned);
                extra_gpu=std::max(extra_gpu,sizeof(T)*(layout.words()+charged));
                preferred=std::max(preferred,sizeof(T)*(lu_base_words(part,span,width)+layout.words()));
                // Last elimination step includes upper tiles, one lower row and all right sides.
                const size_t bytes=sizeof(T)*part*((parts-1)*(parts+2)/2*part+parts*(modes+extra));
                const size_t ram=in.scratch.empty()?bytes:std::min(bytes,lu_cache);
                staged=std::max(staged,ram);
                spilled=std::max(spilled,bytes-ram);
                shared_peak=std::max(shared_peak,files_before+(bytes-ram));
                const size_t currents=std::min(ram,sizeof(T)*parts*part*(modes+extra));
                live=(economy?ram+live:std::max(ram,currents+live))+(bytes>ram||in.pinned?(32ULL<<20):0);
                if(panel_output) {
                    if(split) live+=sizeof(T)*modes*modes;
                    live+=SectorPanels<T>::budget;
                }
            }
            peak=std::max(peak,buffers*16*q*q+sizeof(T)*N*(matrices+waves+extra)+live);
            if(in.gpu_build()) {
            if(in.blocked) {
                gpu_peak=std::max(gpu_peak,sizeof(T)*lu_base_words(part,part,lu_panel_width(part,in.tile))+
                   (size_t(128)<<20)+sizeof(int)*(part+1)+sizeof(Mode)*modes);
            } else if(in.schur && !split) {
                const auto d=N/2, rhs=modes+extra;
                const size_t held=in.stream?std::max({2*d,d+rhs,2*rhs}):std::max(2*d+rhs,d+2*rhs);
                gpu_peak=std::max(gpu_peak,sizeof(T)*(d*held+
                                  (d+(in.stream?std::max(d,modes):modes))*std::min(d,size_t(in.tile)))+
                                  sizeof(int)*(d+1)+sizeof(Mode)*modes);
            } else {
                const size_t panels=in.tile ? (2*N+modes)*std::min(size_t(in.tile),modes)
                                            : N*(2*modes+extra)+modes*modes;
                gpu_peak=std::max(gpu_peak,sizeof(T)*(N*N*(1+int(in.paired&&split&&!in.tile))+panels)+
                                               sizeof(int)*(N+1)+sizeof(Mode)*modes);
            }
            }
        }
        const size_t near=near_size;
        if(in.blocked) {
            preferred+=wave_input+sizeof(Mode)*qmax+sizeof(int)*(part+1);
            preferred+=in.storage=="stream" || in.storage=="grouped" ?
                (128ULL<<20) : near+mesh.n*(sizeof(DeviceSite)+18*sizeof(DeviceImage));
        }
        const size_t resident=economy?weight_cache+(512ULL<<20)+size_t(mesh.n)*
            (divisions*(sizeof(DeviceSite)+18*sizeof(DeviceImage)+sizeof(size_t))+256):near;
        const size_t auxiliary=resident+traces+mesh.n*18*sizeof(Image)+in.threads*8*size_t(in.L+1)*(in.L+1);
        if(!in.host) {
            if(in.tile) {
                gpu_peak+=wave_input;
                peak+=wave_input+std::min<size_t>(near,128ULL<<20);
            } else {
                gpu_peak+=near+mesh.n*(sizeof(DeviceSite)+18*sizeof(DeviceImage))+w.bytes();
                peak=std::max(peak,wave_input);
            }
        }
        if(!in.host && (!in.tile || in.storage!="stream"))
            peak=std::max(peak,near+mesh.n*18*sizeof(Image)*(in.blocked?2:1));
        if(in.gpu_weights) {
            peak=std::max<size_t>(peak,256ULL<<20);
            if(economy) {
                gpu_peak=slab_gpu();
                preferred=gpu_peak+extra_gpu;
            } else gpu_peak=std::max<size_t>(gpu_peak,near+(448ULL<<20));
        }
        peak+=auxiliary;
        if(in.checks) peak+=12*(2*sizeof(Z)*(8*size_t(mesh.n)+qmax)+sizeof(Mode)*qmax)+
                            in.threads*8*size_t(in.L+1)*(in.L+1);
        const size_t solve_peak=peak;
        size_t angular_bytes=0,angular_min=0,coefficients=0,compact=0,host_peak=0,band_count=0;
        if(in.batch) {
            angular::Layout angular_plan(in.L,in.max_m,in.batch);
            const auto part=angular_plan.slice(0,in.groups?in.groups:angular_plan.V);
            angular_bytes=part.bytes();
            compact=sizeof(float)*angular_plan.compact_offsets(nullptr,in.reciprocal);
            coefficients=in.tile?compact:sizeof(float)*angular_plan.coefficients();
            // Only the angular table, an input slab, the unpacking slab
            // and small diagnostics are live during a deferred average.
            if(deferred) {
                const angular::Bands bands(angular_plan,in.reciprocal,in.angular_host);
                band_count=bands.ends.size();
                host_peak=bands.words*sizeof(float);
                peak=std::max<size_t>(peak,host_peak+replay_panel+(256ULL<<20));
            } else peak+=coefficients;
            if(in.gpu_build()) {
                angular_min=angular::Layout(in.L,in.max_m,1).slice(0,1).bytes();
            } else {
                if(!in.tile) angular_bytes-=sizeof(float)*part.coefficients();
                angular_bytes+=coefficients;
                peak=std::max(peak,angular_bytes+traces);
            }
            disk+=8*8*(2*in.L+1);
        }
        // A streamed sector is written only after its LU temporaries are
        // closed. Elsewhere allow all output to overlap with scratch.
        const size_t shared=weight_spill+traces+
                            (panel_output?std::max(shared_peak,disk):spilled+disk);
        std::cout << std::setprecision(13)
                  << "{\"points\":"<<samples<<",\"unknowns\":"<<samples*4
                  << ",\"largest_block\":"<<mesh.n*8<<",\"near_bytes\":"<<near
                  << ",\"factor_rows\":"<<factor_rows
                  << ",\"lu_parts\":"<<(in.blocked?2*divisions:0)
                  << ",\"lu_economy_bytes\":"<<in.lu.economy
                  << ",\"lu_weight_cache_bytes\":"<<weight_cache
                  << ",\"lu_weight_scratch_bytes\":"<<weight_spill
                  << ",\"lu_lower_savings_bytes\":"<<lower_savings
                  << ",\"lu_deferred_average\":"<<int(deferred)
                  << ",\"lu_panel_output\":"<<int(panel_output)
                  << ",\"lu_host_bands\":"<<band_count
                  << ",\"lu_host_band_bytes\":"<<host_peak
                  << ",\"lu_solve_host_bytes\":"<<solve_peak
                  << ",\"lu_shared_peak_bytes\":"<<shared
                  << ",\"lu_bytes\":"<<sizeof(T)*factor_rows*factor_rows
                  << ",\"block_staged_bytes\":"<<staged<<",\"block_scratch_bytes\":"<<spilled
                  << ",\"t_payload_bytes\":"<<t_payload<<",\"max_rhs\":"<<qmax
                  << ",\"wave_input_bytes\":"<<wave_input
                  << ",\"compact_bytes\":"<<compact<<",\"schur_stage_bytes\":"<<stage_bytes
                  << ",\"tiled_host_base_bytes\":"<<auxiliary+wave_input+std::min<size_t>(near,128ULL<<20)
                  << ",\"array_bytes\":"<<peak<<",\"file_bytes\":"<<disk+traces
                  << ",\"angular_bytes\":"<<angular_bytes
                  << ",\"gpu_angular_bytes_min\":"<<angular_min
                  << ",\"gpu_solver_bytes_min\":"<<gpu_peak
                  << ",\"gpu_requested_bytes\":"<<gpu_peak
                  << ",\"lu_preferred_gpu_bytes\":"<<preferred
                  << ",\"lu_preferred_extra_bytes\":"<<extra_gpu
                  << ",\"reduced_weights\":"<<int(reduced_weights)
                  << ",\"coefficient_bytes\":"<<coefficients
                  << ",\"order\":"<<in.L<<",\"max_m\":"<<in.max_m
                  << ",\"width_k\":"<<mesh.width<<",\"height_k\":"<<mesh.h
                  << ",\"cavity_mu\":"<<in.cavity_mu<<",\"pit_depth_k\":"<<mesh.patches[1].depth
                  << ",\"area_k2\":"<<mesh.exact_area()
                  << ",\"area_error\":"<<mesh.area/mesh.exact_area()-1<<"}\n";
        return;
    }
    std::cout << std::setprecision(10) << "ka "<<in.x<<" m "<<in.m<<" L "<<in.L
              << " points "<<mesh.n*24<<" system "<<n<<" matrix_GiB "<<n*n*sizeof(T)/(1ULL<<30)
              << " grid "<<mesh.patches[0].max_u<<"x"<<mesh.patches[0].v.n
              <<" cap "<<mesh.patches[1].full<<" area_rel "<<mesh.area/mesh.exact_area()-1<<std::endl;
    if(in.plan) return;
    std::filesystem::create_directories(in.path);
#ifdef PRISM_CUDA
    Staging weights_pool(in.scratch,weight_cache);
    CudaSolver<T> device;
    device.paired=in.paired;
    Staging pool(in.scratch,lu_cache);
    LuMetrics lu_stats;
    if(in.pinned) device.window.enable(Staging::chunk);
    double largest_cross=0;
    bool stream_used=false;
#endif
    const double initialized=seconds()-start;
    bool resident_geometry=false,grouped_geometry=false;
#ifdef PRISM_CUDA
    // Choose panels before allocating any large workspace. The LU itself
    // stays resident. Peak sizes from --plan-json describe the requested
    // path, while surface.json records the width actually used.
    if(!in.host && !in.verify) {
        const bool small=in.one>=0 && (in.one/2==0 || in.one/2==3);
        const size_t dim=in.blocked?part:size_t(mesh.n)*(small||in.schur?4:8);
        const size_t free=device.available_bytes();
        if(economy && free<slab_gpu())
            throw std::runtime_error("insufficient free VRAM for the planned T economy slabs");
        std::cout<<"CUDA free after context MiB "<<free/1048576.<<std::endl;
        if(sizeof(T)*dim*dim+(96ULL<<20)>free)
            throw std::runtime_error("insufficient free GPU memory for the largest dense LU block");
        if(in.schur && !small && 2*sizeof(T)*dim*dim+(128ULL<<20)+2*sizeof(T)*dim>free)
            throw std::runtime_error("insufficient free GPU memory for two Schur quadrants");
        if(in.blocked) {
            const WaveLayout waves{mesh.n,in.L,in.max_m};
            const size_t base=waves.bytes()-waves.pairs()*waves.n*sizeof(double);
            if(sizeof(T)*dim*(3*dim+1)+base+(384ULL<<20)>free)
                throw std::runtime_error("insufficient GPU memory for three LU tiles");
        }
        size_t q=0;
        for(int s=0;s<4;++s) {
            if(in.one>=0 && s!=in.one/2) continue;
            Basis b(in.L,s,0);
            q=std::max(q,b.subset(0,in.max_m).size());
        }
        const WaveLayout waves{mesh.n,in.L,in.max_m};
        const size_t geometry=near_size+
                              mesh.n*(sizeof(DeviceSite)+18*sizeof(DeviceImage));
        if(!in.tile) {
            const size_t solve=sizeof(T)*(dim*(dim+2*q+4*in.probe)+q*q);
            const size_t basis=waves.bytes()+geometry;
            if(basis+solve+solve/20+(256ULL<<20)>free) {
                in.tile=2048;
                std::cout<<"automatic GPU panel mode, at most "<<in.tile<<" columns"<<std::endl;
            }
        }
        // As in the resident-panel BEM benchmark, keep immutable inputs
        // across solves when they do not crowd out the requested panels.
        // Here those inputs are the prism images and product-integral weights.
        if(in.tile && in.storage!="stream" && in.storage!="grouped") {
            const size_t base=waves.bytes()-waves.pairs()*waves.n*sizeof(double);
            const size_t b=sizeof(T),width=std::min(dim,size_t(in.tile));
            size_t solve=b*(dim*dim+(2*dim+q)*std::min(width,q));
            if(in.blocked) solve=b*dim*(3*dim+width);
            if(in.schur && !small) {
                const size_t r=q+4*in.probe;
                const size_t held=in.stream?std::max({2*dim,dim+r,2*r}):std::max(2*dim+r,dim+2*r);
                solve=std::max(solve,b*(dim*held+(dim+std::max(dim,q))*width));
            }
            resident_geometry=solve+base+geometry+(512ULL<<20)<=free;
            if(!resident_geometry && in.storage=="resident")
                throw std::runtime_error("resident geometry and requested CUDA panels exceed free VRAM");
        }
        grouped_geometry=in.blocked && !resident_geometry && in.storage!="stream";
        if(in.tile) std::cout<<"product weights "<<(economy?"paged":resident_geometry?"resident":grouped_geometry?"grouped":"streamed")<<std::endl;
    }
    device.split_pairs=!in.tile;
#endif
    size_t near_bytes=0;
#ifdef PRISM_CUDA
    ProductInfo product;
    const bool direct_weights=in.gpu_weights && (!in.tile || resident_geometry);
    if(economy) {
        near_bytes=near_size;
        product=paged_weights(device,tables,in.near,in.margin,divisions,weights_pool);
    } else if(in.gpu_weights) {
        const auto count=near_size/(reduced_weights?sizeof(float):sizeof(double));
        near_bytes=count*(reduced_weights?sizeof(float):sizeof(double));
        void* output=nullptr;
        if(direct_weights) {
            if(reduced_weights) { device.reduced.reserve(count); output=device.reduced.ptr; }
            else { device.weights.reserve(count); output=device.weights.ptr; }
        }
        product=device_product(tables,in.near,in.margin,reduced_weights,device.ctx.blas,output);
        device.peak=std::max(device.peak,product.peak+device.geometry_bytes());
        if(!direct_weights && tables.bytes()!=near_bytes)
            throw std::runtime_error("GPU quadrature output size");
        // The verification path always evaluates the CPU operator with
        // fresh host weights, independent of the CUDA product quadrature.
        if(in.verify) tables.prepare(in.near,in.margin);
    } else
#endif
    {
        tables.prepare(in.near,in.margin,reduced_weights);
        near_bytes=tables.bytes();
    }
    const double pre=seconds()-start;
#ifdef PRISM_CUDA
    if(!in.host && (!in.tile || resident_geometry)) {
        device.upload(tables,0,-1,direct_weights);
        device.resident=resident_geometry;
    } else if(grouped_geometry) device.groups=std::make_unique<SourceGroups>(tables);
#endif
    const double transfer=seconds()-start-pre;
    if(!in.host && !in.verify && (!in.tile || resident_geometry || grouped_geometry)) tables.rows.clear();
    std::cout<<"product_weights_s "<<pre-initialized<<" MiB "<<near_bytes/1048576.<<std::endl;
    double mat_time=transfer,rhs_time=0.,sol_time=0.,proj_time=0.;
#ifdef PRISM_CUDA
    if(!in.host) {
        const double before=seconds();
        if(in.tile) device.host_waves=std::make_unique<WaveInput>(mesh,in.L,in.max_m);
        else device.prepare_waves(mesh,in.L,in.max_m);
        rhs_time+=seconds()-before;
    }
#endif
    double packed=seconds();
    std::unique_ptr<angular::Coefficients> angular_data;
    float* gpu_accumulator=nullptr;
#ifdef PRISM_CUDA
    if(in.batch && !in.host && !in.tile && in.m!=1.)
        gpu_accumulator=device.prepare_average({in.L,in.max_m,in.batch},in.probe);
#endif
    const bool gpu_pack=gpu_accumulator!=nullptr;
    const bool direct=gpu_pack&&!in.keep;
    const bool pack_host=in.batch&&!gpu_pack&&!in.keep&&in.m!=1.;
    if(in.batch && !deferred) angular_data=std::make_unique<angular::Coefficients>(
                 in.L,in.max_m,in.batch,gpu_accumulator,in.tile!=0,in.reciprocal);
    packed=seconds()-packed;
    double diagnostics=0.;
    Stats stat;
    Residual residual;
    BlockWriter writer(in);
    Matrix<Z> t(0,0);
    Matrix<T> block(0,0);
    Probes probes(mesh,in.probe);
#ifdef PRISM_CUDA
    size_t written=0,shared_peak=0,spill_peak=0;
#endif
    for(int sector:sector_order) {
        if(in.one!=-1 && sector!=in.one/2) continue;
        const int lo=in.one==-1 ? 0 : in.one%2;
        const int hi=in.one==-1 ? 1 : lo;
        for(int first=lo;first<=hi;first+=in.low_memory?1:2) {
            const int last=in.low_memory?first:hi;
            double a=seconds();
            auto systems=assemble<T>(tables,sector,first,last,in.host||in.verify);
            double f=seconds();
            mat_time+=f-a;
            std::cout<<"s"<<sector<<" systems "<<systems.size()<<" matrix "<<f-a<<std::endl;
            for(int parity_z=first;parity_z<=last;++parity_z) {
                Basis b(in.L,sector,parity_z);
                int nq=b.waves.size();
                SectorPanels<T> sector_output;
                if(!direct&&!pack_host&&!panel_output) {
                    t.nr=t.nc=nq;
                    t.data.assign(size_t(nq)*nq,Z{});
                }
                std::vector<angular::Moments> columns(gpu_pack||pack_host?nq:0);
                for(auto& sys:systems) {
                    if(sys.parity_z!=parity_z) continue;
                    int mirror=sys.mirror;
                    auto ids=b.subset(mirror,in.max_m);
                    if(ids.empty()) continue;
                    const int size=(mirror?4:8)*mesh.n,q=ids.size();
                    if(in.checks) residual.cases.emplace_back(b,ids,mirror,size);
#ifdef PRISM_CUDA
                    if(in.checks) device.start_codes(residual.cases.back().phases,size);
                    if(in.blocked || (in.schur&&!mirror)) {
                        Matrix<T> rhs(size,probes.inputs(mirror));
                        probes.excite(rhs,0,mirror,b);
                        if(in.blocked) block=Matrix<T>(0,0);
                        else {
                            block.nr=block.nc=q;
                            block.data.resize(size_t(q)*q);
                        }
                        const auto cost=in.blocked?
                            block_project(device,tables,b,ids,mirror,rhs,block,in.mixed,in.tile,pool,in.lu,lu_stats,
                                          nullptr,divisions):
                            schur_project(device,tables,b,ids,rhs,block,in.mixed,in.tile,in.stream);
                        stream_used=stream_used||cost.streamed;
                        mat_time+=cost.assembly; rhs_time+=cost.waves;
                        sol_time+=cost.solve; proj_time+=cost.projection;
                        largest_cross=std::max(largest_cross,cost.largest_cross);
                        if(in.checks) device.finish_codes(residual.cases.back().current);
                        probes.collect(rhs,0,mirror,b);
                        const auto begin=seconds();
                        if(pack_host) angular::pack_host(*angular_data,b,ids,mirror,in.reciprocal,block,columns);
                        else if(panel_output) sector_output.add(b,ids,mirror,block);
                        else expand(b,ids,mirror,block,t);
                        packed+=seconds()-begin;
                        continue;
                    }
                    if(!in.host) {
                        const double before=seconds();
                        if(in.tile) device.assemble_tiled(tables,b.s,b.h,mirror,in.mixed);
                        else device.assemble(b.s,b.h,mirror,sys.a,in.mixed);
                        mat_time+=seconds()-before;
                    }
#endif
                    f=seconds();
                    const int offset=in.host?q:0;
                    Matrix<T> rhs(size,offset+probes.inputs(mirror)),obs(offset,size);
                    probes.excite(rhs,offset,mirror,b);
                    if(in.host) illuminations(mesh,b,ids,mirror,rhs,obs);
#ifdef PRISM_CUDA
                    else if(!in.tile) device.illuminate(b,ids,mirror,rhs,mesh,in.verify);
#endif
                    double g=seconds();
#ifdef PRISM_CUDA
                    if(in.tile) device.decompose(size);
                    else device.factor(sys.a,rhs,q-offset);
#else
                    solve(sys.a,rhs);
#endif
                    double h=seconds();
                    sys.a=Matrix<T>(0,0);
                    if(!direct) {
                        block.nr=block.nc=q;
                        block.data.resize(size_t(q)*q);
                    }
#ifdef PRISM_CUDA
                    if(in.tile) h+=device.project_tiled(b,ids,mirror,rhs,block,in.tile);
                    else device.project(obs,rhs,block,q);
                    if(in.checks) device.finish_codes(residual.cases.back().current);
#else
                    if(in.checks) residual.cases.back().accumulate(rhs);
                    rhs.nc=q;
                    multiply(obs,rhs,block);
#endif
                    probes.collect(rhs,offset,mirror,b);
                    if(!direct&&!pack_host) expand(b,ids,mirror,block,t);
                    double j=seconds();
                    rhs_time+=g-f; sol_time+=h-g; proj_time+=j-h;
#ifdef PRISM_CUDA
                    if(gpu_pack) {
                        device.accumulate(*angular_data,b,ids,mirror,in.reciprocal,columns);
                        packed+=seconds()-j;
                    }
#endif
                    if(pack_host) {
                        angular::pack_host(*angular_data,b,ids,mirror,in.reciprocal,block,columns);
                        packed+=seconds()-j;
                    }
                    std::cout<<"s"<<b.s<<"p"<<b.h<<" mirror "<<mirror<<" N "<<size<<" q "<<q
                             <<" rhs "<<g-f<<" solve "<<h-g<<" far "<<j-h<<std::endl;
                }
                const double check=seconds();
                if(in.m==1.) std::fill(t.data.begin(),t.data.end(),Z{});
                if(direct||pack_host) {
                    const double count=b.s==1||b.s==2 ? 2. : 1.;
                    for(const auto& z:columns) {
                        stat.power+=count*z.power;
                        stat.ext-=count*z.trace;
                        stat.recip+=count*z.gap;
                        stat.final_power+=count*z.projected;
                        stat.max_defect=std::max(stat.max_defect,std::abs(z.power+z.trace)/(1+z.power));
                        stat.final_defect=std::max(stat.final_defect,std::abs(z.projected+z.trace)/(1+z.projected));
                    }
                } else if(panel_output) {
#ifdef PRISM_CUDA
                    if(pool.disk || pool.used) throw std::logic_error("live LU factors during T output");
                    spill_peak=std::max(spill_peak,pool.disk_peak);
                    shared_peak=std::max(shared_peak,written+pool.disk_peak);
                    pool.disk_peak=0;
#endif
                    const auto path=sector_path(in,b);
                    std::ofstream out(path+".tmp",std::ios::binary);
                    out.exceptions(std::ios::failbit|std::ios::badbit);
                    out<<sector_header(in,b);
                    double io=0.;
                    sector_output.emit(b,in.reciprocal,in.m==1.,stat,[&](const Z* data,int,int count) {
                        const double begin=seconds();
                        out.write(reinterpret_cast<const char*>(data),sizeof(Z)*nq*count);
                        io+=seconds()-begin;
                    });
                    out.close();
                    std::filesystem::rename(path+".tmp",path);
#ifdef PRISM_CUDA
                    written+=std::filesystem::file_size(path);
                    shared_peak=std::max(shared_peak,written);
#endif
                    writer.active+=io;writer.waiting+=io;
                    diagnostics-=io;
                } else stat.include(b,t,in.reciprocal);
                diagnostics+=seconds()-check;
                const double packing=seconds();
                if(gpu_pack||pack_host) angular_data->accept(b);
                else if(angular_data) angular_data->add(b,t);
                packed+=seconds()-packing;
                if(!panel_output) writer.submit(b,t);
                std::cout<<"cumulative power "<<stat.power<<" ext "<<stat.ext
                         <<" reciprocal "<<std::sqrt(stat.recip/std::max(stat.power,1.e-100))
                         <<" column "<<stat.max_defect<<" t "<<seconds()-start<<std::endl;
            }
        }
    }
    t=Matrix<Z>(0,0);
    block=Matrix<T>(0,0);
    probes.save(in.path);
    if(deferred) writer.finish();
    angular::Integration integration;
    if(angular_data || deferred || economy) {
        tables.rows.clear();
#ifdef PRISM_CUDA
        device.resident=false;
        device.groups.reset();
        device.release_arrays();
        device.host_waves.reset();
#endif
    }
    double replay=0.;
    if(deferred) {
        const double begin=seconds();
        angular_data=std::make_unique<angular::Coefficients>(in.L,in.max_m,in.batch,nullptr,true,
                                                            in.reciprocal,in.angular_host);
        read_sectors(in,*angular_data);
        replay=seconds()-begin;
        packed+=replay;
    }
    const double mean_start=seconds();
    if(angular_data) integration=angular::integrate(*angular_data,in.path,in.groups,in.lu.economy,
        [&](angular::Coefficients& table){read_sectors(in,table);});
    replay+=integration.refill_s;
    packed+=integration.refill_s;
    const double mean_time=angular_data ? seconds()-mean_start-integration.refill_s : 0.;
    writer.finish();
    const double residual_start=seconds();
    const double relative_residual=residual.verify(mesh,in.L,in.checks,in.m,in.near,in.margin,in.path);
    const double residual_time=in.checks?seconds()-residual_start:0.;
    if(in.checks) std::cout<<"phase-coded FP64 residual "<<relative_residual<<" sites "
                         <<std::min(mesh.n,in.checks)<<"/"<<mesh.n<<std::endl;
    const double scale=sq(in.wave)/(2*pi);
    const double wall=seconds()-start;
    std::cout<<"raw Csca "<<scale*stat.power<<" Cext "<<scale*stat.ext<<" wall "<<wall<<std::endl;
    std::ofstream log(in.path+"/surface.json");
    log.exceptions(std::ios::failbit|std::ios::badbit);
    log<<std::setprecision(16)<<"{\n";
    auto field=[&](const char* name,auto x) {
        if(!std::isfinite(double(x))) throw std::runtime_error(std::string("nonfinite ")+name);
        log<<"  \""<<name<<"\": "<<x<<",\n";
    };
    field("ka",in.x);field("index",in.m);field("aspect",in.aspect);field("wavelength",in.wave);
    field("cavity_mu",in.cavity_mu);field("pit_depth_k",mesh.patches[1].depth);
    field("area_k2",mesh.exact_area());
    field("step",in.step);field("cap",in.cap);field("edge",in.edge);field("margin",in.margin);
    field("base",in.base);field("near",in.near);field("max_m",in.max_m);field("low_memory",int(in.low_memory));field("bits",in.fp64?64:32);field("threads",in.threads);
    field("probes",in.probe);field("block",in.one);field("order",in.L);field("reciprocity_projection",int(in.reciprocal));
    field("points",mesh.n*24);field("unknowns",mesh.n*96);field("largest_block",int(n));
    field("factor_rows",factor_rows);
#ifdef PRISM_CUDA
    field("cuda",1);field("gpu_array_bytes",device.peak);
    field("geometry_resident",int(!in.host && (resident_geometry||!in.tile)));
    field("geometry_grouped",int(grouped_geometry));
    field("lu_parts",in.blocked?2*divisions:0);
    field("lu_economy_bytes",in.lu.economy);
    field("lu_weight_cache_bytes",weights_pool.peak);
    field("lu_weight_scratch_bytes",weights_pool.disk_peak);
    field("lu_lower_savings_bytes",lower_savings);
    field("lu_weight_written_bytes",weights_pool.written);
    field("lu_weight_read_bytes",weights_pool.read);
    field("lu_deferred_average",int(deferred));
    field("lu_replay_s",replay);
    field("gpu_weights",int(in.gpu_weights));field("direct_weights",int(direct_weights));
    if(in.gpu_weights) {
        field("product_images",product.images);field("product_rows",product.rows);
        field("product_samples",product.samples);field("product_batches",product.batches);
        field("product_peak_bytes",product.peak);field("product_upload_bytes",product.upload);
        field("product_download_bytes",product.download);
        field("product_plan_s",product.plan);field("product_integrate_s",product.integrate);
        field("product_finish_s",product.finish);
    }
    field("geometry_uploads",device.uploads);field("geometry_transfer_bytes",device.transferred);
    field("schur",int(in.schur));field("max_schur_cross",largest_cross);
    field("schur_stream",int(stream_used));
    field("block_lu",int(in.blocked));field("block_staged_bytes",pool.peak);
    field("block_spill_bytes",std::max(pool.disk_peak,spill_peak));field("block_read_bytes",pool.read);
    if(panel_output)field("lu_shared_used_bytes",shared_peak+weights_pool.disk_peak);
    field("block_written_bytes",pool.written);
    if(in.blocked) lu_stats.report(field);
    field("lu_pinned_bytes",device.window.capacity*sizeof(T));
    field("lu_transfer_to_gpu_bytes",device.window.sent);
    field("lu_transfer_from_gpu_bytes",device.window.received);
    field("gpu_tile",in.tile);field("min_tile",device.smallest_tile);
    field("paired_assembly",int(in.paired));
    field("gpu_assembly",!in.host);field("mixed_assembly",int(in.mixed));field("assembly_checked",in.verify);
    if(in.verify) {
        field("assembly_check_rel",device.max_difference);
        field("wave_check_rel",device.wave_difference);
    }
#else
    field("cuda",0);
#endif
    field("initial_s",initialized);
    field("near_s",pre-initialized);field("near_bytes",near_bytes);field("assembly_s",mat_time);
    field("reduced_weights",int(reduced_weights));
    field("waves_s",rhs_time);field("solve_s",sol_time);field("projection_s",proj_time);
    field("raw_sca",scale*stat.power);field("raw_ext",scale*stat.ext);field("raw_column",stat.max_defect);
    field("raw_reciprocity",std::sqrt(stat.recip/std::max(stat.power,1.e-100)));
    field("csca",scale*stat.final_power);field("cext",scale*stat.ext);field("column_defect",stat.final_defect);
    field("save_s",writer.waiting);field("io_active_s",writer.active);
    field("diagnostics_s",diagnostics);field("keep_t",int(in.keep));
    field("lu_panel_output",int(panel_output));
    field("lu_host_bands",deferred?angular_data->band_ends.size():0);
    field("residual_sites",std::min(mesh.n,in.checks));
    if(in.checks) {
        field("residual_s",residual_time);
        field("residual_max",relative_residual);
    }
    field("gpu_pack",int(gpu_pack));
    field("host_reduced",int(pack_host));
    field("compact_angular",int(angular_data && angular_data->indices()));
    field("reciprocal_storage",int(angular_data && angular_data->indices() && in.reciprocal));
    field("host_coefficient_bytes",angular_data?sizeof(float)*angular_data->entries.size():0);
    field("angular_batch",angular_data?angular_data->layout.batch:0);
    field("azimuth_batch",integration.width);field("angular_bytes",integration.peak);
    field("angular_passes",integration.passes);
    field("pack_s",packed);field("angular_s",mean_time);
    log<<"  \"total_s\": "<<wall<<"\n}\n";
}
} // namespace prism
int main(int argc,char** argv) {
    try {
        prism::Input cfg(argc,argv);
        omp_set_num_threads(cfg.threads);
#if defined(__GNUC__) && !defined(_WIN32)
        if(openblas_set_num_threads) openblas_set_num_threads(cfg.threads);
#endif
        if(cfg.fp64) prism::run<prism::Z>(cfg);
        else prism::run<prism::C>(cfg);
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<std::endl;
        return 1;
    }
}
