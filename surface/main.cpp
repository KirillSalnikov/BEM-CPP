#include "solver.hpp"
#include "probes.hpp"
#include "angular.hpp"
#include "packing.hpp"
#include "illumination.hpp"
#include "residual.hpp"
#include <memory>
#include <future>
#ifdef PRISM_CUDA
#include "cuda.hpp"
#include "block_lu.hpp"
#include "product.hpp"
#endif
#if defined(__GNUC__) && !defined(_WIN32)
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
#endif
#include <iostream>
#include <cstdlib>
namespace prism {
struct Input {
    double x=2.,m=1.3116,aspect=1.6495721976846451,wave=.532;
    double step=1.8,edge=7.,near=7.,cap=1.;
    int base=6,margin=10,threads=1,L=0,max_m=0,one=-1,probe=0;
    int batch=0,tile=0,groups=0,checks=0;
    bool keep=true,mixed=false,paired=false,schur=false,stream=false,blocked=false,pinned=false;
    bool gpu_weights=false;
    std::string scratch;
    std::string storage="auto";
    size_t cache=0;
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
        if(!(near>=0 && std::isfinite(near))|| base<2 || margin<2 || threads<1||one>=8 ||one< -1||
           probe<0||probe>1000||(probe&&one!=-1)||L<0||L>440||edge>60||base>1000) throw std::invalid_argument("invalid integration or mode option");
        const double w=x*std::cbrt(8*pi/(3*sqrt3*aspect));
        const double r=std::hypot(w/sqrt3,.5*w*aspect);
        if(!L && r<440.) L=int(std::ceil(r+2.6*std::cbrt(r)+2));
        if(!L || L>440 || max_m<0 || max_m>L || x>500.) throw std::invalid_argument("invalid spherical order or size");
        if(!max_m) max_m=L;
        if(checks<0) throw std::invalid_argument("negative residual sample count");
        if(host && verify) throw std::invalid_argument("assembly flags conflict");
        if(host && gpu_weights) throw std::invalid_argument("GPU quadrature needs GPU assembly");
        if((schur||blocked) && (host||verify||paired || (schur&&blocked)))
            throw std::invalid_argument("choose one block algorithm with plain or mixed CUDA assembly");
        if((!scratch.empty()&&!blocked) || (scratch.empty()&&cache))
            throw std::invalid_argument("LU scratch requires block LU, a cache limit also needs a scratch directory");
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

inline void save(const Input& in, const Basis& b,Matrix<Z>& t) {
    std::string path=in.path+"/s"+std::to_string(b.s)+"p"+std::to_string(b.h)+".bin";
    std::ofstream out(path+".tmp",std::ios::binary);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out << std::setprecision(17) << "IITMPLN1 " << in.x << " " << in.m << " " << in.aspect
        << " " << b.L << " 1 1 " << b.s << " " << b.h << " " << t.nr << "\n1\n";
    out.write(reinterpret_cast<const char*>(t.raw()),t.data.size()*sizeof(Z));
    out.close();
    std::filesystem::rename(path+".tmp",path);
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
    Mesh mesh(in.x,in.aspect,in.step,in.edge,in.base,in.cap);
    if(in.gpu_weights) for(const auto& panel:mesh.patches)
        if(panel.max_u>128 || panel.v.n>512)
            throw std::invalid_argument("GPU quadrature needs <=128 x 512 nodes per patch");
    double n=mesh.n*8.;
    const size_t part=4*((mesh.n+1)/2);
    const bool reduced_weights=in.mixed&&!in.host&&!in.verify;
    const size_t factor_rows=in.blocked?part:size_t(mesh.n)*(in.schur?4:8);
    if(in.json) {
        Near tables(mesh,in.m);
        size_t peak=0,disk=0,gpu_peak=0,t_payload=0,qmax=0,stage_bytes=0;
        size_t samples=mesh.n*24,staged=0,spilled=0;
        size_t traces=in.probe ? samples*(13*8+8*in.probe*16)+16+96*in.probe : 0;
        for(int idx=0;idx<8;++idx) {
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
            if(in.keep) disk+=16*q*q+128;
            const size_t matrices=(in.host || in.verify) ? N*copies : 0;
            const size_t waves=(in.host||in.verify) ? 2*modes : 0;
            const int buffers=!in.keep&&in.m!=1. ? 0 :
                              in.keep&&!in.host&&!in.low_memory&&in.one==-1 ? 2:1;
            size_t live=sizeof(T)*modes*modes;
            if(in.schur&&!split) live+=sizeof(T)*(N/2)*(N/2+2*(modes+extra));
            if(in.blocked) {
                // Last elimination step includes upper tiles, one lower row and all right sides.
                const size_t parts=split?2:4;
                const size_t bytes=sizeof(T)*part*((parts-1)*(parts+2)/2*part+parts*(modes+extra));
                const size_t ram=in.scratch.empty()?bytes:std::min(bytes,in.cache);
                staged=std::max(staged,ram);
                spilled=std::max(spilled,bytes-ram);
                const size_t currents=std::min(ram,sizeof(T)*parts*part*(modes+extra));
                live=std::max(ram,currents+live)+(bytes>ram||in.pinned?(32ULL<<20):0);
            }
            peak=std::max(peak,buffers*16*q*q+sizeof(T)*N*(matrices+waves+extra)+live);
            if(in.gpu_build()) {
            if(in.blocked) {
                gpu_peak=std::max(gpu_peak,sizeof(T)*part*(3*part+std::min(part,size_t(in.tile)))+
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
        const size_t near=tables.estimate(in.near)/(reduced_weights?2:1);
        WaveLayout w{mesh.n,in.L,in.max_m};
        const size_t wave_input=sizeof(WaveSite)*w.n+sizeof(WaveLevel)*w.levels()+
                                 sizeof(WaveConstant)*w.pairs();
        const size_t auxiliary=near+traces+mesh.n*18*sizeof(Image)+in.threads*8*size_t(in.L+1)*(in.L+1);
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
            gpu_peak=std::max<size_t>(gpu_peak,near+(448ULL<<20));
        }
        peak+=auxiliary;
        if(in.checks) peak+=12*(2*sizeof(Z)*(8*size_t(mesh.n)+qmax)+sizeof(Mode)*qmax)+
                            in.threads*8*size_t(in.L+1)*(in.L+1);
        size_t angular_bytes=0,coefficients=0,compact=0;
        if(in.batch) {
            angular::Layout angular_plan(in.L,in.max_m,in.batch);
            const auto part=angular_plan.slice(0,in.groups?in.groups:angular_plan.V);
            angular_bytes=part.bytes();
            compact=sizeof(float)*angular_plan.compact_offsets(nullptr,in.reciprocal);
            coefficients=in.tile?compact:sizeof(float)*angular_plan.coefficients();
            peak+=coefficients;
            if(!in.gpu_build()) {
                angular_bytes+=coefficients-sizeof(float)*part.coefficients();
                peak=std::max(peak,angular_bytes+traces);
            }
            disk+=8*8*(2*in.L+1);
        }
        std::cout << std::setprecision(13)
                  << "{\"points\":"<<samples<<",\"unknowns\":"<<samples*4
                  << ",\"largest_block\":"<<mesh.n*8<<",\"near_bytes\":"<<near
                  << ",\"factor_rows\":"<<factor_rows
                  << ",\"lu_bytes\":"<<sizeof(T)*factor_rows*factor_rows
                  << ",\"block_staged_bytes\":"<<staged<<",\"block_scratch_bytes\":"<<spilled
                  << ",\"t_payload_bytes\":"<<t_payload<<",\"max_rhs\":"<<qmax
                  << ",\"wave_input_bytes\":"<<wave_input
                  << ",\"compact_bytes\":"<<compact<<",\"schur_stage_bytes\":"<<stage_bytes
                  << ",\"tiled_host_base_bytes\":"<<auxiliary+wave_input+std::min<size_t>(near,128ULL<<20)
                  << ",\"array_bytes\":"<<peak<<",\"file_bytes\":"<<disk+traces
                  << ",\"angular_bytes\":"<<angular_bytes
                  << ",\"gpu_solver_bytes_min\":"<<gpu_peak
                  << ",\"gpu_requested_bytes\":"<<gpu_peak
                  << ",\"reduced_weights\":"<<int(reduced_weights)
                  << ",\"coefficient_bytes\":"<<coefficients
                  << ",\"order\":"<<in.L<<",\"max_m\":"<<in.max_m
                  << ",\"width_k\":"<<mesh.width<<",\"height_k\":"<<mesh.h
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
    CudaSolver<T> device;
    device.paired=in.paired;
    Staging pool(in.scratch,in.cache);
    if(in.pinned) device.window.enable(Staging::chunk);
    double largest_cross=0;
    bool stream_used=false;
#endif
    const double initialized=seconds()-start;
    Near tables(mesh,in.m);
    bool resident_geometry=false,grouped_geometry=false;
#ifdef PRISM_CUDA
    // Choose panels before allocating any large workspace. The LU itself
    // stays resident. Peak sizes from --plan-json describe the requested
    // path, while surface.json records the width actually used.
    if(!in.host && !in.verify) {
        const bool small=in.one>=0 && (in.one/2==0 || in.one/2==3);
        const size_t dim=in.blocked?part:size_t(mesh.n)*(small||in.schur?4:8);
        const size_t free=device.available_bytes();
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
        const size_t geometry=tables.estimate(in.near)/(reduced_weights?2:1)+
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
        if(in.tile) std::cout<<"product weights "<<(resident_geometry?"resident":grouped_geometry?"grouped":"streamed")<<std::endl;
    }
    device.split_pairs=!in.tile;
#endif
    size_t near_bytes=0;
#ifdef PRISM_CUDA
    ProductInfo product;
    const bool direct_weights=in.gpu_weights && (!in.tile || resident_geometry);
    if(in.gpu_weights) {
        const auto count=tables.estimate(in.near)/sizeof(double);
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
    if(in.batch) angular_data=std::make_unique<angular::Coefficients>(
                 in.L,in.max_m,in.batch,gpu_accumulator,in.tile!=0,in.reciprocal);
    packed=seconds()-packed;
    double diagnostics=0.;
    Stats stat;
    Residual residual;
    BlockWriter writer(in);
    Matrix<Z> t(0,0);
    Matrix<T> block(0,0);
    Probes probes(mesh,in.probe);
    for(int sector=0;sector<4;++sector) {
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
                if(!direct&&!pack_host) {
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
                            block_project(device,tables,b,ids,mirror,rhs,block,in.mixed,in.tile,pool):
                            schur_project(device,tables,b,ids,rhs,block,in.mixed,in.tile,in.stream);
                        stream_used=stream_used||cost.streamed;
                        mat_time+=cost.assembly; rhs_time+=cost.waves;
                        sol_time+=cost.solve; proj_time+=cost.projection;
                        largest_cross=std::max(largest_cross,cost.largest_cross);
                        if(in.checks) device.finish_codes(residual.cases.back().current);
                        probes.collect(rhs,0,mirror,b);
                        const auto begin=seconds();
                        if(pack_host) angular::pack_host(*angular_data,b,ids,mirror,in.reciprocal,block,columns);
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
                } else stat.include(b,t,in.reciprocal);
                diagnostics+=seconds()-check;
                const double packing=seconds();
                if(gpu_pack||pack_host) angular_data->accept(b);
                else if(angular_data) angular_data->add(b,t);
                packed+=seconds()-packing;
                writer.submit(b,t);
                std::cout<<"cumulative power "<<stat.power<<" ext "<<stat.ext
                         <<" reciprocal "<<std::sqrt(stat.recip/std::max(stat.power,1.e-100))
                         <<" column "<<stat.max_defect<<" t "<<seconds()-start<<std::endl;
            }
        }
    }
    t=Matrix<Z>(0,0);
    block=Matrix<T>(0,0);
    probes.save(in.path);
    const double mean_start=seconds();
    int groups=0;
    size_t angular_bytes=0;
    if(angular_data) {
        tables.rows.clear();
        auto& d=angular_data->layout;
        groups=in.groups ? std::min(in.groups,d.V) : d.V;
#ifdef PRISM_CUDA
        device.resident=false;
        device.groups.reset();
        device.release_arrays();
        device.host_waves.reset();
        size_t free_bytes,total_bytes;
        checked(cudaMemGetInfo(&free_bytes,&total_bytes),"available CUDA memory");
        auto required=[&] {
            const auto part=d.slice(0,groups);
            return part.bytes()-(gpu_pack?part.coefficients()*sizeof(float):0);
        };
        while(required()+(256ULL<<20)>free_bytes) {
            if(d.batch>4) d=angular::Layout(d.L,d.M,d.batch-1);
            else if(groups>1) groups=(groups+1)/2;
            else if(d.batch>1) d=angular::Layout(d.L,d.M,d.batch-1);
            else throw std::runtime_error("insufficient GPU memory for orientation average");
        }
#endif
        const auto part=d.slice(0,groups);
        angular_bytes=part.bytes();
        if(gpu_pack || in.host) angular_bytes+=(d.coefficients()-part.coefficients())*sizeof(float);
        angular::integrate(*angular_data,in.path,groups);
    }
    const double mean_time=angular_data ? seconds()-mean_start : 0.;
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
    field("step",in.step);field("cap",in.cap);field("edge",in.edge);field("margin",in.margin);
    field("base",in.base);field("near",in.near);field("max_m",in.max_m);field("low_memory",int(in.low_memory));field("bits",in.fp64?64:32);field("threads",in.threads);
    field("probes",in.probe);field("block",in.one);field("order",in.L);field("reciprocity_projection",int(in.reciprocal));
    field("points",mesh.n*24);field("unknowns",mesh.n*96);field("largest_block",int(n));
    field("factor_rows",factor_rows);
#ifdef PRISM_CUDA
    field("cuda",1);field("gpu_array_bytes",device.peak);
    field("geometry_resident",int(!in.host && (resident_geometry||!in.tile)));
    field("geometry_grouped",int(grouped_geometry));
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
    field("block_spill_bytes",pool.disk_peak);field("block_read_bytes",pool.read);
    field("block_written_bytes",pool.written);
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
    field("azimuth_batch",groups);field("angular_bytes",angular_bytes);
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
