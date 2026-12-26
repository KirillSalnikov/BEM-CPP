// Independent Gauss contraction of an existing prism or IITMHEX calculation.
// Read a leading degree prefix in situ. A source folder is always read-only.
#include "angular.hpp"
#include "column_tag.hpp"
#include <iostream>
#include <filesystem>
#include <iomanip>
#include <omp.h>
#include <sstream>
#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif
#ifdef PRISM_CUDA
#include "cuda.hpp"
#endif

namespace prism {
#ifdef __linux__
// Parallel reads of disjoint stripes in one contiguous T panel. Neither
// the variable-length sector header nor a column needs to be page-aligned.
struct SectorReader {
    int fd=-1;
    explicit SectorReader(const std::string& path,bool enable) {
        if(enable)fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
    }
    SectorReader(const SectorReader&)=delete;
    SectorReader& operator=(const SectorReader&)=delete;
    ~SectorReader() {if(fd>=0)::close(fd);}
    void read(size_t start,Z* out,size_t bytes) const {
        const size_t span=2ULL<<20;
        const int parts=int((bytes+span-1)/span);
        auto* raw=reinterpret_cast<unsigned char*>(out);
        int failed=0;
        #pragma omp parallel for schedule(static) reduction(|:failed) if(parts>1)
        for(int p=0;p<parts;++p){
            size_t i=p*span;
            const size_t end=std::min(bytes,i+span);
            while(i<end) {
                const ssize_t len=::pread(fd,raw+i,end-i,off_t(start+i));
                if(len<0 && errno==EINTR)continue;
                if(len<=0){failed=1;break;}
                i+=size_t(len);
            }
        }
        if(failed)throw std::runtime_error("short parallel read of a T sector");
    }
};
#endif

struct Moments {
    double power=0,extinction=0,defect=0;
    void add(const Basis& b,const Z* t,int first,int columns) {
        double trace=0,norm=0,gap=0;
        const int n=b.waves.size();
        #pragma omp parallel for reduction(+:trace,norm) reduction(max:gap)
        for(int j=0;j<columns;++j) {
            const Z* col=t+size_t(n)*j;
            double q=0;
            for(int i=0;i<n;++i) q+=std::norm(col[i]);
            norm+=q;
            trace-=col[j+first].real();
            gap=std::max(gap,std::abs(q+col[j+first].real())/(1+q));
        }
        const int mult=(b.s==1||b.s==2)?2:1;
        power+=mult*norm;
        extinction+=mult*trace;
        defect=std::max(defect,gap);
        if(!std::isfinite(power) || !std::isfinite(extinction))
            throw std::invalid_argument("nonfinite T block");
    }
};

void post(int argc,char** argv) {
    if(argc<8)
        throw std::invalid_argument("usage: post source output L M batch threads groups [auto|host|device|panels [--reciprocal] [--angular-host-bytes n]]");
    bool reciprocal=false;
    size_t host_cap=0;
    for(int i=9;i<argc;++i) {
        std::string key=argv[i];
        if(key=="--reciprocal" && !reciprocal) reciprocal=true;
        else if(key=="--angular-host-bytes" && !host_cap && i+1<argc) {
            host_cap=std::stoull(argv[++i]);
            if(!host_cap || host_cap>(1ULL<<60)) throw std::invalid_argument("invalid angular host budget");
        } else throw std::invalid_argument("invalid post option");
    }
    const std::string source=argv[1],out=argv[2];
    const int L=std::stoi(argv[3]),M=std::stoi(argv[4]),batch=std::stoi(argv[5]),
              threads=std::stoi(argv[6]);
    int groups=std::stoi(argv[7]);
    const std::string mode=argc>=9?argv[8]:"auto";
    const bool panels=mode=="panels";
    if(host_cap && (mode!="host" || groups<1)) throw std::invalid_argument("host bands need compact host packing");
    if(mode!="auto" && mode!="host" && mode!="device" && !panels) throw std::invalid_argument("unknown packing mode");
    if(threads<1 || threads>1024 || groups<0) throw std::invalid_argument("invalid thread or group count");
    if(std::filesystem::equivalent(source,out))
        throw std::invalid_argument("output must be separate from the source");
    omp_set_num_threads(threads);
    const double start=omp_get_wtime();
    float* dest=nullptr;
    size_t input_bytes=0,parallel_bytes=0;
#ifdef PRISM_CUDA
    HostWindow<Z> pinned;
    DeviceBuffer<float> packed_table;
    DeviceBuffer<Mode> gpu_modes;
    DeviceBuffer<Z> upload;
    if(mode!="host") {
        const angular::Layout whole(L,M,batch);
        const size_t coeff=sizeof(float)*whole.coefficients();
        const auto part=whole.slice(0,groups?groups:whole.V);
        size_t rows=0,free_mem,total_mem;
        for(int s=0;s<4;++s) rows=std::max(rows,Basis(L,s,0).waves.size());
        checked(cudaMemGetInfo(&free_mem,&total_mem),"postprocessor CUDA memory");
        const size_t scratch=part.bytes()-sizeof(float)*part.coefficients();
        const size_t input=panels?std::min<size_t>(rows*rows,(32ULL<<20)/sizeof(Z)):rows*rows;
        const size_t block=sizeof(Z)*input+rows*sizeof(Mode);
        if(coeff+std::max(scratch,block)+(384ULL<<20)<=free_mem) {
            packed_table.reserve(whole.coefficients());
            dest=packed_table.ptr;
            checked(cudaMemset(dest,0,coeff),"initialize resident angular table");
            gpu_modes.reserve(rows);
            upload.reserve(input);
            if(panels) pinned.enable(input*sizeof(Z));
        } else if(mode=="device" || panels) throw std::runtime_error("insufficient free VRAM for resident angular table");
    }
#else
    if(mode=="device" || panels) throw std::invalid_argument("device packing requires CUDA");
#endif
    angular::Coefficients table(L,M,batch,dest,groups!=0,reciprocal,host_cap);
    double read_s=0.;
    Moments stats;
    std::string identity;
    bool first_band=true;
    auto read_band=[&](angular::Coefficients& table) {
        for(int s=0;s<4;++s) for(int h=0;h<2;++h) {
            const double before=omp_get_wtime();
            std::string path=source+"/s"+std::to_string(s)+"p"+std::to_string(h)+".bin";
            std::ifstream in(path,std::ios::binary);
            in.exceptions(std::ios::failbit|std::ios::badbit);
            std::string line,magic,x,m,aspect;
            std::getline(in,line);
            std::istringstream parser(line);
            int l,nr,nt,sector,parity_z,n;
            if(!(parser>>magic>>x>>m>>aspect>>l>>nr>>nt>>sector>>parity_z>>n) ||
               l<L || l>native_max_degree || sector!=s || parity_z!=h || n!=int(Basis(l,s,h).waves.size()))
                throw std::invalid_argument("unexpected native T block "+path);
            column_cavity(magic);
            std::string tag=magic+" "+x+" "+m+" "+aspect+" "+std::to_string(l)+" "+
                            std::to_string(nr)+" "+std::to_string(nt);
            if(!identity.empty() && identity!=tag) throw std::invalid_argument("inconsistent block headers");
            identity=tag;
            std::getline(in,line);
            if(std::stoi(line)!=nr || std::filesystem::file_size(path)!=
                 size_t(in.tellg())+sizeof(Z)*n*n)
                throw std::invalid_argument("unfinished T block "+path);
            Basis b(L,s,h);
            int k=b.waves.size();
            read_s+=omp_get_wtime()-before;
            int step=k;
            Z* buffer=nullptr;
            // The compact host table is accumulated a few columns at a time.
            // No resident full complex T block is needed during this pass.
            if(table.indices())step=std::min<size_t>(k,(32ULL<<20)/(sizeof(Z)*k));
            table.accept(b);
#ifdef PRISM_CUDA
            if(dest) {
                gpu_modes.put(b.waves.data(),size_t(k));
                if(panels) {
                    step=int(std::min<size_t>(k,pinned.size()/k));
                    buffer=pinned.data();
                }
            }
#endif
            if(step<1) throw std::runtime_error("empty input panel");
            const double allocated=omp_get_wtime();
            Matrix<Z> t(k,buffer?0:step);
            if(!buffer) buffer=t.raw();
            input_bytes=std::max(input_bytes,sizeof(Z)*step*k);
#ifdef __linux__
            const auto data_start=size_t(in.tellg());
            SectorReader reader(path,n==k && threads>1 && sizeof(Z)*step*k>=(4ULL<<20));
#endif
            read_s+=omp_get_wtime()-allocated;
            for(int first=0;first<k;first+=step) {
                const int count=std::min(step,k-first);
                const double reading=omp_get_wtime();
                // Degrees grow monotonically in both indices. No repacked T on disk.
                const size_t bytes=size_t(k)*count*sizeof(Z);
#ifdef __linux__
                if(reader.fd>=0){
                    reader.read(data_start+size_t(first)*k*sizeof(Z),buffer,bytes);
                    parallel_bytes+=bytes;
                } else
#endif
                if(n==k) in.read(reinterpret_cast<char*>(buffer),bytes);
                else for(int j=0;j<count;++j) {
                    in.read(reinterpret_cast<char*>(buffer+size_t(j)*k),k*sizeof(Z));
                    if(first+j+1<k) in.seekg((n-k)*sizeof(Z),std::ios::cur);
                }
                read_s+=omp_get_wtime()-reading;
                if(M<L) {
                    #pragma omp parallel for
                    for(int j=0;j<count;++j) {
                        Z* col=buffer+size_t(k)*j;
                        if(std::abs(b.waves[first+j].m)>M) std::fill_n(col,k,Z{});
                        else for(int i=0;i<k;++i) if(std::abs(b.waves[i].m)>M) col[i]={};
                    }
                }
                if(first_band) stats.add(b,buffer,first,count);
#ifdef PRISM_CUDA
                if(dest) {
                    upload.put(buffer,size_t(k)*count);
                    angular::launch_full_block(dest,table.layout,gpu_modes.ptr,s==1||s==2,k,
                                               reinterpret_cast<const ComplexPair<double>*>(upload.ptr),first,count);
                    checked(cudaGetLastError(),"pack full angular block");
                    continue;
                }
#endif
                table.add_columns(b,buffer,first,count);
            }
        }
    };
    read_band(table);
    first_band=false;
#ifdef PRISM_CUDA
    upload.release();gpu_modes.release();
#endif
    const double packed=omp_get_wtime();
    auto& d=table.layout;
    const auto integration=angular::integrate(table,out,groups,0,read_band);
    const double stop=omp_get_wtime();
    std::ofstream info(out+"/post.json");
    info.exceptions(std::ios::failbit|std::ios::badbit);
    info<<std::setprecision(17)<<"{\n";
    auto field=[&](const char* key,auto value) {info<<"  \""<<key<<"\": "<<value<<",\n";};
    field("power",stats.power);field("extinction",stats.extinction);field("column_defect",stats.defect);
    field("gpu_pack",int(dest!=nullptr));field("read_s",read_s);
    field("compact_angular",int(table.indices()!=nullptr));
    field("reciprocal_storage",int(table.indices() && reciprocal));
    field("parallel_read_bytes",parallel_bytes);
    field("host_coefficient_bytes",sizeof(float)*table.entries.size());
    field("host_bands",table.band_ends.size());
    field("panel_pack",int(panels));field("input_buffer_bytes",input_bytes);
    field("angular_batch",d.batch);field("azimuth_batch",integration.width);
    field("angular_passes",integration.passes);field("angular_bytes",integration.peak);
    field("pack_s",packed-start+integration.refill_s);
    info<<"  \"angular_s\": "<<stop-packed-integration.refill_s<<"\n}\n";
    std::cout<<"pack "<<packed-start+integration.refill_s<<" angular "<<stop-packed-integration.refill_s<<std::endl;
}
} // namespace prism

int main(int argc,char** argv) {
    try {prism::post(argc,argv);}
    catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
