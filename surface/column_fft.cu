// Fixed incidence on the native D6h grid. No dense Fourier-sector matrix.
// Positions, quadrature and incidents are identical to the direct solver.
#include "../experiments/pfft/native.hpp"
#include "cuda.hpp"
#include "product.hpp"
#include "probes.hpp"
#include "column_check.hpp"
#include "../facets/directions.hpp"
#include <numeric>
#include <limits>
#include <cstdlib>
#include <climits>
#include <exception>
#include <future>
#include <cuda_fp16.h>

namespace prism::facets::mfree {
#include "../facets/matvec.cuh"
#include "../facets/gmres.cuh"

// A probe stores A,B in the reflected frame. Use a right-handed frame A,s_z B
// here. For Q=R_g diag(s_x,1,s_z), a polar J and an axial K transform as
// diag(s_x,s_z,s_z,s_x). The incoming direction itself need not be symmetric.
struct Orbit {
    int size;
    PRISM_HD int operator()(int q,int j)const {
        const int r=j/size;
        const int angle=(q/2+(q%2?6-(r/2)%6:(r/2)%6))%6;
        return j%size+size*(2*angle+((q^r)&1)+12*((q>=12)!=(r>=12)));
    }
};

struct FaceRow {
    DeviceImage image;
    int offset,count;
    float sign;
};
struct Smooth {
    int point;
    float kernel[12];
};
struct Shape {
    int n,nsrc;
    const int* offsets;
    const FaceRow* panels;
    const int* source;
    const float* real;
    const int* small;
    const Smooth* imag;
};

// Subtract only the real point rule. The imaginary Green tensor is smooth
// and is applied by the same nodal convolution everywhere. Within half a
// radian we omit the raw singular pair and add the smooth Taylor value below.
template<bool planar>
__global__ void difference(const FaceRow* panels,const DeviceSite* point,
                          const int* source,int n,double index,float* weights) {
    const auto& face=panels[blockIdx.x];
    const auto& a=face.image;
    if((a.stride==3)!=planar)return;
    for(int k=threadIdx.x;k<face.count;k+=blockDim.x) {
        const int j=source[face.offset+k];
        const auto& p=point[j%n];
        const int g=j/n;
        const V d{a.pos.x-(g%2?-p.r.x:p.r.x),a.pos.y-(p.cap?p.v:(g>=12?-p.r.z:p.r.z)),a.pos.z};
        if(d.norm2()<.25)continue;
        constexpr int nf=planar?3:12;
        double v[nf];
        kernel<false,planar>(v,index,a.axes,d,p.area);
        float* w=weights+a.off+size_t(k)*nf;
        #pragma unroll
        for(int h=0;h<nf;h++)w[h]=float(double(w[h])-v[h]);
    }
}

// Pay for the true product quadrature only once. Apply its difference
// from the point rule in all 24 orbit images to BOTH polarizations.
__global__ void add_native(Shape s,Layout g,const F* in,F* out) {
    const int i=blockDim.y*blockIdx.x+threadIdx.y,lane=threadIdx.x;
    if(i>=g.nodes)return;
    const int q=i/s.n,row=i%s.n;
    const float sx=q%2?-1.f:1.f,sz=q>=12?-1.f:1.f;
    F acc[2][4]{};
    for(int h=s.offsets?s.offsets[row]:0,last=s.offsets?s.offsets[row+1]:0;h<last;h++) {
        const auto& face=s.panels[h];
        const auto& a=face.image;
        const bool flat=a.stride==3;
        const int* col=s.source+q*s.nsrc+face.offset;
        for(int k=lane;k<face.count;k+=32) {
            const float* w=s.real+a.off+size_t(k)*a.stride;
            const int j=col[k];
            #pragma unroll
            for(int u=0;u<2;++u) {
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const int t=2*u+v;
                    const float c=flat?0.f:w[t],cc=flat?0.f:w[t+4];
                    const float b=flat?(float(a.axes.a[u])*w[v]+float(a.axes.b[u])*w[1+v]):w[t+8];
                    const float je=v?sz*face.sign:sx,ke=v?sx*face.sign:sz;
                    #pragma unroll
                    for(int pol=0;pol<2;++pol) {
                        const F* src=in+4*(j+pol*g.nodes);
                        const F e=src[v]*je,m=src[2+v]*ke;
                        acc[pol][u]=acc[pol][u]-e*c-m.times_i()*b;
                        acc[pol][u+2]=acc[pol][u+2]-m*cc+e.times_i()*b;
                    }
                }
            }
        }
    }
    for(int k=s.small[row]+lane;k<s.small[row+1];k+=32) {
        const auto& a=s.imag[k];
        const int j=Orbit{s.n}(q,a.point);
        #pragma unroll
        for(int u=0;u<2;u++)for(int v=0;v<2;v++) {
            const int t=2*u+v;
            const float c=a.kernel[t],cc=a.kernel[t+4],b=a.kernel[t+8];
            #pragma unroll
            for(int pol=0;pol<2;pol++) {
                const F* src=in+4*(j+pol*g.nodes);
                const F e=src[v]*(v?sz:sx),m=src[v+2]*(v?sx:sz);
                acc[pol][u]=acc[pol][u]-e.times_i()*c+m*b;
                acc[pol][u+2]=acc[pol][u+2]-m.times_i()*cc-e*b;
            }
        }
    }
    #pragma unroll
    for(int pol=0;pol<2;pol++)for(int k=0;k<4;k++) {
        F y=sum(acc[pol][k]);
        if(lane==0) {
            const int a=4*(i+pol*g.nodes)+k;
            y=out[a]+y*((k==1||k==2)?sz:sx);
            out[a]=in[a]+(k>=2?g.mat.scale*y:y);
        }
    }
}

#include "column_blocks.cuh"
#include "column_product.cuh"
#include "column_coarse.cuh"
#include "column_direct.cuh"
struct NativeColumn {
    std::unique_ptr<RightInverse> pre;
    std::unique_ptr<PanelProduct> product;
    Layout view{};
    Shape shape{};
    DeviceBuffer<float> weights;
    DeviceBuffer<int> rows,cols,small,owner,images;
    DeviceBuffer<FaceRow> panels;
    DeviceBuffer<Smooth> imag;
    DeviceBuffer<Plane> planes;
    DeviceBuffer<PointData> sites;
    DeviceBuffer<Range> intervals;
    DeviceBuffer<float4> currents;
    DeviceBuffer<Correction> pairs;
    DeviceBuffer<NativeGrid::Offset> offsets;
    std::unique_ptr<DeviceFFT> fft;
    cublasHandle_t blas;
    bool orbit_enabled=false;
    int orbit_checks=0,stable_qr=0,step_changes=0;
    bool restart_guess=false,solving_defect=false;
    KrylovStats stats;
    bool use_fft;
    int batch;
    float cutoff;
    double near_s=0.,grid_s=0.,direct_s=0.,local_s=0.,spectrum_s=0.;
    size_t bytes=0;
    NativeColumn(const Mesh& mesh,const std::vector<Point>& points,double m,double reach,
                 int margin,Handles& ctx,const KrylovOptions& opts,double spacing,int block,int pairing,int grouped,int span,float blend,
                 float radius_fft,int width_fft,double band_fft,bool sectors,bool mixed,bool fast,int batch_fft):
        blas(ctx.blas),use_fft(spacing>0.),batch(batch_fft),cutoff(radius_fft) {
        const double start=seconds();
        const int n=mesh.n,np=24*n;
        Near near(mesh,m);
        const size_t count=near.estimate(reach)/sizeof(double);
        const bool right=block!=0||span>0;
        const int keep=opts.recycle;
        const int capacity=opts.restart+1+3*keep+int(keep || opts.check_period>1);
        const size_t field=size_t(np)*8*sizeof(float2);
        // Includes fallback to global GMRES on rank loss. Both solvers
        // release their bases before the next stage is entered.
        size_t gmres=field*(opts.restart+3+int(right)+3*keep+int(keep>0)+
                        int(right && opts.check_period>1))+(opts.restart+keep)*sizeof(float2);
        if(sectors) {
            if(size_t(capacity)*32*n>size_t(INT_MAX))
                throw std::runtime_error("sector basis stride exceeds the 32-bit limit");
            const size_t aux=sizeof(float2)*(size_t(96)*capacity*33+
                        size_t(64)*keep*(2*(opts.restart+keep)+1))+24*24*sizeof(float);
            gmres=std::max(gmres,field*(capacity+4+int(right))+aux);
        }
        size_t free,total;
        checked(cudaMemGetInfo(&free,&total),"query native GMRES memory");
        constexpr size_t reserve=256ULL<<20;
        const size_t cap=std::min(opts.budget,free>reserve?free-reserve:0);
        if(count*sizeof(float)+gmres>=cap)throw std::runtime_error("insufficient memory for the native grid");
        // The CPU spectrum is prepared concurrently. No Krylov vectors
        // live during quadrature, preconditioner setup or panel packing.
        // Reserve them only when the final persistent arrays are known.
        const size_t live_panel=grouped>=3 ? count*sizeof(float)*2/3 : count*sizeof(float);
        weights.reserve(count);
        const int threads=omp_get_max_threads();
        const int parallel=use_fft && threads>=4 && np>=24000 ? std::min(threads/2,8) : 0;
        std::future<NativeGrid::Upload> grid;
        if(use_fft) {
            grid=std::async(parallel?std::launch::async:std::launch::deferred,
                            [&,this]() {
                const double t=seconds();
                auto upload=NativeGrid::prepare(points,m,spacing,cap-live_panel-gmres,
                                         cutoff,width_fft,band_fft,parallel?parallel:threads,fast,batch);
                spectrum_s=seconds()-t;
                return upload;
            });
        }
        omp_set_num_threads(threads-parallel);
        auto work=device_product(near,reach,margin,true,ctx.blas,weights.ptr,0,-1,mixed);
        omp_set_num_threads(threads);
        std::cerr<<"quadrature plan "<<work.plan<<" s, integrate "<<work.integrate
                 <<" s, finish "<<work.finish<<" s\n";
        PackedGeometry geom(near,0,-1,true);
        if(geom.entries!=count)throw std::logic_error("inconsistent product quadrature size");
        std::vector<int> order{0},index(size_t(24)*np,-1);
        std::vector<FaceRow> faces;
        const int wall=mesh.patches[0].full,pit=mesh.patches[1].full;
        auto shift=[&](int side,int type){return side*(wall+2*pit)+(type?wall+(type-1)*pit:0);};
        for(int j=0;j<np;++j) {
            const int r=j/n;
            const auto& p=geom.points[j%n];
            const int type=p.cap?(r>=12?2:1):0;
            const int pos=shift(r/2%6,type)+p.id[2*(r%2)+(r>=12)];
            if(pos>=np || index[pos]!=-1)throw std::logic_error("invalid panel order");
            for(int q=0;q<24;q++)index[q*np+pos]=Orbit{n}(q,j);
        }
        for(int i=0;i<n;++i) {
            for(int a=0;a<18;++a) {
                const auto& f=geom.images[i*18+a];
                if(f.stride)faces.push_back({f,shift(a/3,a%3),a%3?pit:wall,a%3==2?-1.f:1.f});
            }
            order.push_back(int(faces.size()));
        }
        cols.put(index.data(),index.size());rows.put(order.data(),order.size());
        panels.put(faces.data(),faces.size());
        size_t setup_peak=0,pre_bytes=0;
        {
            DeviceBuffer<DeviceSite> x;
            x.put(geom.points.data(),geom.points.size());
            const size_t packed=count*sizeof(float)+geom.points.size()*sizeof(DeviceSite)
               +faces.size()*sizeof(FaceRow)+(index.size()+order.size())*sizeof(int);
            if(packed>=cap)throw std::runtime_error("insufficient memory for the panel maps");
            if(block!=0 || span>0) {
                pre=std::make_unique<RightInverse>();
                pre->size=size_t(np)*8*sizeof(float2);
            }
            if(block<0) {
                pre->face=std::make_unique<FaceSolve>(mesh,m,x.ptr,geom.images,weights.ptr,ctx,
                      cap-packed);
                setup_peak=packed+pre->face->peak;
                pre_bytes=pre->face->bytes;
            }
            if(block>0) {
                pre->local=std::make_unique<BlockSolve>(mesh,m,x.ptr,geom.images,weights.ptr,ctx.blas,
                     block,pairing,cap-packed);
                setup_peak=packed+pre->local->peak;
                pre_bytes=pre->local->bytes;
            }
            if(span>0) {
                pre->global=std::make_unique<CoarseSolve>(mesh,m,x.ptr,geom.images,weights.ptr,ctx,
                     span,blend,cap-packed-pre_bytes);
                setup_peak=std::max(setup_peak,packed+pre_bytes+pre->global->peak);
                pre_bytes+=pre->global->bytes;
            }
            difference<true><<<faces.size(),256>>>(panels.ptr,x.ptr,cols.ptr,n,m,weights.ptr);
            difference<false><<<faces.size(),256>>>(panels.ptr,x.ptr,cols.ptr,n,m,weights.ptr);
            checked(cudaDeviceSynchronize(),"regularize real product quadrature");
        }
        std::vector<Plane> frame(np);
        std::vector<PointData> data(np);
        std::vector<int> map(np);
        double radius=1.;
        for(int j=0;j<np;j++) {
            const auto& p=points[j];
            const V a=p.f.a,b=p.f.b;
            frame[j]={{float(a.x),float(a.y),float(a.z)},{float(b.x),float(b.y),float(b.z)}};
            data[j]={p.r.x,p.r.y,p.r.z,float(p.area/(4*pi)),0,1};
            radius=std::max(radius,std::sqrt(p.r.norm2()));
            map[j]=(j/n)*np+j%n;
        }
        sites.put(data.data(),np);planes.put(frame.data(),np);
        Range skip{np,np,0};
        intervals.put(&skip,1);
        currents.reserve(size_t(np)*8);
        const double step=std::exp2(std::ceil(std::log2(radius/2046.)));
        view={np,sites.ptr,planes.ptr,intervals.ptr,nullptr,currents.ptr,
            {{float(m),0},{float(m*m),0},{float(2/(1+m*m)),0},m,float(m-float(m)),float(step)}};
        std::vector<std::vector<Smooth>> smooth(n);
        std::vector<std::vector<Correction>> links(n);
        #pragma omp parallel for schedule(dynamic,8)
        for(int i=0;i<n;i++) {
            const auto& p=points[i];
            for(int j=0;j<np;j++) {
                const auto& src=points[j];
                const V d=p.r-src.r;
                const double r=d.norm2();
                if(r<.25) {
                    Smooth item{j,{}};
                    double t[12];
                    kernel<true>(t,m,Orientation(p.f,src.f),src.f.local(d),src.area);
                    for(int h=0;h<12;h++)item.kernel[h]=float(t[h]);
                    smooth[i].push_back(item);
                } else if(use_fft && r<sq(cutoff))links[i].push_back({j});
            }
        }
        std::vector<int> offsets_i{0};
        std::vector<Smooth> short_range;
        std::vector<NativeGrid::Offset> prefix{0};
        std::vector<Correction> local;
        for(int i=0;i<n;i++) {
            short_range.insert(short_range.end(),smooth[i].begin(),smooth[i].end());
            offsets_i.push_back(int(short_range.size()));
            local.insert(local.end(),links[i].begin(),links[i].end());
            prefix.push_back(local.size());
        }
        small.put(offsets_i.data(),offsets_i.size());
        imag.put(short_range.data(),short_range.size());
        shape={n,np,rows.ptr,panels.ptr,cols.ptr,weights.ptr,small.ptr,imag.ptr};
        stats.storage=weights.capacity*sizeof(float);
        bytes=pre_bytes+stats.storage+(rows.capacity+cols.capacity+small.capacity)*sizeof(int)+
            panels.capacity*sizeof(FaceRow)+imag.capacity*sizeof(Smooth)+
            np*(sizeof(Plane)+sizeof(PointData)+8*sizeof(float4))+sizeof(Range);
        if(bytes+gmres>=cap)throw std::runtime_error("insufficient memory for local quadrature");
        size_t peak=bytes;
        if(grouped) {
            product=std::make_unique<PanelProduct>(faces,order,shape,ctx.blas,grouped,cap-bytes);
            peak+=product->bytes;
            bytes+=product->bytes;
            bytes-=stats.storage;
            weights.release();
            shape.real=nullptr;
            shape.offsets=nullptr;
            if(product->compressed()) {
                if(bytes+gmres>=cap)throw std::runtime_error("no room for compact panel corrections");
                const size_t before=product->bytes;
                product->compress(cap-bytes-gmres);
                bytes+=product->bytes-before;
            }
        }
        near_s=seconds()-start;
        if(use_fft) {
            for(int q=0;q<24;q++)for(int j=0;j<np;j++)index[q*np+j]=Orbit{n}(q,j);
            images.put(index.data(),index.size());
            owner.put(map.data(),np);
            offsets.put(prefix.data(),prefix.size());
            if(!local.empty())pairs.put(local.data(),local.size());
            bytes+=(images.capacity+owner.capacity)*sizeof(int)+
                   offsets.capacity*sizeof(NativeGrid::Offset)+pairs.capacity*sizeof(Correction);
            if(bytes+gmres>=cap)throw std::runtime_error("no room for native pFFT grid");
            fft=grid.get()(cap-bytes-gmres);
            stats.fft_bytes=fft->bytes();
            stats.fft_pairs=local.size();
            bytes+=stats.fft_bytes;
        }
        stats.peak=std::max({bytes+gmres,peak,stats.storage+work.peak,setup_peak});
        if(stats.peak>cap)throw std::runtime_error("GMRES arrays exceed budget");
        grid_s=seconds()-start-near_s;
        stats.assembly=seconds()-start;
        std::cerr<<"native grid "<<np<<" nodes, near "<<near_s<<" s, FFT "<<grid_s
                 <<" s, GPU "<<stats.peak/1073741824.<<" GiB\n";
    }

    void apply(const float2* x,float2* y,bool exact=false,bool intermediate=false) {
        const double tic=seconds();
        const int n=view.nodes;
        auto a=reinterpret_cast<const F*>(x);
        auto b=reinterpret_cast<F*>(y);
        expand_currents<<<(n+127)/128,128>>>(view,a);
        if(use_fft && !exact) {
            auto field=static_cast<F*>(fft->device_fields());
            // Only the FFT workspace is reused. Both physical fields and
            // all Krylov columns remain available in the same outer step.
            for(int p=0;p<2;p+=batch) {
                const int pol=batch==1?p:-1;
                pack_fft<<<(n+127)/128,128>>>(view,field,pol);
                fft->convolve();
                unpack_fft<<<(n+127)/128,128>>>(view,field,b,pol);
            }
            distant_field<true,true,false,NativeGrid::Offset,true,true><<<(n+3)/4,dim3(32,4)>>>(
                view,b,0,offsets.ptr,pairs.ptr,images.ptr,owner.ptr,nullptr,cutoff);
            ++stats.fft_applications;
        } else if(intermediate && orbit_enabled && fft && orbit_product(view,a,b,*fft,blas)) {
            ++orbit_checks;
        } else {
            const int tile=std::max(8,int(std::min<size_t>(n+7,(size_t(1)<<32)/n)) & ~7);
            for(int first=0;first<n;first+=tile)
                distant_field<true,false,false,int,false,true><<<(std::min(n-first,tile)+7)/8,dim3(32,8)>>>(view,b,first);
        }
        checked(cudaDeviceSynchronize(),"native distant field");
        const double mid=seconds();
        if(product)product->apply(shape,a,b,exact||!use_fft);
        add_native<<<(n+3)/4,dim3(32,4)>>>(shape,view,a,b);
        checked(cudaDeviceSynchronize(),"native near terms");
        const double end=seconds();
        if(exact || !use_fft)direct_s+=end-tic;
        local_s+=end-mid;
        stats.apply+=end-tic;
        ++stats.applications;
    }
};
#include "column_sector.cuh"
} // namespace prism::facets::mfree

namespace prism {
// A rank loss may occur for axial incidence, or for a defect with no
// power in a given representation. The joint solver sees the same RHS
// and can keep the iterate, but it needs a different recycling basis.
static bool solve_trace(facets::mfree::NativeColumn& op,Matrix<C>& trace,
                        facets::KrylovOptions opts,bool sectors) {
    std::vector<C> last;
    if(sectors) {
        try {
            facets::mfree::sectors(op,op.blas,trace.raw(),opts);
            return true;
        } catch(facets::mfree::RankLoss& loss) {
            std::cerr<<"incomplete sector rank, switching to joint GMRES\n";
            last=std::move(loss.last);
            opts.recycle=0;
            opts.check_period=1;
        }
    }
    auto* guess=last.empty()?nullptr:last.data();
    op.restart_guess=guess!=nullptr;
    if(op.pre)facets::mfree::solve(op,op.blas,trace.raw(),opts,op.pre.get(),guess);
    else facets::mfree::solve(op,op.blas,trace.raw(),opts,static_cast<void*>(nullptr),guess);
    return false;
}

static void run(int argc,char** argv) {
    if(argc<31 || argc>34)throw std::invalid_argument(
        "column_fft ka index aspect wave step edge reach margin mu threads restart limit rtol "
        "spacing gpu_bytes checks dir block-size pairing recycle check-period panels "
        "aggregate blend cutoff width band sectors mixed fused [batch [check-kernel [refine]]]");
    const double ka=std::stod(argv[1]),m=std::stod(argv[2]),aspect=std::stod(argv[3]),
        wave=std::stod(argv[4]),step=std::stod(argv[5]),edge=std::stod(argv[6]),
        reach=std::stod(argv[7]),mu=std::stod(argv[9]),spacing=std::stod(argv[14]);
    const int margin=std::stoi(argv[8]),threads=std::stoi(argv[10]),checks=std::stoi(argv[16]);
    const std::string path=argv[17];
    const int block=std::stoi(argv[18]),pairing=std::stoi(argv[19]);
    const int grouped=std::stoi(argv[22]);
    const int batch=argc>=32?std::stoi(argv[31]):2;
    const int kernel=argc>=33?std::stoi(argv[32]):0;
    const bool refine=argc>=34 && std::stoi(argv[33])!=0;
    if(kernel<0 || kernel>2)throw std::invalid_argument("invalid direct check kernel");
    if(batch!=1 && batch!=2)throw std::invalid_argument("invalid pFFT batch size");
    const bool mixed=std::stoi(argv[29]),sectors=std::stoi(argv[28]),fast=std::stoi(argv[30]);
    const float cutoff=std::stof(argv[25]);
    const int width=std::stoi(argv[26]);
    const double band=std::stod(argv[27]);
    if(!(cutoff>=8 && cutoff<=80 && width>=4 && width<=24 && !(width%2) && band>0. && band<pi))
        throw std::invalid_argument("invalid convolution window");
    const int span=std::stoi(argv[23]);
    const float blend=std::stof(argv[24]);
    if(span<0 || span>256 || !(blend>0.f && blend<=1.f) || grouped<0 || grouped>4 || block< -1 || block>1024 || pairing<0 || pairing>2)throw std::invalid_argument("invalid patch size or pairing");
    if(grouped>=3 && !spacing)throw std::invalid_argument("compact corrections require pFFT");
    facets::KrylovOptions opts;
    opts.restart=std::stoi(argv[11]);opts.limit=std::stoi(argv[12]);
    opts.recycle=std::stoi(argv[20]);opts.check_period=std::stoi(argv[21]);
    if(opts.recycle<0||opts.recycle>(sectors?opts.restart:opts.restart/2)||
       opts.check_period<1 || opts.check_period>32)
        throw std::invalid_argument("invalid GMRES restart policy");
    if(!sectors && opts.recycle && opts.check_period>1)
        throw std::invalid_argument("joint GMRES history requires verified residuals");
    opts.tolerance=std::stod(argv[13]);opts.budget=std::stoull(argv[15]);
    if(!(ka>0. && ka<500 && m>0. && m<=3. && wave>0. && aspect>0. && step>0. &&
         edge>=1. && edge<=60. && reach>=.51 && margin>=2 && margin<=300 &&
         threads>=1 && threads<=1024 && checks>=0 && opts.restart>=1 && opts.restart<=1024 &&
         opts.limit>0 && opts.limit<1000000 && opts.tolerance>0. && opts.tolerance<1. &&
         spacing>=0. && spacing<4.))
        throw std::invalid_argument("invalid native GMRES parameters");
    omp_set_num_threads(threads);
    const double start=seconds();
    Mesh mesh(ka,aspect,step,edge,6,1.,mu);
    for(const auto& p:mesh.patches)check_product_size(p);
    directions::Grid grid(path+"/directions");
    if(!grid.single()||!grid.explicit_beams)throw std::invalid_argument("one fixed wave required");
    Probes probe(mesh,1,false,true);
    const auto& beam=grid.rays.front();
    probe.rays[0]={beam.d,beam.a};probe.rays[1]={beam.d,beam.b};
    const int n=mesh.n*24;
    std::vector<facets::Point> points(n);
    std::vector<directions::Position> pos(n);
    Matrix<C> trace(4*n,2);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++) {
        const auto& r=probe.cloud[i];
        const V a=r.a,b=r.b*(i>=n/2?-1.:1.);
        pos[i]={r.r,a,b,r.weight};
        points[i]={r.r,r.weight,{a,b,r.n}};
        const Z phase=std::polar(1.,beam.d.dot(r.r));
        for(int p=0;p<2;++p) {
            const V e=probe.rays[p].e,h=beam.d.cross(e);
            trace(4*i,p)=C(-b.dot(h)*phase);
            trace(4*i+1,p)=C(a.dot(h)*phase);
            trace(4*i+2,p)=C(b.dot(e)*phase);
            trace(4*i+3,p)=C(-a.dot(e)*phase);
        }
    }
    Handles ctx;
    bool sector_result=false;
    int fused_axes=0,orbit_checks=0,stable_qr=0,step_changes=0;
    bool restart_guess=false;
    double initial,local_s,direct_s,near_s,grid_s,spectrum_s,setup_s=0.,pre_s=0.;
    facets::KrylovStats stats,correction;
    Matrix<Z> combined(4*n,2);
    double defect_s=0.,defect_norm=0.,correction_s=0.;
    constexpr double correction_tol=.002;
    {
        facets::mfree::NativeColumn op(mesh,points,m,reach,margin,ctx,opts,spacing,block,pairing,
                                      grouped,span,blend,cutoff,width,band,sectors,mixed,fast,batch);
        if(op.fft)fused_axes=op.fft->fused_axes();
        op.orbit_enabled=kernel==2 || (kernel==0 && n>=24576);
        initial=seconds()-start;

        sector_result=solve_trace(op,trace,opts,sectors);
        if(op.pre) {
            setup_s=op.pre->setup();pre_s=op.pre->elapsed();
        }
        orbit_checks=op.orbit_checks;
        stable_qr=op.stable_qr;step_changes=op.step_changes;restart_guess=op.restart_guess;
        stats=op.stats;local_s=op.local_s;direct_s=op.direct_s;near_s=op.near_s;grid_s=op.grid_s;spectrum_s=op.spectrum_s;
        std::copy(trace.data.begin(),trace.data.end(),combined.data.begin());
        if(refine) {
            // Form the unscaled defect on every physical row, independently
            // of the pFFT and product weights. Both solvers scale their RHS.
            const double t=seconds();
            Matrix<Z> defect(4*n,2);
            defect_norm=check_column(probe,combined,mesh,m,reach,margin,mesh.n,"",&defect);
            defect_s=seconds()-t;
            std::cerr<<"FP64 defect at all "<<n<<" sites "<<defect_norm<<" in "<<defect_s<<" s\n";
            if(defect_norm>0.) {
                const double tick=seconds();
                // Normalise very small defects by an exact power of two.
                // In particular the Gram matrices no longer scale with
                // the square of the accuracy of the first solve.
                const double factor=std::ldexp(1.,std::clamp(-std::ilogb(defect_norm),-120,120));
                for(size_t h=0;h<trace.data.size();h++)trace.data[h]=C(defect.data[h]*factor);
                op.stats=facets::KrylovStats{};
                op.solving_defect=true;
                opts.tolerance=correction_tol;
                opts.check_period=1;
                solve_trace(op,trace,opts,sector_result);
                correction=op.stats;
                for(size_t h=0;h<trace.data.size();h++)combined.data[h]+=Z(trace.data[h])/factor;
                correction_s=seconds()-tick;
                std::cerr<<"correction "<<correction.iterations<<" steps, relative "
                         <<correction.residual<<" in "<<correction_s<<" s\n";
            }
        }
    }
    const double currents=seconds()-start;
    const int samples=std::min(mesh.n,checks);
    const double rel=check_column(probe,combined,mesh,m,reach,margin,samples,path);
    if(samples)std::cerr<<"FP64 residual "<<rel<<" at "<<samples<<" sites\n";
    const double check=seconds()-start-currents;
    directions::device_radiation(grid,pos,combined.raw(),false,false,wave,path);
    std::ofstream out(path+"/surface.json");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(16)<<"{\n";
    auto field=[&](const char* key,auto value){out<<"  \""<<key<<"\": "<<value<<",\n";};
    field("points",n);field("current_bits",32);field("initial_s",initial);
    field("currents_s",currents);field("residual_s",check);
    if(samples){field("residual_max",rel);field("residual_sites",samples);}
    if(refine) {
        field("defect_sites",n);field("defect_relative",defect_norm);field("defect_s",defect_s);
        field("correction_s",correction_s);field("correction_rtol",correction_tol);
        field("correction_iterations",correction.iterations);field("correction_relative",correction.residual);
        field("accumulation_bits",64);
    }
    field("sector_gmres",sector_result?"true":"false");
    field("gmres_iterations",stats.iterations);field("gmres_cycles",stats.cycles);
    field("gmres_reused",stats.reused);field("gmres_estimated",stats.estimated);
    field("gmres_residual",stats.residual);field("gmres_applications",stats.applications);
    field("pfft_applications",stats.fft_applications);field("gmres_apply_s",stats.apply);
    field("pfft_fused_axes",fused_axes);field("pfft_correction_pairs",stats.fft_pairs);
    field("gmres_exact_s",direct_s);field("gmres_local_s",local_s);
    field("gmres_orbit_checks",orbit_checks);
    field("gmres_stable_qr",stable_qr);field("gmres_step_changes",step_changes);
    field("gmres_restart_guess",restart_guess?"true":"false");
    field("pfft_cpu_s",spectrum_s);field("pfft_grid_s",grid_s);field("near_s",near_s);
    field("preconditioner_setup_s",setup_s);field("preconditioner_s",pre_s);
    field("pfft_bytes",stats.fft_bytes);field("gpu_array_bytes",stats.peak);
    out<<"  \"total_s\": "<<seconds()-start<<"\n}\n";
}
} // namespace prism
int main(int argc,char** argv) {
    try{prism::run(argc,argv);return 0;}
    catch(const std::exception& e){std::cerr<<"column_fft: "<<e.what()<<"\n";return 1;}
}
