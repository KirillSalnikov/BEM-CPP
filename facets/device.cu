// GPU assembly for planar triangles. The host chooses the
// same near pairs and projections as the CPU implementation. All
// kernels, interpolation nodes and transfers use FP64. An opt-in GMRES
// mode shortens only the 64-term horizontal dot products to FP32.
#include "device.hpp"
#include "near_index.hpp"
#include "../surface/cuda.hpp"
#include <memory>
#include <cuda_fp16.h>
#ifdef PRISM_MLFMA
#include "../experiments/mlfma/tree.hpp"
#endif
#ifdef PRISM_PFFT
#include "../experiments/pfft/native.hpp"
#endif

namespace prism::facets {
namespace mapped {
struct Complex {
    double x,y;
    __device__ Complex operator+(Complex b)const{return {x+b.x,y+b.y};}
    __device__ Complex operator-(Complex b)const{return {x-b.x,y-b.y};}
    __device__ Complex operator*(Complex b)const{return {x*b.x-y*b.y,y*b.x+x*b.y};}
    __device__ Complex operator*(double b)const{return {x*b,y*b};}
};
struct Medium {Complex m,eps;double scale;};

// Independent device implementation, compared to Material::kernel on CPU.
template<bool flat=false>
__device__ void kernel(Complex* out,Medium mat,const Orientation& axes,V d,double area,bool self) {
    const double r2=d.norm2(),r=sqrt(r2);
    const Complex one{1.,0.};
    Complex a{},c{},cc{};
    if(r2<1.e-29) {
        #pragma unroll
        for(int i=0;i<(flat?4:12);++i)out[i]={};
        return;
    }
    if(mat.scale*r<.16) {
        Complex t=one,v=one;
        cc=mat.eps-one;
        for(int k=1;k<=13;++k) {
            t=t*Complex{0.,r/k}; v=v*mat.m;
            if(k>1) {
                const Complex f=t*double(k-1),h=f*(one-v);
                c=c+h; a=a-h*double(k-1); cc=cc+f*(one-mat.eps*v);
            }
        }
    } else {
        Complex u,v;
        sincos(r,&u.y,&u.x);
        sincos(r*mat.m.x,&v.y,&v.x);
        if(mat.m.y!=0.)v=v*exp(-r*mat.m.y);
        const Complex c0=Complex{-1.,r}*u;
        const Complex cm=Complex{-1.-r*mat.m.y,r*mat.m.x}*v;
        c=c0-cm;cc=c0-mat.eps*cm;a=(u-mat.eps*v)*r2+c;
    }
    const auto b=a*(-1.)-c*2.;
    const double w=area/(4*pi*r2*r);
    if constexpr(flat) {
        // The sparse operator stores only the radial tensor on the
        // same face, even when the two subtriangles have rotated frames.
        // Keep exactly the last four entries of Orientation::project.
        const auto diag=a*w,radial=b*(w/r2);
        for(int i=0;i<2;++i) {
            const double t=axes.a[i]*d.x+axes.b[i]*d.y+axes.n[i]*d.z;
            out[2*i]=diag*axes.a[i]+radial*(d.x*t);
            out[2*i+1]=diag*axes.b[i]+radial*(d.y*t);
        }
    } else axes.project(out,self?Complex{}:c*w,self?Complex{}:cc*w,a*w,b*(w/r2),d.x,d.y,d.z);
}

template<class T>
__device__ void put(ComplexPair<T>* matrix,int n,int row,int col,int h,Complex v,Complex eps,int first=0) {
    const int u=(h%4)/2,b=h%2;
    auto* p=matrix+4*(row-first)+u+size_t(4*col+b)*n;
    const bool jump=row==col && u==b;
    if(h<4)*p={T(double(jump)-v.x),T(-v.y)};
    else if(h<8)p[2+2*n]={T((jump?.5*(1.+eps.x):0.)-v.x),T((jump?.5*eps.y:0.)-v.y)};
    else {
        p[2*n]={T(v.y),T(-v.x)};
        p[2]={T(-v.y),T(v.x)};
    }
}

// Fill all pairs by nodal quadrature. Corrected interactions replace their
// entries completely, including both diagonal jump terms.
template<class T>
__global__ void distant(const Point* sites,int np,Medium mat,ComplexPair<T>* matrix,int first=0) {
    const int i=first+blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i>=np+first || i==j)return;
    const auto& x=sites[i];
    const auto& src=sites[j];
    const Orientation axes(x.f,src.f);
    Complex v[12];
    kernel(v,mat,axes,src.f.local(x.r-src.r),src.area,false);
    #pragma unroll
    for(int h=0;h<12;++h)put(matrix,np*4,i,j,h,v[h],mat.eps,first);
}

struct Node {double t,w;};
struct Piece {double a,b;int n,off;};
struct Strip {
    double y,w,lo,half;
    int start,last,count,pair,basis;
};
struct Target {
    V x;
    Orientation axes;
    int node,patch,strip,slot,origin;
    bool self;
};
struct Details {
    int width,nv,start;
    double beta,angle;
};
struct Transfer {
    int pair,node,n,j,count,weights;
};
constexpr int lanes=64,capacity=32;
struct Projection {
    const Target* pair;
    const Details* axes;
    const Node* cardinal;
    const Node* gauss;
    const Strip* strip;
    const Piece* intervals;
    const double* vertical;
    const Transfer* projection;
    const double* map;
    double* temp;
    int pitch,first_site;
    float2* sparse;
};

template<bool flat,bool mixed=false>
__global__ void horizontal(Projection z,Medium mat) {
    constexpr int fields=flat?8:24;
    const int tid=threadIdx.x;
    const auto strip=z.strip[blockIdx.x];
    const auto im=z.pair[strip.pair];
    const auto axis=z.axes[im.patch];
    const int nu=axis.width;
    const Node* nodes=z.cardinal+axis.start;
    // The short base is usually resolved by 3--9 points. A block computes
    // all complex tensor coefficients for one strip, reusing each sample.
    using Short=std::conditional_t<mixed,float,double>;
    __shared__ Short field[lanes][fields+1];
    __shared__ Short basis[lanes][capacity+1];
    double acc[fields*capacity/lanes]={};
    int j=strip.start;
    for(int start=0;start<strip.count;start+=lanes) {
        const int u=start+tid;
        if(u<strip.count) {
            while(j+1<strip.last && z.intervals[j+1].off<=u)++j;
            const auto part=z.intervals[j];
            const auto g=z.gauss[(part.n-1)*part.n/2+u-part.off];
            const double x=__dadd_rn(part.a,__dmul_rn(g.t,part.b-part.a));
            const double w=g.w*fabs(part.b-part.a)*strip.w;
            const double t=sin(((x-strip.lo-strip.half)/strip.half)*axis.angle)/axis.beta;
            int hit=-1;
            double sum=0.;
            for(int i=0;i<nu;++i) {
                const Node v=nodes[i];
                const double gap=t-v.t;
                if(fabs(gap)<2.e-15) {hit=i;break;}
                const double b=v.w/gap;
                sum+=b;basis[tid][i]=b;
            }
            if(hit>=0)for(int i=0;i<nu;++i)basis[tid][i]=double(hit==i);
            Complex values[fields/2];
            kernel<flat>(values,mat,im.axes,{im.x.x-x,im.x.y-strip.y,im.x.z},w,im.self);
            const double factor=hit>=0?1.:1./sum;
            #pragma unroll
            for(int k=0;k<fields/2;++k) {
                field[tid][2*k]=values[k].x*factor;
                field[tid][2*k+1]=values[k].y*factor;
            }
        }
        __syncthreads();
        const int cnt=min(lanes,strip.count-start);
        #pragma unroll
        for(int k=0;k<fields*capacity/lanes;++k) {
            const int index=k*lanes+tid;
            if(index<fields*nu) {
                const int i=index/fields,h=index%fields;
                Short total=mixed?0.:acc[k];
                for(int u=0;u<cnt;++u)total+=basis[u][i]*field[u][h];
                if constexpr(mixed)acc[k]+=double(total);
                else acc[k]=total;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int k=0;k<fields*capacity/lanes;++k) {
        const int index=tid+lanes*k;
        if(index<fields*nu)z.temp[size_t(blockIdx.x)*z.pitch+index]=acc[k];
    }
}

template<class T,bool flat>
__global__ void vertical(Projection z,ComplexPair<T>* matrix,int n,Complex eps) {
    constexpr int fields=flat?8:24,channels=fields/2;
    const auto transfer=z.projection[blockIdx.x];
    const auto im=z.pair[transfer.pair];
    const int width=z.axes[im.patch].width;
    __shared__ double row[fields*capacity];
    for(int idx=threadIdx.x;idx<fields*width;idx+=blockDim.x) {
        double value=0.;
        for(int j=im.strip;j<im.strip+transfer.count;++j) {
            const double l=z.vertical[z.strip[j].basis+transfer.j];
            value+=l*z.temp[size_t(j)*z.pitch+idx];
        }
        row[idx]=value;
    }
    __syncthreads();
    for(int idx=threadIdx.x;idx<channels*transfer.n;idx+=blockDim.x) {
        const int i=idx/channels,h=idx%channels;
        Complex v{};
        if(transfer.weights<0)v={row[2*idx],row[2*idx+1]};
        else for(int k=0;k<width;++k) {
            const int off=fields*k+2*h;
            const double weight=z.map[transfer.weights+transfer.n*k+i];
            v.x+=row[off]*weight; v.y+=row[off+1]*weight;
        }
        if(z.sparse) {
            const size_t offset=(flat?-im.slot-1:im.slot)+(flat?1:3)*(transfer.node+i-im.origin);
            z.sparse[4*offset+h]={float(v.x),float(v.y)};
        } else put(matrix,n,im.node,transfer.node+i,h,v,eps,z.first_site);
    }
}


struct JobPair {V x,foot;int node,patch;bool self;int slot=0;};
struct Plan {
    std::vector<Strip> strips;
    std::vector<Piece> pieces;
    std::vector<double> vertical;
    size_t samples=0;
    int order=0;
    void prepare(const JobPair& job,const Products& g) {
        const auto& s=g.triangles[job.patch];
        const V x=job.x;
        const double slope=s.longest/s.height;
        const double distance=job.self?0.:length(x-job.foot)/slope;
        const auto terms=split(s.outer,0.,s.height/2,job.self?x.y:job.foot.y,
                               distance,g.material.scale*slope,g.margin,true);
        int n=0;
        for(auto seg:terms)n+=seg.n;
        strips.reserve(n);
        pieces.reserve(n*3);
        vertical.reserve(n*s.outer.n);
        const auto& base=s.rows.front().x;
        visit(terms,[&](double y,double wy) {
            const double eta=y/s.height,half=.5*s.base*(1.-eta),lo=s.shift*eta;
            if(half<s.base*1.e-14)return;
            const int pos=int(vertical.size());
            vertical.resize(pos+s.outer.n);
            s.outer.interpolate(2*eta-1.,vertical.data()+pos);
            const int start=int(pieces.size());
            int count=0;
            segments(base,lo,half,x.x,std::hypot(x.y-y,x.z),g.material.scale,g.margin,false,
                     [&](const Segment& seg) {
                pieces.push_back({seg.a,seg.b,seg.n,count});
                order=std::max(order,seg.n);
                count+=seg.n;
            });
            samples+=count;
            strips.push_back({y,wy,lo,half,start,int(pieces.size()),count,0,pos});
        });
    }
};

template<class T> void upload(DeviceBuffer<T>& b,const std::vector<T>& data) {
    if(!data.empty())b.put(data.data(),data.size());
}

// The GPU consumes the device buffers in default-stream order. Only
// the uploads must finish before the CPU can refill this host window.
struct UploadStage {
    static constexpr size_t limit=24ULL<<20;
    unsigned char* data=nullptr;
    cudaEvent_t ready=nullptr;
    bool attempted=false;
    UploadStage()=default;
    UploadStage(const UploadStage&)=delete;
    UploadStage& operator=(const UploadStage&)=delete;
    ~UploadStage() {
        // Also protect the window on exceptions between copies and record.
        if(data)cudaStreamSynchronize(nullptr);
        if(ready)cudaEventDestroy(ready);
        if(data)cudaFreeHost(data);
    }
    bool acquire(size_t bytes){
        if(bytes>limit)return false;
        if(!attempted) {
            attempted=true;
            checked(cudaGetLastError(),"before quadrature upload");
            const auto code=cudaMallocHost(reinterpret_cast<void**>(&data),limit);
            if(code==cudaErrorMemoryAllocation || code==cudaErrorNotSupported) {
                // Limited page-locked memory only changes transfer mode.
                const auto pending=cudaGetLastError();
                if(pending!=code)checked(pending,"quadrature upload");
                data=nullptr;
                return false;
            }
            checked(code,"allocate sparse quadrature host window");
            checked(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"quadrature upload fence");
        } else if(ready)checked(cudaEventSynchronize(ready),"quadrature staging window");
        return data!=nullptr;
    }
    template<class T>
    void send(size_t& off,DeviceBuffer<T>& b,const std::vector<T>& src){
        if(src.empty())return;
        const size_t bytes=sizeof(T)*src.size();
        if(bytes>limit-off)throw std::logic_error("quadrature upload exceeds staging window");
        b.reserve(src.size());
        std::memcpy(data+off,src.data(),bytes);
        checked(cudaMemcpyAsync(b.ptr,data+off,bytes,cudaMemcpyHostToDevice),"stage sparse quadrature");
        off+=bytes;
    }
};

struct Engine {
    DeviceBuffer<Node> gauss_nodes,cardinal;
    DeviceBuffer<Details> axes;
    DeviceBuffer<double> weights,vertical_basis,work;
    DeviceBuffer<Strip> strips;
    DeviceBuffer<Target> targets;
    DeviceBuffer<Piece> pieces;
    DeviceBuffer<Transfer> rows;
    std::vector<std::vector<int>> maps;
    int max_order=0;
    UploadStage stage;
    void setup(const Products& g) {
        std::vector<Node> base;
        std::vector<Details> meta;
        std::vector<double> map;
        for(const auto& tri:g.triangles) {
            const auto& axis=tri.rows.front().x;
            const auto& rule=gauss(axis.n);
            meta.push_back({axis.n,tri.outer.n,int(base.size()),axis.beta,axis.angle});
            for(int i=0;i<axis.n;++i)base.push_back({rule.x[i],axis.bary[i]});
            auto& desc=maps.emplace_back();
            for(const auto& src:tri.transfer) {
                desc.push_back(src.empty()?-1:int(map.size()));
                map.insert(map.end(),src.begin(),src.end());
            }
        }
        upload(axes,meta);upload(weights,map);upload(cardinal,base);
    }
    void rules(int n) {
        if(n<=max_order)return;
        if(n>1024)throw std::runtime_error("excessive quadrature order for GPU triangles");
        std::vector<Node> nodes;
        nodes.reserve((n+1)*n/2);
        for(int i=1;i<=n;++i) {
            const auto& g=gauss(i);
            for(int j=0;j<i;++j)nodes.push_back({.5*(1+g.x[j]),.5*g.w[j]});
        }
        upload(gauss_nodes,nodes);
        max_order=n;
    }
    size_t bytes() const {
        return sizeof(Node)*(gauss_nodes.capacity+cardinal.capacity)+axes.capacity*sizeof(Details)
             +sizeof(double)*(weights.capacity+vertical_basis.capacity+work.capacity)
             +sizeof(Strip)*strips.capacity+sizeof(Target)*targets.capacity
             +sizeof(Piece)*pieces.capacity+sizeof(Transfer)*rows.capacity;
    }
    template<class T,bool flat=false>
    void near(const Products& g,ComplexPair<T>* matrix,Medium mat,
              const std::vector<JobPair>& jobs,QuadratureStats& info,int first_site,int sites,
              float2* sparse=nullptr,bool mixed=false) {
        constexpr int fields=flat?8:24;
        const int n=4*sites;
        if(flat && !sparse)throw std::logic_error("missing planar correction storage");
        for(int begin=0;begin<int(jobs.size());) {
            const double start=seconds();
            int last=std::min(int(jobs.size()),begin+1024);
            std::vector<Plan> plans(last-begin);
            #pragma omp parallel for schedule(dynamic,8)
            for(int j=begin;j<last;++j)plans[j-begin].prepare(jobs[j],g);
            for(int first=begin;first<last;) {
                int pitch=0,count=0,order=0;
                int end=first;
                size_t intervals=0,vc=0;
                for(;end<last;++end) {
                    const auto& p=plans[end-begin];
                    const auto& tri=g.triangles[jobs[end].patch];
                    const int stride=std::max(pitch,fields*tri.width);
                    const int full=count+int(p.strips.size());
                    // Bound the longer batches of four-channel strips too.
                    // All projection buffers are reused for the other patches.
                    const size_t limit=(sparse?(flat?40ULL:80ULL):96ULL)<<20;
                    if(end>first && (size_t(full)*stride*sizeof(double)>limit ||
                                     (vc+p.vertical.size())*sizeof(double)>(32ULL<<20)))break;
                    pitch=stride;count=full;
                    order=std::max(order,p.order);
                    intervals+=p.pieces.size();vc+=p.vertical.size();
                }
                std::vector<Target> target;
                std::vector<Strip> strip;
                std::vector<Piece> piece;
                std::vector<Transfer> row;
                std::vector<double> vertical;
                target.reserve(end-first);strip.reserve(count);piece.reserve(intervals);vertical.reserve(vc);
                for(int j=first;j<end;++j) {
                    const auto& job=jobs[j];const auto& p=plans[j-begin];
                    const auto& src=g.triangles[job.patch];
                    const Orientation axes(g.points[job.node].f,src.f);
                    target.push_back({job.x,axes,job.node,job.patch,int(strip.size()),job.slot,src.first,job.self});
                    for(auto v:p.strips) {
                        v.pair=j-first;v.basis+=int(vertical.size());
                        v.start+=int(piece.size());v.last+=int(piece.size());
                        strip.push_back(v);
                    }
                    piece.insert(piece.end(),p.pieces.begin(),p.pieces.end());
                    vertical.insert(vertical.end(),p.vertical.begin(),p.vertical.end());
                    for(int v=0;v<src.outer.n;++v) {
                        const auto& r=src.rows[v];
                        row.push_back({j-first,src.first+r.offset,r.x.n,v,int(p.strips.size()),maps[job.patch][v]});
                    }
                    info.samples+=p.samples;
                }
                if(count==0)throw std::runtime_error("empty quadrature plan");
                info.strips+=count;info.pairs+=end-first;info.batches++;
                const double before=seconds();
                rules(order);
                const size_t bytes_needed=target.size()*sizeof(Target)+strip.size()*sizeof(Strip)+
                    piece.size()*sizeof(Piece)+vertical.size()*sizeof(double)+row.size()*sizeof(Transfer);
                if(sparse && sites>=8192 && stage.acquire(bytes_needed)) {
                    size_t off=0;
                    stage.send(off,targets,target);stage.send(off,strips,strip);stage.send(off,pieces,piece);
                    stage.send(off,vertical_basis,vertical);stage.send(off,rows,row);
                    checked(cudaEventRecord(stage.ready),"record quadrature upload");
                } else {
                    upload(targets,target);upload(strips,strip);upload(pieces,piece);
                    upload(vertical_basis,vertical);upload(rows,row);
                }
                work.reserve(size_t(count)*pitch);
                const Projection proj{targets.ptr,axes.ptr,cardinal.ptr,gauss_nodes.ptr,strips.ptr,
                    pieces.ptr,vertical_basis.ptr,rows.ptr,weights.ptr,work.ptr,pitch,first_site,sparse};
                if(mixed)horizontal<flat,true><<<count,lanes>>>(proj,mat);
                else horizontal<flat><<<count,lanes>>>(proj,mat);
                checked(cudaGetLastError(),"mapped horizontal quadrature");
                mapped::vertical<T,flat><<<row.size(),128>>>(proj,matrix,n,mat.eps);
                checked(cudaGetLastError(),"mapped vertical quadrature");
                // Each new upload and kernel reuses these buffers on
                // the default stream. Plan sparse jobs on the CPU while
                // the preceding batch runs. Fence before reusing its band.
                if(!sparse)checked(cudaDeviceSynchronize(),"mapped quadrature");
                info.temporary_bytes=std::max(info.temporary_bytes,bytes());
                info.integrate+=seconds()-before;
                first=end;
            }
            info.prepare+=seconds()-start;
            begin=last;
        }
        if(sparse) {
            const double before=seconds();
            checked(cudaDeviceSynchronize(),"mapped quadrature");
            info.integrate+=seconds()-before;
        }
    }
};

template<class T>
QuadratureStats build(const Products& g,ComplexPair<T>* a,int first_site=0,int sites=-1) {
    const double start=seconds();
    const auto& m=g.material;
    const Medium mat{{m.m.real(),m.m.imag()},{m.eps.real(),m.eps.imag()},m.scale};
    const int np=int(g.points.size());
    if(sites==-1)sites=np;
    if(np>65535 || !supported_on_device(g))throw std::invalid_argument("unsupported GPU triangle geometry");
    if(first_site<0 || sites<=0 || sites>np-first_site)
        throw std::invalid_argument("invalid target row interval");
    QuadratureStats info{};
    {
        DeviceBuffer<Point> points;
        upload(points,g.points);
        distant<<<dim3((sites+127)/128,np),128>>>(points.ptr,sites,mat,a,first_site);
        checked(cudaGetLastError(),"mapped distant pairs");
        checked(cudaDeviceSynchronize(),"mapped point assembly");
        info.temporary_bytes=points.capacity*sizeof(Point);
    }
    info.far=seconds()-start;
    Engine engine;
    engine.setup(g);
    // Keep host planning memory bounded if the mesh has many nearby faces.
    const int batch=std::max(1,1000000/np);
    for(int first=0;first<int(g.triangles.size());first+=batch) {
        const int last=std::min(first+batch,int(g.triangles.size()));
        std::vector<std::vector<JobPair>> sources(last-first);
        #pragma omp parallel for schedule(dynamic)
        for(int j=first;j<last;++j) {
            const auto& s=g.triangles[j];
            auto& jobs=sources[j-first];
            for(int i=first_site;i<first_site+sites;++i) {
                const bool self=i>=s.first && i<s.first+s.count;
                V x=s.f.local(g.points[i].r-s.a);
                if(self)x.z=0.;
                const V foot=self?x:s.closest(x);
                if(self || (x-foot).norm2()<sq(g.reach))jobs.push_back({x,foot,i,j,self});
            }
        }
        std::vector<JobPair> jobs;
        size_t count=0;
        for(const auto& source:sources)count+=source.size();
        jobs.reserve(count);
        for(const auto& source:sources)jobs.insert(jobs.end(),source.begin(),source.end());
        engine.near(g,a,mat,jobs,info,first_site,sites);
    }
    info.prepare=seconds()-start-info.far-info.integrate;
    return info;
}
// Constant, linear and quadratic interpolation on unsplit triangles.
// Use the same host closest point and near/far decision as Geometry::rows.
// Each block owns all 12 tangential coefficients for every interpolation
// node of one (target point, source triangle) pair. No atomic updates.
struct Fan {
    V foot;
    double bc[3];
    int node,patch;
};

template<class T>
__global__ void fan_integral(const Fan* pairs,const Point* sites,const Triangle* faces,
                             const Node* rule,int q,Medium mat,ComplexPair<T>* matrix,int n) {
    const int tid=threadIdx.x;
    const auto& item=pairs[blockIdx.x];
    const auto& source=faces[item.patch];
    const auto& target=sites[item.node];
    const bool self=item.node>=source.first && item.node<source.first+source.count;
    const Orientation axes(target.f,source.frame);
    const V delta=target.r-item.foot;
    const double gap=self?0.:sqrt(delta.norm2());
    __shared__ Complex field[lanes][13];
    __shared__ double basis[lanes][7];
    Complex sum[2]={};
    for(int i=0;i<3;++i) {
        const int j=(i+1)%3,k=(i+2)%3;
        const double jac=source.jac*item.bc[k];
        if(!(jac>source.jac*1.e-14))continue;
        const V a=source.p[i]-item.foot,e=source.p[j]-source.p[i];
        const double inv=1./e.norm2();
        const double center=-e.dot(a)*inv;
        const double span=sqrt((gap*gap+(a+e*center).norm2())*inv);
        const double lo=asinh(-center/span);
        const double half=.5*(asinh((1.-center)/span)-lo);
        for(int start=0;start<q*q;start+=lanes) {
            const int count=min(lanes,q*q-start);
            if(tid<count) {
                const auto edge=rule[(start+tid)/q],radial=rule[(start+tid)%q];
                const double arg=lo+half*(1.+edge.t);
                const double u=center+span*sinh(arg);
                const double w=.5*jac*edge.w*half*span*cosh(arg);
                const V v=a+e*u;
                const double h=sqrt(v.norm2());
                const bool graded=!self && h>2*gap && gap>0.;
                const double rate=graded?asinh(h/gap):1.,r=.5*(1.+radial.t)*rate;
                const double z=graded?(gap/h)*sinh(r):r;
                const double area=w*radial.w*z*(graded?(gap/h)*rate*cosh(r):1.);
                double bc[3],card[6];
                for(int l=0;l<3;++l)bc[l]=(1.-z)*item.bc[l];
                bc[i]+=z*(1.-u);bc[j]+=z*u;
                source.cardinal(bc,card);
                for(int l=0;l<source.count;++l)basis[tid][l]=card[l];
                Complex values[12];
                kernel(values,mat,axes,source.frame.local(delta-v*z),area,self);
                #pragma unroll
                for(int l=0;l<12;++l)field[tid][l]=values[l];
            }
            __syncthreads();
            #pragma unroll
            for(int m=0;m<2;++m) {
                const int idx=tid+m*lanes,l=idx/12,f=idx%12;
                if(l<source.count)
                    for(int t=0;t<count;++t)sum[m]=sum[m]+field[t][f]*basis[t][l];
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for(int m=0;m<2;++m) {
        const int idx=tid+m*lanes,l=idx/12;
        if(l<source.count)put(matrix,n,item.node,source.first+l,idx%12,sum[m],mat.eps);
    }
}

template<class T>
QuadratureStats build(const Geometry& g,ComplexPair<T>* a) {
    static_assert(std::is_trivially_copyable_v<Triangle>);
    if(!supported_on_device(g))throw std::invalid_argument("unsupported GPU triangle geometry");
    const double start=seconds();
    const auto& m=g.material;
    const Medium mat{{m.m.real(),m.m.imag()},{m.eps.real(),m.eps.imag()},m.scale};
    const int np=int(g.points.size());
    const auto& q=gauss(g.quadrature);
    QuadratureStats info{};
    DeviceBuffer<Point> points;
    DeviceBuffer<Triangle> triangles;
    DeviceBuffer<Node> rule;
    DeviceBuffer<Fan> work;
    upload(points,g.points);
    distant<<<dim3((np+127)/128,np),128>>>(points.ptr,np,mat,a);
    checked(cudaGetLastError(),"triangle distant pairs");
    checked(cudaDeviceSynchronize(),"triangle point assembly");
    info.far=seconds()-start;
    upload(triangles,g.triangles);
    std::vector<Node> nodes;
    for(int j=0;j<q.n;++j)nodes.push_back({q.x[j],q.w[j]});
    upload(rule,nodes);
    const int batch=std::max(1,262144/np);
    for(int first=0;first<int(g.triangles.size());first+=batch) {
        const int last=std::min(first+batch,int(g.triangles.size()));
        std::vector<std::vector<Fan>> near(last-first);
        #pragma omp parallel for schedule(dynamic)
        for(int p=first;p<last;++p) {
            const auto& source=g.triangles[p];
            for(int i=0;i<np;++i) {
                const auto x=g.points[i].r;
                Fan item{};
                item.foot=source.closest(x,item.bc);
                if((i>=source.first && i<source.first+source.count) ||
                   (x-item.foot).norm2()<sq(source.diameter*g.reach)) {
                    item.node=i;item.patch=p;
                    near[p-first].push_back(item);
                }
            }
        }
        std::vector<Fan> pairs;
        size_t count=0;
        for(const auto& group:near)count+=group.size();
        pairs.reserve(count);
        for(const auto& group:near)pairs.insert(pairs.end(),group.begin(),group.end());
        for(const auto& p:pairs) {
            const double jac=g.triangles[p.patch].jac;
            for(double f:p.bc)if(jac*f>jac*1.e-14)info.strips+=q.n;
        }
        info.pairs+=count;info.batches++;
        const double before=seconds();
        upload(work,pairs);
        fan_integral<<<count,lanes>>>(work.ptr,points.ptr,triangles.ptr,rule.ptr,q.n,mat,a,np*4);
        checked(cudaGetLastError(),"triangle fan quadrature");
        checked(cudaDeviceSynchronize(),"triangle fan assembly");
        info.integrate+=seconds()-before;
    }
    info.samples=info.strips*q.n;
    info.temporary_bytes=points.capacity*sizeof(Point)+triangles.capacity*sizeof(Triangle)
                        +rule.capacity*sizeof(Node)+work.capacity*sizeof(Fan);
    info.prepare=seconds()-start-info.far-info.integrate;
    return info;
}
} // namespace mapped

#include "krylov.cuh"
#include "packed.cuh"

QuadratureStats build_on_device(const Geometry& g,void* a,bool fp64) {
    if(fp64)return mapped::build(g,static_cast<ComplexPair<double>*>(a));
    return mapped::build(g,static_cast<ComplexPair<float>*>(a));
}

QuadratureStats build_device_rows(const Products& g,void* a,int first,int count) {
    return mapped::build(g,static_cast<ComplexPair<float>*>(a),first,count);
}

QuadratureStats build_on_device(const Products& g,void* a,bool fp64) {
    static_assert(sizeof(ComplexPair<double>)==sizeof(Z));
    static_assert(sizeof(ComplexPair<float>)==sizeof(C));
    if(fp64)return mapped::build(g,static_cast<ComplexPair<double>*>(a));
    return mapped::build(g,static_cast<ComplexPair<float>*>(a));
}

// Each point represents only itself. There is no orbit multiplicity,
// reflected half, azimuthal cutoff or assumed mirror symmetry.
template<class T>
__global__ void regular_columns(WaveView view,int q,const Mode* modes,
                                 ComplexPair<T>* rhs,ComplexPair<T>* adjoint) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=view.d.n)return;
    for(int j=blockIdx.y;j<q;j+=gridDim.y)
        view.synthesize<T,0,false>(i,j,0,modes[j],rhs,adjoint);
}
void dense_waves(WaveView view,int q,const Mode* modes,void* rhs,void* adjoint,bool fp64) {
    const dim3 grid((view.d.n+127)/128,std::min(q,65535));
    if(fp64)regular_columns<<<grid,128>>>(view,q,modes,
        static_cast<ComplexPair<double>*>(rhs),static_cast<ComplexPair<double>*>(adjoint));
    else regular_columns<<<grid,128>>>(view,q,modes,
        static_cast<ComplexPair<float>*>(rhs),static_cast<ComplexPair<float>*>(adjoint));
    checked(cudaGetLastError(),"dense regular waves");
    checked(cudaDeviceSynchronize(),"dense regular-wave synthesis");
}
} // namespace prism::facets
