#include "solver.hpp"
#include "cuda.hpp"
#include "product.hpp"

// Integrate the same piecewise Gauss product rule as PanelWeights on CUDA.
// Segment boundaries, orders and power maps use the CPU routines. For each
// target and source panel the horizontal integral produces I[h,i,v] and
// the vertical contraction W[h,i,j] = sum_v I[h,i,v] L[j,v] is a DGEMM.
// A batch holds a bounded number of panels of a single shape and stride.
namespace prism {
namespace products {
struct Node {double t,w;};
struct Interval { double a,b; int n,off; };
struct Strip { double v,w,half; int begin,end,image,count; };
struct Plan {
    std::vector<Segment> vertical;
    std::vector<Strip> strips;
    std::vector<Interval> intervals;
    Image* image;
    size_t offset;
    int count=0;
    void prepare(const Patch& p,double m,int margin) {
        const double k=std::max(1.,m);
        const V x=image->pos;
        const double outside=std::max(0.,std::abs(x.x)-p.length/2);
        vertical=split(p.v,p.mid-p.half,p.half,x.y,std::hypot(outside,x.z),
                       k*p.vertical_scale(),margin,true);
        for(const auto& part:vertical) count+=part.n;
    }
    void expand(const Patch& p,double m,int margin,int id) {
        const auto& ux=p.rows.front().x;
        const auto x=image->pos;
        const double k=std::max(1.,m);
        strips.reserve(count);
        intervals.reserve(count*3);
        visit(vertical,[&](double v,double w) {
            const double half=p.width(v);
            if(half<2*p.half*1.e-15) return;
            const auto inner=split(ux,-half,half,x.x,std::hypot(x.y-v,x.z),k,margin,false);
            int start=intervals.size(),samples=0;
            for(const auto& seg:inner) {
                intervals.push_back({seg.a,seg.b,seg.n,samples});
                samples+=seg.n;
            }
            strips.push_back({v,w,half,start,int(intervals.size()),id,samples});
        });
        count=int(strips.size());
    }
};
struct BasisData { int n; double angle,beta; const Node* nodes; double leading; };
struct Curve {
    DeviceBuffer<Node> buffer;
    BasisData axis;
    explicit Curve(const Axis& a) {
        const auto& g=gauss(a.n);
        std::vector<Node> data;
        for(int i=0;i<a.n;++i) data.push_back({g.x[i],a.bary[i]});
        buffer.put(data.data(),data.size());
        double c=(a.n%2?1.:-1.)/std::sqrt(2.);
        for(int k=1;k<=a.n;k++)c*=(2.*k-1)/k;
        axis={a.n,a.angle,a.beta,buffer.ptr,c};
    }
};
struct Project { int row,col,transfer; };
struct Transfers {
    DeviceBuffer<double> map;
    DeviceBuffer<Project> ids;
    explicit Transfers(const Patch& patch) {
        const auto& ux=patch.rows.front().x;
        const int nu=ux.n;
        std::vector<double> data;
        std::vector<Project> items;
        std::map<int,int> offsets;
        for(int row=0;row<patch.v.n;++row) {
            const auto& ax=patch.rows[row].x;
            const int n=ax.n;
            if(n!=nu && !offsets.count(n)) {
                offsets[n]=int(data.size());
                data.resize(data.size()+size_t(nu)*n);
                std::vector<double> lx(n);
                for(int i=0;i<nu;++i) {
                    ax.interpolate(ux.x[i],lx.data());
                    for(int j=0;j<n;++j) data[offsets[n]+j*nu+i]=lx[j];
                }
            }
            for(int j=0;j<n;++j) items.push_back({row,j,n==nu?-1:offsets.at(n)+nu*j});
        }
        ids.put(items.data(),items.size());
        if(!data.empty()) map.put(data.data(),data.size());
    }
};
// Each input coordinate has a complete set of horizontal nodes. Compute
// normalized barycentric weights even near an end point. The exact-node
// branch follows the host code and avoids dividing by zero.
__device__ double reciprocal(double x) {
    return 1./x;
}
template<int nf,int lanes,bool mixed>
__global__ void horizontal(BasisData x,const DeviceImage* images,const Strip* strips,
                           const Interval* pieces,const Node* nodes,double m,double* result) {
    constexpr int threads=lanes<=128?128:256;
    constexpr int groups=threads/lanes;
    const int tid=threadIdx.x,i=tid%lanes,group=tid/lanes;
    const auto strip=strips[blockIdx.x];
    const auto im=images[strip.image];
    [[maybe_unused]] const double dv=im.pos.y-strip.v;
    const bool active=i<x.n;
    const Node node=active?x.nodes[i]:Node{1.,0.};
    using Field=std::conditional_t<mixed,float,double>;
    __shared__ Field field[nf][threads];
    __shared__ double abscissa[threads];
    __shared__ int exact[threads];
    double acc[nf]={};
    int j=strip.begin;
    for(int base=0;base<strip.count;base+=threads) {
        const int u=base+tid;
        if(u<strip.count) {
            while(j+1<strip.end && pieces[j+1].off<=u) ++j;
            const auto seg=pieces[j];
            const auto sample=nodes[(seg.n-1)*seg.n/2+u-seg.off];
            // Round coordinates exactly as in the unfused CPU evaluation.
            // Relative distances can be many orders smaller than |seg.a|.
            const double p=__dadd_rn(seg.a,__dmul_rn(sample.t,seg.b-seg.a));
            const double t=sin(p/strip.half*x.angle)/x.beta;
            double scale=1.;
            int hit=-1;
            if constexpr(mixed) {
                // For Gauss roots, w_j = (-1)^(n-1) sqrt(2)/P_n'(x_j).
                // Partial fractions give the inverse barycentric sum as
                // (-1)^(n-1) P_n(t)/sqrt(2). The native horizontal order
                // is even. Form both linear factors separately near a root.
                double left=1.,right=1.;
                for(int a=0;a<x.n/2;++a) {
                    const double root=x.nodes[a].t;
                    const double u=t-root,v=t+root;
                    if(fabs(u)<2.e-15)hit=a;
                    if(fabs(v)<2.e-15)hit=x.n-1-a;
                    left*=u;right*=v;
                }
                if(hit<0)scale=x.leading*(left*right);
            } else {
                double sum=0.;
                for(int a=0;a<x.n;++a) {
                    const auto r=x.nodes[a];
                    const double delta=t-r.t;
                    if(fabs(delta)<2.e-15) {hit=a;break;}
                    sum+=r.w*reciprocal(delta);
                }
                if(hit<0)scale=1./sum;
            }
            double kernel_values[12];
            const double area=sample.w*fabs(seg.b-seg.a)*strip.w;
            kernel<false,nf==3>(kernel_values,m,im.axes,{im.pos.x-p,dv,im.pos.z},area);
            #pragma unroll
            for(int c=0;c<nf;++c) field[c][tid]=kernel_values[c]*scale;
            abscissa[tid]=t;
            exact[tid]=hit;
        }
        __syncthreads();
        if(active) {
            const int last=min(threads,strip.count-base);
            if constexpr(mixed) {
                // Evaluate the singular kernel and the difference from a
                // Gauss root in double. Round only the regularized values.
                // Accumulate short groups in float, long sums in double.
                constexpr int span=16;
                for(int start=group;start<last;start+=span*groups) {
                    float tmp[nf]={};
                    const int end=min(last,start+span*groups);
                    for(int a=start;a<end;a+=groups) {
                        const int hit=exact[a];
                        const float l=hit>=0?float(hit==i):
                            float(node.w)*__frcp_rn(float(abscissa[a]-node.t));
                        #pragma unroll
                        for(int c=0;c<nf;++c)tmp[c]+=l*field[c][a];
                    }
                    #pragma unroll
                    for(int c=0;c<nf;++c)acc[c]+=tmp[c];
                }
            } else {
                for(int a=group;a<last;a+=groups) {
                    const int hit=exact[a];
                    const double d=abscissa[a]-node.t;
                    const double l=hit>=0?double(hit==i):node.w*reciprocal(d);
                    #pragma unroll
                    for(int c=0;c<nf;++c) acc[c]+=l*field[c][a];
                }
            }
        }
        __syncthreads();
    }
    if constexpr(groups>1) {
        #pragma unroll
        for(int c=0;c<nf;++c) field[c][tid]=acc[c];
        __syncthreads();
        if(group==0 && active) {
            #pragma unroll
            for(int g=1;g<groups;++g)
                #pragma unroll
                for(int c=0;c<nf;++c) acc[c]+=field[c][g*lanes+i];
        }
    }
    if(group==0 && active) {
        #pragma unroll
        for(int c=0;c<nf;++c) result[(size_t(blockIdx.x)*nf+c)*x.n+i]=acc[c];
    }
}
__global__ void vertical(BasisData y,const Strip* strips,double mid,double half,double* values) {
    // One warp per strip. The interval weight was included horizontally.
    const int row=blockIdx.x,i=threadIdx.x;
    const double s=sin((strips[row].v-mid)/half*y.angle)/y.beta;
    double* out=values+size_t(row)*y.n;
    double sum=0.;
    int hit=-1;
    for(int j=i;j<y.n;j+=32) {
        const auto node=y.nodes[j];
        const double d=s-node.t;
        if(fabs(d)<2e-15) hit=j;
        const double a=fabs(d)<2e-15?0.:node.w/d;
        out[j]=a;sum+=a;
    }
    #pragma unroll
    for(int shift=16;shift;shift/=2) {
        sum+=__shfl_xor_sync(0xffffffff,sum,shift);
        hit=max(hit,__shfl_xor_sync(0xffffffff,hit,shift));
    }
    for(int j=i;j<y.n;j+=32) out[j]=hit<0?out[j]/sum:double(hit==j);
}
template<class T>
__global__ void reorder(const double* matrix,const DeviceImage* images,const Project* ids,
                        const double* map,int nf,int nu,int nv,int full,T* output) {
    const int b=blockIdx.y;
    const auto offset=images[b].off;
    const int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=nf*full) return;
    const auto entry=ids[id/nf];
    const int h=id%nf;
    const auto* src=matrix+((size_t(b)*nv+entry.row)*nf+h)*nu;
    double z=0.;
    if(entry.transfer<0) z=src[entry.col];
    else for(int i=0;i<nu;++i) z+=map[entry.transfer+i]*src[i];
    output[offset+id]=T(z);
}
struct RuleList {
    std::vector<Node> items;
    std::vector<unsigned char> used;
    DeviceBuffer<Node> gpu;
    void update(const std::vector<Interval>& intervals,ProductInfo& info) {
        bool changed=false;
        for(const auto& part:intervals) {
            const int k=part.n;
            if(k<1 || k>2048) throw std::invalid_argument("horizontal Gauss order outside 1..2048");
            if(int(used.size())<=k) {
                used.resize(k+1);
                items.resize(size_t(k)*(k+1)/2);
            }
            if(used[k]) continue;
            const auto& g=gauss(k);
            for(int i=0;i<k;++i) items[k*(k-1)/2+i]={.5*(1+g.x[i]),.5*g.w[i]};
            used[k]=1;
            changed=true;
        }
        if(changed) {
            gpu.put(items.data(),items.size());
            info.upload+=items.size()*sizeof(Node);
        }
    }
};
// Only for FP32 weights in the iterative column solver. Keep the
// integration of singular rows and the long sum in double. Eight
// products per FP32 partial limit cancellation in the vertical rule.
template<int chunk>
__global__ void panel_integral(const double* a,const double* b,double* matrix,
                               int w,int nv,const int* offsets) {
    constexpr int width=64,height=32,threads=128;
    const int row=blockIdx.x*width,col=blockIdx.y*height;
    const int start=offsets[blockIdx.z],end=offsets[blockIdx.z+1],lane=threadIdx.x;
    const int x=lane%16,y=lane/16;
    __shared__ float u[chunk][width],v[chunk][height];
    double acc[4][4]{};
    for(int k=start;k<end;k+=chunk) {
        #pragma unroll
        for(int p=lane;p<width*chunk;p+=threads) {
            const int i=row+p%width,j=k+p/width;
            u[p/width][p%width]=(i<w && j<end)?float(a[i+w*j]):0.f;
        }
        #pragma unroll
        for(int p=lane;p<height*chunk;p+=threads) {
            const int i=col+p%height,j=k+p/height;
            v[p/height][p%height]=(i<nv && j<end)?float(b[i+nv*j]):0.f;
        }
        __syncthreads();
        float partial[4][4]{};
        #pragma unroll
        for(int p=0;p<chunk;p++)
            #pragma unroll
            for(int j=0;j<4;j++)
                #pragma unroll
                for(int i=0;i<4;i++)
                    partial[j][i]+=u[p][x+16*i]*v[p][y+8*j];
        __syncthreads();
        #pragma unroll
        for(int j=0;j<4;j++)
            #pragma unroll
            for(int i=0;i<4;i++)acc[j][i]+=partial[j][i];
    }
    #pragma unroll
    for(int j=0;j<4;j++)
        #pragma unroll
        for(int i=0;i<4;i++) {
            const int r=row+x+16*i,t=col+y+8*j;
            if(r<w && t<nv)matrix[size_t(blockIdx.z)*w*nv+t*w+r]=acc[j][i];
        }
}

struct Engine {
    DeviceBuffer<int> limit;
    bool mixed;
    DeviceBuffer<double> inner,outer,matrix;
    DeviceBuffer<Strip> strips;
    DeviceBuffer<Interval> pieces;
    DeviceBuffer<DeviceImage> images;
    RuleList rules;
    ProductInfo info;
    cublasHandle_t blas;
    explicit Engine(cublasHandle_t h,bool fast):mixed(fast),blas(h) {}
    template<int nf,bool fast>
    void launch(BasisData x,int n,double m) {
        #define DO_HORIZONTAL(L) horizontal<nf,L,fast><<<n,(L<=128?128:256)>>>(x,images.ptr,strips.ptr,pieces.ptr,rules.gpu.ptr,m,inner.ptr)
        if(x.n<=32) DO_HORIZONTAL(32);
        else if(x.n<=64) DO_HORIZONTAL(64);
        else if(x.n<=128) DO_HORIZONTAL(128);
        else DO_HORIZONTAL(256);
        #undef DO_HORIZONTAL
        checked(cudaGetLastError(),"integrate horizontal quadrature");
    }
    template<class T>
    void evaluate(const Patch& p,std::vector<Plan>& jobs,double m,int margin,int nf,T* destination) {
        if(jobs.empty()) return;
        const auto& u=p.rows.front().x;
        const int nu=u.n,nv=p.v.n,width=nu*nf,size=nf*p.full;
        check_product_size(p);
        if(mixed && nu%2)throw std::runtime_error("expected even Gauss order");
        const auto setup=seconds();
        Curve x(u),y(p.v);
        Transfers transfer(p);
        info.upload+=sizeof(Node)*(nu+nv)+sizeof(Project)*p.full+sizeof(double)*transfer.map.capacity;
        for(auto& job:jobs) job.prepare(p,m,margin);
        DeviceBuffer<T> packed;
        std::vector<T> host;
        info.plan+=seconds()-setup;
        const int complete=jobs.size();
        for(int first=0;first<complete;) {
            const double start=seconds();
            int last=first;
            size_t bytes=0;
            // Keep the live quadrature arrays under a separate, fixed budget.
            while(last<complete) {
                const auto& item=jobs[last];
                const size_t cost=sizeof(double)*(size_t(width+nv)*item.count+width*nv)
                                 +sizeof(T)*size+item.count*256ULL;
                if(last>first && bytes+cost>(192ULL<<20)) break;
                bytes+=cost;
                ++last;
            }
            const int count=last-first;
            #pragma omp parallel for schedule(dynamic)
            for(int i=first;i<last;++i) jobs[i].expand(p,m,margin,i-first);
            std::vector<Strip> rows;
            std::vector<Interval> parts;
            std::vector<DeviceImage> targets;
            size_t count_rows=0,count_parts=0;
            for(int i=first;i<last;++i) {
                count_rows+=jobs[i].strips.size();
                count_parts+=jobs[i].intervals.size();
            }
            rows.reserve(count_rows);parts.reserve(count_parts);targets.reserve(count);
            for(int i=first;i<last;++i) {
                auto& job=jobs[i];
                auto& im=*job.image;
                targets.push_back({im.pos,im.axes,destination?job.offset:size_t(i-first)*size,nf});
                for(auto row:job.strips) {
                    row.begin+=int(parts.size());row.end+=int(parts.size());
                    rows.push_back(row);info.samples+=row.count;
                }
                parts.insert(parts.end(),job.intervals.begin(),job.intervals.end());
                std::vector<Strip>().swap(job.strips);
                std::vector<Interval>().swap(job.intervals);
            }
            if(rows.empty() || parts.empty()) throw std::runtime_error("empty GPU quadrature batch");
            info.images+=count;info.rows+=rows.size();++info.batches;
            info.upload+=sizeof(Strip)*rows.size()+sizeof(Interval)*parts.size()+sizeof(DeviceImage)*count;
            rules.update(parts,info);
            info.plan+=seconds()-start;
            const auto issue=seconds();
            images.put(targets.data(),targets.size());
            strips.put(rows.data(),rows.size());
            pieces.put(parts.data(),parts.size());
            inner.reserve(size_t(width)*rows.size());
            outer.reserve(size_t(nv)*rows.size());
            matrix.reserve(size_t(width)*nv*count);
            if(mixed) {
                if(nf==3)launch<3,true>(x.axis,rows.size(),m);
                else launch<12,true>(x.axis,rows.size(),m);
            } else {
                if(nf==3)launch<3,false>(x.axis,rows.size(),m);
                else launch<12,false>(x.axis,rows.size(),m);
            }
            vertical<<<rows.size(),32>>>(y.axis,strips.ptr,p.mid,p.half,outer.ptr);
            checked(cudaGetLastError(),"compute vertical polynomials");
            if(mixed) {
                std::vector<int> prefix(count+1);
                for(int j=0;j<count;j++)prefix[j+1]=prefix[j]+jobs[first+j].count;
                limit.put(prefix.data(),prefix.size());
                info.upload+=prefix.size()*sizeof(int);
                const dim3 grid((width+63)/64,(nv+31)/32,count);
                panel_integral<8><<<grid,128>>>(inner.ptr,outer.ptr,matrix.ptr,width,nv,limit.ptr);
                checked(cudaGetLastError(),"mixed vertical quadrature");
            } else {
                const double one=1.,zero=0.;
                int prev=0;
                for(int j=0;j<count;++j) {
                    const auto z=jobs[first+j].count;
                    checked(cublasDgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,width,nv,z,&one,
                         inner.ptr+size_t(prev)*width,width,outer.ptr+size_t(prev)*nv,nv,
                         &zero,matrix.ptr+size_t(j)*width*nv,width),"integrate vertical quadrature");
                    prev+=z;
                }
            }
            if(!destination) packed.reserve(size_t(size)*count);
            reorder<<<dim3((size+255)/256,count),256>>>(matrix.ptr,images.ptr,transfer.ids.ptr,
                    transfer.map.ptr,nf,nu,nv,p.full,destination?destination:packed.ptr);
            checked(cudaGetLastError(),"pack GPU product weights");
            checked(cudaDeviceSynchronize(),"integrate panels");
            info.integrate+=seconds()-issue;
            const auto after=seconds();
            info.peak=std::max(info.peak,sizeof(double)*(inner.capacity+outer.capacity+matrix.capacity+transfer.map.capacity)
                +sizeof(int)*limit.capacity+sizeof(Strip)*strips.capacity+sizeof(Interval)*pieces.capacity+sizeof(DeviceImage)*images.capacity
                +sizeof(Node)*(rules.gpu.capacity+nu+nv)+sizeof(Project)*p.full+sizeof(T)*packed.capacity);
            if(!destination) {
                host.resize(size_t(size)*count);
                packed.get(host.data(),host.size());
                info.download+=host.size()*sizeof(T);
                #pragma omp parallel for schedule(static)
                for(int j=0;j<count;++j) {
                    auto& weights=jobs[first+j].image->weights;
                    auto b=host.begin()+size_t(size)*j;
                    if constexpr(std::is_same_v<T,float>) weights.reduced.assign(b,b+size);
                    else weights.values.assign(b,b+size);
                }
            }
            info.finish+=seconds()-after;
            first=last;
        }
    }
};
} // namespace products

ProductInfo device_product(Near& tables,double reach,int margin,bool reduced,cublasHandle_t blas,
                           void* destination,int first,int last,bool mixed) {
    if(mixed && !reduced)throw std::invalid_argument("short sums require FP32 output");
    if(last<0) last=tables.mesh.n;
    if(first<0 || first>=last || last>tables.mesh.n ||
       (destination && (first || last!=tables.mesh.n)))
        throw std::invalid_argument("invalid product quadrature strip");
    tables.reduced=reduced;
    std::vector<products::Plan> jobs[2][2];
    size_t offset=0;
    for(int i=first;i<last;++i) for(auto& image:tables.rows[i]) {
        const auto& panel=tables.mesh.patches[image.kind];
        const auto nf=image.correction_size(panel,reach);
        if(!nf) continue;
        if(nf==3) image.pos.z=0.;
        image.weights.stride=nf;
        products::Plan job{};
        job.image=&image;job.offset=offset;
        offset+=size_t(nf)*panel.full;
        jobs[image.kind][nf==12].push_back(std::move(job));
    }
    products::Engine engine(blas,mixed);
    for(int cap=0;cap<2;++cap) for(int large=0;large<2;++large) {
        const auto& panel=tables.mesh.patches[cap];
        auto& work=jobs[cap][large];
        const auto nf=large?12:3;
        if(reduced) engine.evaluate(panel,work,tables.m,margin,nf,static_cast<float*>(destination));
        else engine.evaluate(panel,work,tables.m,margin,nf,static_cast<double*>(destination));
    }
    return engine.info;
}
} // namespace prism
