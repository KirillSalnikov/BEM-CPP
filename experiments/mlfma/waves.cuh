// Included in prism::facets::mfree. Each angular mode carries the transverse
// electric amplitude of both incident polarizations. H = k s cross E.
namespace wave {
using namespace prism::facets::ml;
struct Grid {
    int boxes,n,d;
    const float4 *dir;
    const int *start,*ids;
    const float3 *dr;
    F k;
    // Each incident polarization occupies a contiguous half. In the
    // incoming field the two components of a box use separate rows.
    __device__ int row(int b,int k)const {
        return 2*((k/2)*boxes+b)+(k&1);
    }
    // The first n*n entries contain exactly one direction of each
    // antipodal pair, including half the equator when n is odd.
    __device__ int opposite(int q)const {
        const int row=q/(2*n),col=q-row*2*n;
        return (n-1-row)*2*n+col+(col<n?n:-n);
    }
};
// In the outgoing field one 16-byte transaction supplies both components
// of a direction. The arena offsets and each polarization half contain an
// even number of F values. No additional device allocation is required.
struct alignas(16) Transverse {F theta,phi;};
static_assert(sizeof(Transverse)==2*sizeof(F));
__device__ F shift(float4 s,float3 r,F k){
    float a=s.x*r.x+s.y*r.y+s.z*r.z;
    F z;
    __sincosf(a*k.x,&z.y,&z.x);
    if(k.y==0.f)return z;
    return z*__expf(-a*k.y);
}
// e_theta=(cos(theta) cos(phi),cos(theta) sin(phi),-sin(theta))
// e_phi=(-sin(phi),cos(phi),0). Gauss nodes exclude both poles.
struct Frame2 {
    float x,y,z,r;
    __device__ explicit Frame2(float4 s) {
        float inv=rsqrtf(s.x*s.x+s.y*s.y);
        x=s.x*inv;y=s.y*inv;z=s.z;r=(s.x*s.x+s.y*s.y)*inv;
    }
    __device__ F theta(const F* f)const {return (f[0]*x+f[1]*y)*z-f[2]*r;}
    __device__ F phi(const F* f)const {return f[1]*x-f[0]*y;}
};
template<bool real>
__global__ void emit(Layout g,Grid a,Transverse* out){
    // A block handles 128 directions of the same leaf. Gather each
    // noncontiguous source once, then broadcast it to all directions.
    // The last partial block must also participate in both barriers.
    constexpr int batch=64;
    __shared__ float4 tile[7][batch];
    int q=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
    const int count=real?a.d/2:a.d;
    auto s=a.dir[min(q,count-1)];
    Frame2 frame(s);
    const F k=real?F{a.k.x,0.f}:a.k;
    F field[2][6]={},other[2][6]={};
    const int end=a.start[b+1];
    for(int first=a.start[b];first<end;first+=batch){
        const int size=min(batch,end-first),lane=threadIdx.x;
        __syncthreads();
        if(lane<size){
            int i=a.ids[first+lane];
            const auto v=a.dr[i];
            tile[0][lane]=make_float4(v.x,v.y,v.z,g.sites[i].area);
#pragma unroll
            for(int p=0;p<6;p++)tile[1+p][lane]=g.source[(p+2)*g.nodes+i];
        }
        __syncthreads();
#pragma unroll 2
        for(int j=0;j<size;j++){
            const auto r=tile[0][j];
            const F w=shift(s,make_float3(r.x,r.y,r.z),k*(-1.f))*r.w;
#pragma unroll
            for(int p=0;p<6;p++){
                auto z=tile[1+p][j];
                if constexpr(real) {
                    // For real k the phases are conjugates, but the
                    // currents are complex. Accumulate cosine and sine
                    // transforms independently and recover both spectra.
                    field[0][p]=field[0][p]+F{z.x,z.y}*w.x;
                    field[1][p]=field[1][p]+F{z.z,z.w}*w.x;
                    other[0][p]=other[0][p]+F{z.x,z.y}*w.y;
                    other[1][p]=other[1][p]+F{z.z,z.w}*w.y;
                } else {
                    field[0][p]=field[0][p]+F{z.x,z.y}*w;
                    field[1][p]=field[1][p]+F{z.z,z.w}*w;
                }
            }
        }
    }
    if(q>=count)return;
#pragma unroll
    for(int h=0;h<2;h++){
        F *f=field[h];
        if constexpr(real) {
            F reverse[6];
#pragma unroll
            for(int p=0;p<6;p++) {
                F odd=other[h][p].times_i();
                reverse[p]=f[p]-odd;
                f[p]=f[p]+odd;
            }
            // theta(-s)=theta(s), phi(-s)=-phi(s).
            const F u=k*frame.theta(reverse+3)+frame.phi(reverse);
            const F v=frame.theta(reverse)-k*frame.phi(reverse+3);
            const int d=a.opposite(q);
            out[(h*a.boxes+b)*a.d+d]={(k*u).times_i()*(-1.f),(k*v).times_i()*(-1.f)};
        }
        F u=k*frame.theta(f+3)-frame.phi(f);
        F v=k*frame.phi(f+3)+frame.theta(f);
        out[(h*a.boxes+b)*a.d+q]={(k*u).times_i()*(-1.f),(k*v).times_i()*(-1.f)};
    }
}
// Compile out attenuation and complex-index products when they vanish.
// The surrounding medium always has k=1 in the scaled coordinates.
template<bool ambient,bool real>
__global__ void receive(Layout g,Grid a,const F* __restrict__ in,const int* owner,F* out,float sign){
    int j=blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    if(j>=g.nodes)return;
    // Adjacent warps read the same leaf spectrum. The magnetic field
    // carries one common k, so multiply it after the linear test and
    // warp reduction. This changes rounding, not the angular quadrature.
    int i=a.ids[j];
    int b=owner[i];
    const F k=ambient?F{1.f,0.f}:real?F{a.k.x,0.f}:a.k;
    Currents field{};
#pragma unroll 1
    for(int q=lane;q<a.d;q+=32){
        auto s=a.dir[q];
        F w=shift(s,a.dr[i],k)*sign;
        Frame2 frame(s);
#pragma unroll
        for(int h=0;h<2;h++){
            F u=in[a.row(b,2*h)*a.d+q]*w,v=in[a.row(b,2*h+1)*a.d+q]*w;
            auto& e=field.j[h];
            auto& m=field.k[h];
            e[0]=e[0]+u*(frame.z*frame.x)-v*frame.y;
            e[1]=e[1]+u*(frame.z*frame.y)+v*frame.x;
            e[2]=e[2]-u*frame.r;
            m[0]=m[0]-v*(frame.z*frame.x)-u*frame.y;
            m[1]=m[1]+u*frame.x-v*(frame.z*frame.y);
            m[2]=m[2]+v*frame.r;
        }
    }
    for(int h=0;h<2;h++)for(int p=0;p<4;p++){
        F value=sum(g.plane[i].test(p%2,p<2?field.j[h]:field.k[h]));
        int j=(h*g.nodes+i)*4+p;
        if(!lane)out[j]=out[j]+(p<2?value:k*value);
    }
}
// Legendre synthesis in FP64. The coefficient includes i*k*(2l+1)*i^l*h_l.
__global__ void synthesize(Grid a,int degree,const double3* R,const double2* coeff,F* table){
    int j=blockIdx.x*blockDim.x+threadIdx.x,t=blockIdx.y;
    if(j>=a.d)return;
    auto r=R[t];
    auto s=a.dir[j];
    double x=fmin(1.,fmax(-1.,s.x*r.x+s.y*r.y+s.z*r.z));
    double p=1,prev=0,u=0,v=0;
    for(int l=0;l<=degree;l++){
        auto c=coeff[t*(degree+1)+l];
        u+=p*c.x;v+=p*c.y;
        double next=((2*l+1)*x*p-l*prev)/(l+1);
        prev=p;p=next;
    }
    table[t*a.d+j]={float(u*s.w),float(v*s.w)};
}
// The launch bound keeps the maximum 32 warps legal on builds with a
// different CUDA compiler or register allocation than the tuned SM 86.
__global__ __launch_bounds__(1024) void translate(Grid a,const int* start,const uint2* __restrict__ pairs,
                          const F* __restrict__ table,const Transverse* __restrict__ up,F* __restrict__ down){
    // Each warp samples one target at 32 angular modes. Compute the four
    // possible azimuths and two polar rows once per mode, not per source.
    // The pair list carries pre-scaled offsets into up and table.
    const int j=(blockIdx.z*gridDim.y+blockIdx.y)*32+threadIdx.x;
    const int b=blockIdx.x*blockDim.y+threadIdx.y;
    if(b>=a.boxes || j>=a.d)return;
    const int w=2*a.n,y=j/w,x=j%w;
    const int nx=a.n-x;
    const int r0=j-x,r1=(a.n-1-y)*w;
    const int u0=x, u1=nx<0?nx+w:nx, u2=x?w-x:0, u3=nx>0?w-nx:-nx;
    const int delta=a.boxes*a.d;
    F z[4]={};
    const int last=start[b+1];
    #pragma unroll 6
    for(int i=start[b];i<last;i++){
        const uint2 e=pairs[i];
        const int src=int(e.x&0x1fffffffu),flip=int(e.x>>29);
        const int u=(flip&2)?((flip&1)?u3:u2):((flip&1)?u1:u0);
        const int row=(flip&4)?r1:r0;
        const F coeff=table[int(e.y)+row+u];
        const auto first=up[src+j],second=up[src+j+delta];
        z[0]=z[0]+coeff*first.theta;
        z[1]=z[1]+coeff*first.phi;
        z[2]=z[2]+coeff*second.theta;
        z[3]=z[3]+coeff*second.phi;
    }
    #pragma unroll
    for(int k=0;k<4;k++)down[a.row(b,k)*a.d+j]=z[k];
}

struct Map {const int* idx;const Tap* taps;};
// Tap-major storage allows a warp to read successive longitudes together.
template<class Value>
__global__ void longitude(int rows,int from,int to,Map map,const Value* __restrict__ x,
                          Value* __restrict__ y,size_t gap=0){
    // Upward: the two components of one polarization. Downward: the
    // same component of both polarizations, in two successive slabs.
    constexpr bool back=std::is_same_v<Value,F>;
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=rows*to)return;
    int p=j%to;
    const int base=(j/to)*from;
    F z{},v{};
    const int end=map.idx[p];
#pragma unroll 4
    for(int t=0;t<end;t++){
        auto w=map.taps[t*to+p];
        const auto a=x[base+w.id];
        if constexpr(back) {
            z=z+a*w.w;
            v=v+x[size_t(rows)*from+base+w.id]*w.w;
        } else {
            z=z+a.theta*w.w;
            v=v+a.phi*w.w;
        }
    }
    if constexpr(back) {
        y[j]=y[j]+z;
        y[j+gap]=y[j+gap]+v;
    }
    else y[j]={z,v};
}
__device__ int polar_index(int id,int p,int n){
    // 0 <= p < 2*n. A polar reflection advances exactly half a turn.
    return id<0?(-1-id)*2*n+(p<n?p+n:p-n):id*2*n+p;
}
// All nonleaf child centers lie at one of eight offsets from
// their parent. Store the complex phase for every offset once, with
// the same directed shift for a lossy interior as in the direct kernel.
__device__ int octant(float3 r){
    return int(r.x>0.f)+2*int(r.y>0.f)+4*int(r.z>0.f);
}
__global__ void phases(Grid a,float step,F* phase){
    int j=blockIdx.x*blockDim.x+threadIdx.x,h=blockIdx.y;
    if(j>=a.d)return;
    const float3 dr=make_float3(h&1?step:-step,h&2?step:-step,h&4?step:-step);
    phase[h*a.d+j]=shift(a.dir[j],dr,a.k);
}
__global__ void ascend(Grid a,int low,Map map,const Transverse* __restrict__ x,Transverse* __restrict__ y,
                       const F* __restrict__ phase){
    int j=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
    if(j>=a.d)return;
    int u=j/(2*a.n),v=j%(2*a.n);
    F z[2]={};
    for(int i=a.start[b];i<a.start[b+1];i++){
        int c=a.ids[i];
        // The ascent uses the opposite displacement, including for
        // complex k where conjugating a downward phase is incorrect.
        F coef=phase[(7-octant(a.dr[c]))*a.d+j];
        F acc[2]={};
        const int stop=map.idx[u+1];
#pragma unroll 4
        for(int t=map.idx[u];t<stop;t++){
            auto w=map.taps[t];
            int pos=polar_index(w.id,v,a.n);
            const auto field=x[c*low*2*a.n+pos];
            acc[0]=acc[0]+field.theta*w.w;
            acc[1]=acc[1]+field.phi*w.w;
        }
#pragma unroll
        for(int k=0;k<2;k++)z[k]=z[k]+acc[k]*coef;
    }
    y[b*a.d+j]={z[0],z[1]};
}
__global__ void descend(Grid a,int low,Map map,const int* owner,const F* __restrict__ x,
                        F* __restrict__ y,
                        const F* __restrict__ phase,int first){
    int j=blockIdx.x*blockDim.x+threadIdx.x,c=first+blockIdx.y;
    if(j>=low*2*a.n)return;
    int u=j/(2*a.n),v=j%(2*a.n),b=owner[c];
    const F* factor=phase+octant(a.dr[c])*a.d;
    F z[4]={};
    const int stop=map.idx[u+1];
#pragma unroll 4
    for(int t=map.idx[u];t<stop;t++){
        auto w=map.taps[t];
        int pos=polar_index(w.id,v,a.n);
        F coef=factor[pos]*w.w;
#pragma unroll
        for(int k=0;k<4;k++)z[k]=z[k]+x[a.row(b,k)*a.d+pos]*coef;
    }
#pragma unroll
    for(int k=0;k<4;k++){
        const int row=2*(blockIdx.y+(k/2)*gridDim.y)+(k&1);
        y[size_t(row)*low*2*a.n+j]=z[k];
    }
}
struct Memory {
    size_t bytes=0,limit;
    void add(size_t n){
        if(n>limit-bytes)throw std::runtime_error("MLFMA exceeds available GPU budget");
        bytes+=n;
    }
    template<class T> void put(DeviceBuffer<T>& b,const std::vector<T>& v){
        add(sizeof(T)*v.size());
        if(v.size())b.put(v.data(),v.size());
    }
};
struct Stencil {
    DeviceBuffer<int> start;
    DeviceBuffer<Tap> weights;
    Map view(){return {start.ptr,weights.ptr};}
    void build(Memory& mem,const Rows& rows,bool longitude){
        std::vector<Tap> list;
        std::vector<int> idx{0};
        if(longitude){
            size_t width=0;
            for(auto& row:rows)width=std::max(width,row.size());
            list.resize(width*rows.size());
            idx.clear();
            for(size_t p=0;p<rows.size();p++){
                idx.push_back(int(rows[p].size()));
                for(size_t t=0;t<rows[p].size();t++)list[t*rows.size()+p]=rows[p][t];
            }
        } else for(auto& row:rows){
            list.insert(list.end(),row.begin(),row.end());
            idx.push_back(int(list.size()));
        }
        mem.put(start,idx);mem.put(weights,list);
    }
    void both(Memory& mem,Stencil& transpose,const Rows& rows,int n,bool longitude=false){
        Rows back(n);
        for(int i=0;i<int(rows.size());i++)for(auto t:rows[i]){
            int k=t.id<0?-1-t.id:t.id;
            back[k].push_back({t.id<0?-1-i:i,t.w});
        }
        build(mem,rows,longitude);transpose.build(mem,back,longitude);
    }
};
struct Level {
    Grid a{};
    DeviceBuffer<int> start,ids,owner,links;
    DeviceBuffer<float3> dr;
    DeviceBuffer<float4> dirs;
    DeviceBuffer<uint2> pairs;
    DeviceBuffer<F> table,phase;
    Stencil phi,theta,phiT,thetaT;
    size_t off=0;
    size_t words()const{return size_t(4)*a.boxes*a.d;}
    dim3 grid()const{return dim3((a.d+127)/128,a.boxes);}
    Level(Memory& mem,const Products& g,const Tree& tree,int h,Z k,int low){
        auto& l=tree.levels[h];
        const int degree=order(l.edge,k.real(),tree.compact,tree.tuned);
        const int taps=tree.compact?10:16;
        int n=degree+(tree.compact?0:3);
        if(l.keys.size()>65535 || l.shift.size()>65535 || n>1024)
            throw std::runtime_error("MLFMA exceeds kernel limits");
        int d=2*n*n;
        if(size_t(d)*std::max(l.shift.size(),4*l.keys.size())>2147483647ULL)
            throw std::runtime_error("MLFMA index overflow");
        mem.put(start,l.start);mem.put(ids,l.ids);mem.put(owner,l.owner);
        mem.put(links,l.links);
        // 4*d*boxes <= INT_MAX leaves the top three bits of each unsigned
        // d*src offset free for reflections. d*shift fits the second word.
        if(!l.pairs.empty()) {
            std::vector<uint2> encoded;
            encoded.reserve(l.pairs.size());
            for(const auto& e:l.pairs)
                encoded.push_back(make_uint2(unsigned(e.src*d)|(unsigned(e.flip)<<29),e.shift*d));
            mem.put(pairs,encoded);
        }
        std::vector<float3> offsets;
        auto center=[](const TreeLevel& l,int i){
            auto b=l.keys[i];
            return V{(b[0]+.5)*l.edge,(b[1]+.5)*l.edge,(b[2]+.5)*l.edge};
        };
        for(int i=0;i<int(l.owner.size());i++){
            V pos=h?center(tree.levels[h-1],i):g.points[i].r;
            auto r=pos-center(l,l.owner[i]);
            offsets.push_back({float(r.x),float(r.y),float(r.z)});
        }
        mem.put(dr,offsets);
        if(h){
            phi.both(mem,phiT,interpolation(low,n,false,taps),2*low,true);
            theta.both(mem,thetaT,interpolation(low,n,true,taps),low);
        }
        std::vector<float4> gridpoints;
        auto& rule=gauss(n);
        for(int i=0;i<n;i++)for(int j=0;j<2*n;j++){
            double z=-rule.x[i],r=sqrt(1-z*z),p=pi*j/n;
            gridpoints.push_back({float(r*cos(p)),float(r*sin(p)),float(z),float(rule.w[i]/(4*n))});
        }
        mem.put(dirs,gridpoints);
        a={int(l.keys.size()),n,d,dirs.ptr,start.ptr,ids.ptr,dr.ptr,{float(k.real()),float(k.imag())}};
        if(h){
            mem.add(8ULL*d*sizeof(F));
            phase.reserve(8ULL*d);
            phases<<<dim3((d+127)/128,8),128>>>(a,float(.25*l.edge),phase.ptr);
            checked(cudaGetLastError(),"MLFMA child center phases");
        }
        if(l.shift.empty())return;
        std::vector<double3> unit;
        std::vector<double2> coeff;
        for(auto r:l.shift){
            double len=sqrt(double(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]));
            unit.push_back({r[0]/len,r[1]/len,r[2]/len});
            Z x=k*(len*l.edge),prev=std::exp(I*x)/x,cur=-I*prev,phase=I*k;
            // h_{-1}=exp(ix)/x, h_0=-i h_{-1}.
            for(int t=0;t<=degree;t++){
                Z c=phase*(2.*t+1.)*cur;
                coeff.push_back({c.real(),c.imag()});
                Z next=(2.*t+1.)*cur/x-prev;
                prev=cur;cur=next;phase*=I;
            }
        }
        mem.add(l.shift.size()*d*sizeof(F));
        table.reserve(l.shift.size()*d);
        DeviceBuffer<double2> weights;
        DeviceBuffer<double3> vec;
        weights.put(coeff.data(),coeff.size());vec.put(unit.data(),unit.size());
        synthesize<<<dim3((d+127)/128,unit.size()),128>>>(a,degree,vec.ptr,weights.ptr,table.ptr);
        checked(cudaGetLastError(),"MLFMA synthesis");
    }
};

struct Solver {
    std::vector<std::unique_ptr<Level>> layers[2];
    // Translated fields accumulate from the start. Only the current
    // outgoing expansion is live at the other end. During upward
    // interpolation, scratch can borrow the not-yet-translated suffix.
    // During descent, both the outgoing field and completed parents are dead.
    DeviceBuffer<F> arena;
    DeviceBuffer<int> local,offset;
    size_t bytes=0,direct=0;
    bool short_lists=true;
    int polar_threads=128;
    Solver(const Products& g,const Tree& tree,size_t budget) {
        Memory mem{0,budget};
        // Consecutive polar targets load many of the same rings. A wider
        // block improves L1 reuse on the tuned compact hierarchy.
        if(tree.tuned)polar_threads=512;
        for(size_t i=1;i<tree.offset.size();++i)
            if(tree.offset[i]-tree.offset[i-1]>field_stride)short_lists=false;
        mem.put(local,tree.local);mem.put(offset,tree.offset);
        direct=tree.direct;
        size_t workspace=0,intermediate=0;
        if(g.material.m.real()<0.8 || g.material.m.real()>2. || g.material.m.imag()>.025)
            throw std::runtime_error("MLFMA requires 0.8 <= n <= 2 and absorption <= 0.025");
        for(int m=0;m<2;m++){
            size_t total=0;
            int low=0;
            for(int i=0;i<int(tree.levels.size());i++){
                auto l=std::make_unique<Level>(mem,g,tree,i,m?g.material.m:Z(1),low);
                l->off=total;
                auto a=l->a;
                const auto words=l->words();
                if(i) {
                    const auto& child=*layers[m].back();
                    const size_t temp=size_t(4)*low*a.n*child.a.boxes;
                    intermediate=std::max(intermediate,temp);
                    workspace=std::max(workspace,total+temp+std::max(words,child.words()));
                }
                total+=words;
                workspace=std::max(workspace,total+words);
                low=a.n;
                layers[m].push_back(std::move(l));
            }
        }
        if(intermediate>2147483647ULL)throw std::runtime_error("MLFMA interpolation limit");
        mem.add(sizeof(F)*workspace);
        arena.reserve(workspace);
        bytes=mem.bytes;
    }
    template<bool paired=false>
    void local_field(Layout g,F* out,const float4* second=nullptr,F* other=nullptr)const {
        const auto& leaf=*layers[0][0];
        const int *owner=leaf.owner.ptr,*order=leaf.a.ids;
        const int n=g.nodes;
        const dim3 threads(32,4);
        if(short_lists)
            distant_field<true,false,true,int,false,false,paired,true><<<(n+3)/4,threads>>>(
                g,out,0,offset.ptr,nullptr,local.ptr,owner,order,Correction::radius,second,other);
        else {
            constexpr int warps=paired?2:4;
            distant_field<true,false,true,int,false,false,paired><<<(n+warps-1)/warps,dim3(32,warps)>>>(
                g,out,0,offset.ptr,nullptr,local.ptr,owner,order,Correction::radius,second,other);
        }
    }
    void apply(Layout g,F* b){
        F* down=arena.ptr;
        const auto outgoing=[&](const Level& l){
            return reinterpret_cast<Transverse*>(down+arena.capacity-l.words());
        };
        for(int m=0;m<2;m++){
            auto &ls=layers[m];
            for(int h=0;h<int(ls.size());h++){
                auto& l=*ls[h];
                auto a=l.a;
                if(!h) {
                    if(a.k.y==0.f)emit<true><<<dim3((a.d/2+127)/128,a.boxes),128>>>(g,a,outgoing(l));
                    else emit<false><<<l.grid(),128>>>(g,a,outgoing(l));
                }
                else {
                    auto& c=*ls[h-1];
                    int rows=c.a.boxes*c.a.n;
                    auto temp=reinterpret_cast<Transverse*>(down+l.off);
                    // Both outgoing arrays end at the same address. When the
                    // parent is shorter, move the rightmost half first so
                    // the unread left half of the child is never overwritten.
                    for(int t=0;t<2;t++) {
                        const int p=c.words()>l.words()?1-t:t;
                        longitude<<<(rows*2*a.n+127)/128,128>>>(rows,2*c.a.n,2*a.n,
                            l.phi.view(),outgoing(c)+p*c.words()/4,temp);
                        const int tpb=polar_threads;
                        ascend<<<dim3((a.d+tpb-1)/tpb,a.boxes),tpb>>>(
                            a,c.a.n,l.theta.view(),temp,outgoing(l)+p*l.words()/4,l.phase.ptr);
                    }
                }
                // At n=1024, 2*n*n directions need 65536 warps, one more
                // than the CUDA limit along y. Split this case across z.
                const int tiles=(a.d+31)/32,planes=tiles>65535?2:1;
                const int boxes=std::min(h?32:24,a.boxes);
                const dim3 blocks((a.boxes+boxes-1)/boxes,(tiles+planes-1)/planes,planes);
                translate<<<blocks,dim3(32,boxes)>>>(a,l.links.ptr,l.pairs.ptr,l.table.ptr,
                                                   outgoing(l),down+l.off);
            }
            for(int h=int(ls.size())-1;h>0;h--){
                auto& l=*ls[h];auto& c=*ls[h-1];
                auto a=l.a;
                F* temp=down+l.off+l.words();
                // Share the polar taps and complex shift across all four
                // components. Use only dead words above the parent field.
                // The arena holds at least a second parent (one child
                // tile) and one polarization across the whole child level.
                const size_t gap=arena.capacity-l.off-l.words();
                const size_t tile=8ULL*c.a.n*a.n;
                const int span=int(std::min<size_t>(c.a.boxes,gap/tile));
                if(!span)throw std::logic_error("MLFMA descent workspace too small");
                for(int first=0;first<c.a.boxes;first+=span) {
                    const int count=std::min(span,c.a.boxes-first),rows=count*2*c.a.n;
                    const int tpb=polar_threads;
                    descend<<<dim3((c.a.n*2*a.n+tpb-1)/tpb,count),tpb>>>(a,c.a.n,l.thetaT.view(),
                        l.owner.ptr,down+l.off,temp,l.phase.ptr,first);
                    // The two incident polarizations use exactly the same taps.
                    longitude<<<(rows*2*c.a.n+127)/128,128>>>(rows,2*a.n,2*c.a.n,
                        l.phiT.view(),temp,down+c.off+size_t(2)*first*c.a.d,c.words()/2);
                }
            }
            const auto leaf=ls[0]->a;
            const auto owner=ls[0]->owner.ptr;
            const dim3 threads(32,4);
            const int blocks=(g.nodes+3)/4;
            if(!m)receive<true,true><<<blocks,threads>>>(g,leaf,down,owner,b,1.f);
            else if(leaf.k.y==0.f)receive<false,true><<<blocks,threads>>>(g,leaf,down,owner,b,-1.f);
            else receive<false,false><<<blocks,threads>>>(g,leaf,down,owner,b,-1.f);
        }
        checked(cudaGetLastError(),"MLFMA plane waves");
    }
};
}
