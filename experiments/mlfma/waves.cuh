// Included in prism::facets::mfree. Each angular mode carries the Cartesian
// electric amplitude of both incident polarizations. H = k s cross E.
namespace wave {
using namespace prism::facets::ml;
struct Grid {
    int boxes,n,d;
    const float4 *dir;
    const int *start,*ids;
    const float3 *dr;
    F k;
};
__device__ F shift(float4 s,float3 r,F k){
    float a=s.x*r.x+s.y*r.y+s.z*r.z;
    F z;
    __sincosf(a*k.x,&z.y,&z.x);
    return z*__expf(-a*k.y);
}
__global__ void emit(Layout g,Grid a,F* out){
    int q=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
    if(q>=a.d)return;
    auto s=a.dir[q];
    float v[]={s.x,s.y,s.z};
    F field[2][6]={};
    for(int j=a.start[b];j<a.start[b+1];j++){
        int i=a.ids[j];
        F w=shift(s,a.dr[i],a.k*(-1.f))*g.sites[i].area;
#pragma unroll
        for(int p=0;p<6;p++){
            auto z=g.source[(p+2)*g.nodes+i];
            field[0][p]=field[0][p]+F{z.x,z.y}*w;
            field[1][p]=field[1][p]+F{z.z,z.w}*w;
        }
    }
#pragma unroll
    for(int h=0;h<2;h++){
        F *f=field[h];
        F dot=f[3]*v[0]+f[4]*v[1]+f[5]*v[2];
#pragma unroll
        for(int p=0;p<3;p++){
            int u=(p+1)%3,t=(p+2)%3;
            F curl=f[t]*v[u]-f[u]*v[t];
            out[(b*6+h*3+p)*a.d+q]=(a.k*(curl+a.k*(f[3+p]-dot*v[p]))).times_i()*(-1.f);
        }
    }
}
__global__ void receive(Layout g,Grid a,const F* in,const int *owner,F* out,float sign){
    int i=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
    if(i>=g.nodes)return;
    int b=owner[i];
    Currents field{};
    for(int q=lane;q<a.d;q+=32){
        auto s=a.dir[q];
        F w=shift(s,a.dr[i],a.k)*sign;
#pragma unroll
        for(int h=0;h<2;h++){
            F z[3];
#pragma unroll
            for(int p=0;p<3;p++){
                z[p]=in[(6*b+h*3+p)*a.d+q]*w;
                field.j[h][p]=field.j[h][p]+z[p];
            }
            float v[]={s.x,s.y,s.z};
#pragma unroll
            for(int p=0;p<3;p++){
                int u=(p+1)%3,t=(p+2)%3;
                field.k[h][p]=field.k[h][p]+a.k*(z[t]*v[u]-z[u]*v[t]);
            }
        }
    }
    for(int h=0;h<2;h++)for(int p=0;p<4;p++){
        F value=sum(g.plane[i].test(p%2,p<2?field.j[h]:field.k[h]));
        int j=(h*g.nodes+i)*4+p;
        if(!lane)out[j]=out[j]+value;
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
__global__ void translate(Grid a,const int* start,const Link* pairs,const F* table,const F* up,F* down){
    int j=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
    if(j>=a.d)return;
    int w=2*a.n,y=j/w,x=j%w;
    F z[6]={};
    for(int i=start[b];i<start[b+1];i++){
        auto e=pairs[i];
        int u=(e.flip&1)?a.n-x:x;
        if(e.flip&2)u=-u;
        if(u<0)u+=w;
        int v=(e.flip&4)?a.n-1-y:y;
        F coeff=table[(e.shift*a.n+v)*w+u];
#pragma unroll
        for(int k=0;k<6;k++)z[k]=z[k]+coeff*up[(6*e.src+k)*a.d+j];
    }
#pragma unroll
    for(int k=0;k<6;k++)down[(6*b+k)*a.d+j]=z[k];
}

struct Map {const int* idx;const Tap* taps;};
template<bool back>
__global__ void longitude(int rows,int from,int to,Map map,const F* x,F* y){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=rows*to)return;
    int p=j%to;
    F z{};
    for(int t=map.idx[p];t<map.idx[p+1];t++){
        auto w=map.taps[t];
        z=z+x[(j/to)*from+w.id]*w.w;
    }
    if constexpr(back)y[j]=y[j]+z;
    else y[j]=z;
}
__device__ int polar_index(int id,int p,int n){
    return id<0?(-1-id)*2*n+(p+n)%(2*n):id*2*n+p;
}
__global__ void ascend(Grid a,int low,Map map,const F* x,F* y){
    int j=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y;
    if(j>=a.d)return;
    int u=j/(2*a.n),v=j%(2*a.n);
    F z[6]={};
    for(int i=a.start[b];i<a.start[b+1];i++){
        int c=a.ids[i];
        F coef=shift(a.dir[j],a.dr[c],a.k*(-1.f));
        F acc[6]={};
        for(int t=map.idx[u];t<map.idx[u+1];t++){
            auto w=map.taps[t];
            int pos=polar_index(w.id,v,a.n);
#pragma unroll
            for(int k=0;k<6;k++)acc[k]=acc[k]+x[(6*c+k)*low*2*a.n+pos]*w.w;
        }
#pragma unroll
        for(int k=0;k<6;k++)z[k]=z[k]+acc[k]*coef;
    }
#pragma unroll
    for(int k=0;k<6;k++)y[(6*b+k)*a.d+j]=z[k];
}
__global__ void descend(Grid a,int low,Map map,const int* owner,const F* x,F* y){
    int j=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    if(j>=low*2*a.n)return;
    int u=j/(2*a.n),v=j%(2*a.n),b=owner[c];
    F z[6]={};
    for(int t=map.idx[u];t<map.idx[u+1];t++){
        auto w=map.taps[t];
        int pos=polar_index(w.id,v,a.n);
        F coef=shift(a.dir[pos],a.dr[c],a.k)*w.w;
#pragma unroll
        for(int k=0;k<6;k++)z[k]=z[k]+x[(6*b+k)*a.d+pos]*coef;
    }
#pragma unroll
    for(int k=0;k<6;k++)y[(6*c+k)*low*2*a.n+j]=z[k];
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
    void build(Memory& mem,const Rows& rows){
        std::vector<Tap> list;
        std::vector<int> idx{0};
        for(auto& row:rows){
            list.insert(list.end(),row.begin(),row.end());
            idx.push_back(int(list.size()));
        }
        mem.put(start,idx);mem.put(weights,list);
    }
    void both(Memory& mem,Stencil& transpose,const Rows& rows,int n){
        Rows back(n);
        for(int i=0;i<int(rows.size());i++)for(auto t:rows[i]){
            int k=t.id<0?-1-t.id:t.id;
            back[k].push_back({t.id<0?-1-i:i,t.w});
        }
        build(mem,rows);transpose.build(mem,back);
    }
};
struct Level {
    Grid a{};
    DeviceBuffer<int> start,ids,owner,links;
    DeviceBuffer<float3> dr;
    DeviceBuffer<float4> dirs;
    DeviceBuffer<Link> pairs;
    DeviceBuffer<F> table;
    Stencil phi,theta,phiT,thetaT;
    size_t off=0;
    dim3 grid()const{return dim3((a.d+127)/128,a.boxes);}
    Level(Memory& mem,const Products& g,const Tree& tree,int h,Z k,int low){
        auto& l=tree.levels[h];
        const int degree=order(l.edge,k.real());
        int n=degree+3;
        if(l.keys.size()>65535 || l.shift.size()>65535 || n>1024)
            throw std::runtime_error("MLFMA exceeds kernel limits");
        int d=2*n*n;
        if(size_t(d)*std::max(l.shift.size(),6*l.keys.size())>2147483647ULL)
            throw std::runtime_error("MLFMA index overflow");
        mem.put(start,l.start);mem.put(ids,l.ids);mem.put(owner,l.owner);
        mem.put(links,l.links);mem.put(pairs,l.pairs);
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
            phi.both(mem,phiT,interpolation(low,n,false),2*low);
            theta.both(mem,thetaT,interpolation(low,n,true),low);
        }
        std::vector<float4> gridpoints;
        auto& rule=gauss(n);
        for(int i=0;i<n;i++)for(int j=0;j<2*n;j++){
            double z=-rule.x[i],r=sqrt(1-z*z),p=pi*j/n;
            gridpoints.push_back({float(r*cos(p)),float(r*sin(p)),float(z),float(rule.w[i]/(4*n))});
        }
        mem.put(dirs,gridpoints);
        a={int(l.keys.size()),n,d,dirs.ptr,start.ptr,ids.ptr,dr.ptr,{float(k.real()),float(k.imag())}};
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
    DeviceBuffer<F> up,down,temp;
    DeviceBuffer<int> local,offset;
    size_t bytes=0,direct=0;
    Solver(const Products& g,const Tree& tree,size_t budget) {
        Memory mem{0,budget};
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
                total+=size_t(6)*a.boxes*a.d;
                if(i)intermediate=std::max(intermediate,size_t(12)*low*a.n*layers[m].back()->a.boxes);
                low=a.n;
                layers[m].push_back(std::move(l));
            }
            workspace=std::max(workspace,total);
        }
        if(intermediate>2147483647ULL)throw std::runtime_error("MLFMA interpolation limit");
        mem.add(sizeof(F)*(2*workspace+intermediate));
        up.reserve(workspace);down.reserve(workspace);temp.reserve(intermediate);
        bytes=mem.bytes;
    }
    void apply(Layout g,F* b){
        for(int m=0;m<2;m++){
            auto &ls=layers[m];
            for(int h=0;h<int(ls.size());h++){
                auto& l=*ls[h];
                auto a=l.a;
                if(!h)emit<<<l.grid(),128>>>(g,a,up.ptr);
                else {
                    auto& c=*ls[h-1];
                    int rows=c.a.boxes*6*c.a.n;
                    longitude<false><<<(rows*2*a.n+127)/128,128>>>(rows,2*c.a.n,2*a.n,
                        l.phi.view(),up.ptr+c.off,temp.ptr);
                    ascend<<<l.grid(),128>>>(a,c.a.n,l.theta.view(),temp.ptr,up.ptr+l.off);
                }
                translate<<<l.grid(),128>>>(a,l.links.ptr,l.pairs.ptr,l.table.ptr,up.ptr+l.off,down.ptr+l.off);
            }
            for(int h=int(ls.size())-1;h>0;h--){
                auto& l=*ls[h];auto& c=*ls[h-1];
                auto a=l.a;
                int rows=c.a.boxes*6*c.a.n;
                descend<<<dim3((c.a.n*2*a.n+127)/128,c.a.boxes),128>>>(a,c.a.n,l.thetaT.view(),
                    l.owner.ptr,down.ptr+l.off,temp.ptr);
                longitude<true><<<(rows*2*c.a.n+127)/128,128>>>(rows,2*a.n,2*c.a.n,
                    l.phiT.view(),temp.ptr,down.ptr+c.off);
            }
            receive<<<(g.nodes+3)/4,dim3(32,4)>>>(g,ls[0]->a,down.ptr,ls[0]->owner.ptr,b,m?-1.f:1.f);
        }
        checked(cudaGetLastError(),"MLFMA plane waves");
    }
};
}
