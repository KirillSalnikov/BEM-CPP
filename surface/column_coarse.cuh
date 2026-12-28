// Galerkin coarse correction R A P on groups of native quadrature sites.
// P extends a constant tangential current, R takes its area-weighted mean.
// Build the 24 relative-image matrices once. Only the small Fourier symbols
// (eight 1-D and four 2-D representations of D6h) require pivoted LU.
#pragma once
struct Aggregate {
    int node;
    float measure;
};
struct CoarseMesh {
    const Aggregate* cells;
    int n,count,span;
};

__global__ void coarse_matrix(CoarseMesh g,const DeviceSite* pts,const DeviceImage* rows,
                              const float* real,double m,F* a) {
    const int r=blockIdx.x,c=blockIdx.y,q=blockIdx.z,lane=threadIdx.x;
    F w[16]{};
    for(int k=lane;k<g.span*g.span;k+=32) {
        const Aggregate i=g.cells[r*g.span+k/g.span],j=g.cells[c*g.span+k%g.span];
        if(i.node>=0 && j.node>=0)
            submatrix(i.node,j.node+q*g.n,pts,rows,real,g.n,m,w,4,i.measure);
    }
    const int d=g.count*4;
    for(int k=0;k<16;k++) {
        const F v=sum(w[k]);
        if(lane==0)a[size_t(d)*(q*d+4*c+k/4)+4*r+k%4]=
            v+F{float(q==0 && r==c && k%5==0),0.f};
    }
}

// R_g F^f s^z, F = diag(1,-1). Column l of 'forward' is one matrix
// element of an irrep. The inverse follows from real orthogonality d/24.
struct GroupTransform {
    float forward[24*24]{},backward[24*24]{};
    GroupTransform() {
        for(int g=0;g<24;g++) {
            int k=0;
            auto push=[&](double value,int d) {
                forward[g+24*k]=float(value);
                backward[k+24*g]=float(value*d/24.);
                ++k;
            };
            for(int z:{1,-1})for(int rot:{1,-1})for(int flip:{1,-1})
                push((g>=12?z:1)*((g/2)%2?rot:1)*(g%2?flip:1),1);
            for(int z:{1,-1})for(int ell:{1,2}) {
                const auto p=rotate(ex,ell*(g/2%6)%6)*double(g>=12?z:1);
                const double r=g%2?-1.:1.;
                push(p.x,2);push(p.y,2);push(-r*p.y,2);push(r*p.x,2);
            }
        }
    }
};
template<bool unpack>
__global__ void pack_symbol(int n,int d,float2* blocks,float2* symbol) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    const int width=n*d;
    if(i>=width*width)return;
    const int row=i%width,col=i/width;
    const int j=n*n*(row/n+d*(col/n))+row%n+n*(col%n);
    if constexpr(unpack)blocks[j]=symbol[i];
    else symbol[i]=blocks[j];
}
__global__ void unit_matrix(float2* a,int n) {
    const int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k<n*n)a[k]={float(k%n==k/n),0.f};
}

__global__ void restrict_currents(CoarseMesh g,const F* fine,const F* base,F* coarse,F* initial) {
    const int j=blockIdx.x,idx=blockIdx.y,k=idx%4,h=idx/4%2,q=idx/8;
    F a{},b{};
    for(int i=threadIdx.x;i<g.span;i+=32) {
        const auto v=g.cells[j*g.span+i];
        if(v.node<0)continue;
        const int address=4*(v.node+g.n*(q+24*h))+k;
        const float u=v.measure*signature(q,k);
        a=a+fine[address]*u;
        b=b+base[address]*u;
    }
    a=sum(a);b=sum(b);
    if(threadIdx.x==0) {
        const int pos=4*(j+g.count*(q+24*h))+k;
        coarse[pos]=a;
        initial[pos]=b;
    }
}
// Apply each relative image to all 48 physical columns once, then sum
// the corresponding orbit products. Keeping the last reduction separate
// avoids a single dot product of length 24*width in single precision.
__global__ void sum_images(int width,const F* v,F* output) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=width)return;
    const int q=blockIdx.y%24,p=blockIdx.y/24;
    double re=0.,im=0.;
    for(int t=0;t<24;t++){
        const F a=v[i+width*(Orbit{1}(q,t)+24*p+48*t)];
        re+=a.x;im+=a.y;
    }
    output[i+blockIdx.y*width]={float(re),float(im)};
}
__global__ void prolong_currents(CoarseMesh g,F* out,const F* coarse,const F* initial,float alpha) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=g.count*g.span)return;
    const int j=g.cells[i].node;
    if(j<0)return;
    const int q=blockIdx.y%24;
    for(int k=0;k<4;k++) {
        const int t=4*(j+g.n*blockIdx.y)+k,c=4*(i/g.span+g.count*blockIdx.y)+k;
        if(g.span==1 && alpha==1.f)out[t]=coarse[c]*signature(q,k);
        else out[t]=out[t]+(coarse[c]-initial[c])*(alpha*signature(q,k));
    }
}

struct CoarseSolve {
    DeviceBuffer<float2> inverse,rhs,mean,initial,x;
    DeviceBuffer<Aggregate> cells;
    CoarseMesh mesh;
    cublasHandle_t blas;
    size_t bytes=0,peak=0;
    double setup=0.,elapsed=0.;
    float alpha;
    CoarseSolve(const Mesh& surface,double index,const DeviceSite* pts,const std::vector<DeviceImage>& raw,
                const float* real,Handles& context,int span,float blend,size_t budget)
        :blas(context.blas),alpha(blend) {
        const double start=seconds();
        std::vector<int> order;
        for(bool cap:{false,true}) {
            const int begin=int(order.size());
            for(int i=0;i<surface.n;i++)if(surface.points[i].cap==cap)order.push_back(i);
            BlockSolve::partition(surface,order,begin,int(order.size()),span);
            order.resize(((order.size()+span-1)/span)*span,-1);
        }
        const int count=order.size()/span,w=4*count;
        if(count>4096)throw std::runtime_error("too many coarse sites, increase the aggregate size");
        const size_t matrix=size_t(w)*w;
        std::vector<Aggregate> list(order.size());
        for(int j=0;j<count;j++) {
            double volume=0.;
            for(int i=j*span;i<(j+1)*span;i++)if(order[i]>=0)volume+=surface.points[order[i]].weight;
            for(int i=j*span;i<(j+1)*span;i++)
                list[i]={order[i],order[i]<0?0.f:float(surface.points[order[i]].weight/volume)};
        }
        bytes=list.size()*sizeof(Aggregate)+(24*matrix+size_t(w)*48*27)*sizeof(float2);
        peak=bytes+raw.size()*sizeof(DeviceImage)+sizeof(float2)*36*matrix+(8ULL<<20);
        if(peak>budget)throw std::runtime_error("insufficient memory for the coarse LU, increase the aggregate size");
        cells.put(list.data(),list.size());
        mesh={cells.ptr,surface.n,count,span};
        DeviceBuffer<DeviceImage> rows;
        rows.put(raw.data(),raw.size());
        inverse.reserve(matrix*24);
        coarse_matrix<<<dim3(count,count,24),32>>>(mesh,pts,rows.ptr,real,index,
                                        reinterpret_cast<F*>(inverse.ptr));
        checked(cudaGetLastError(),"form R A P");
        GroupTransform transform;
        DeviceBuffer<float> q;
        DeviceBuffer<float2> blocks,a,b,workspace;
        blocks.reserve(24*matrix);a.reserve(4*matrix);b.reserve(4*matrix);
        auto fourier=[&](const float* map,float2* input,float2* dst) {
            q.put(map,24*24);
            const float one=1.f,zero=0.f;
            const int d=int(2*matrix);
            checked(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,d,24,24,&one,(const float*)input,d,
                    q.ptr,24,&zero,(float*)dst,d),"coarse group transform");
        };
        fourier(transform.forward,inverse.ptr,blocks.ptr);
        DeviceBuffer<int> info,piv;
        piv.reserve(2*w);info.reserve(1);
        for(int offset=0;offset<24;) {
            const int d=offset<8?1:2,width=w*d,nb=(width*width+255)/256;
            auto* p=blocks.ptr+matrix*offset;
            pack_symbol<false><<<nb,256>>>(w,d,p,a.ptr);
            unit_matrix<<<nb,256>>>(b.ptr,width);
            int work=0;
            checked(cusolverDnCgetrf_bufferSize(context.solver,width,width,a.ptr,width,&work),
                    "coarse Cgetrf size");
            if(size_t(work)>4*matrix)throw std::runtime_error("unexpected coarse LU workspace");
            workspace.reserve(work);
            checked(cusolverDnCgetrf(context.solver,width,width,a.ptr,width,workspace.ptr,
                    piv.ptr,info.ptr),"coarse Cgetrf");
            int code=0;info.get(&code,1);
            if(code)throw std::runtime_error("singular coarse system");
            checked(cusolverDnCgetrs(context.solver,CUBLAS_OP_N,width,width,a.ptr,width,
                    piv.ptr,b.ptr,width,info.ptr),"coarse Cgetrs");
            info.get(&code,1);
            if(code)throw std::runtime_error("invalid coarse inverse");
            pack_symbol<true><<<nb,256>>>(w,d,p,b.ptr);
            offset+=d*d;
        }
        fourier(transform.backward,blocks.ptr,inverse.ptr);
        rhs.reserve(size_t(w)*48*24);x.reserve(w*48);mean.reserve(w*48);initial.reserve(w*48);
        checked(cudaDeviceSynchronize(),"prepare coarse correction");
        setup=seconds()-start;
        std::cerr<<"coarse LU "<<count<<" representative sites in "<<setup<<" s\n";
    }
    void apply(const float2* a,float2* z) {
        const double t=seconds();
        const int w=mesh.count*4;
        restrict_currents<<<dim3(mesh.count,192),32>>>(mesh,(const F*)a,(const F*)z,(F*)mean.ptr,(F*)initial.ptr);
        const float2 one{1.f,0.f},zero{};
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,w,48,w,&one,
                inverse.ptr,w,w*w,mean.ptr,w,0,&zero,rhs.ptr,w,w*48,24),"apply coarse images");
        sum_images<<<dim3((w+127)/128,48),128>>>(w,(const F*)rhs.ptr,(F*)x.ptr);
        prolong_currents<<<dim3((mesh.count*mesh.span+127)/128,48),128>>>(mesh,(F*)z,
                            (const F*)x.ptr,(const F*)initial.ptr,alpha);
        checked(cudaDeviceSynchronize(),"coarse interpolation");
        elapsed+=seconds()-t;
    }
};
#include "column_face.cuh"
struct RightInverse {
    std::unique_ptr<FaceSolve> face;
    std::unique_ptr<BlockSolve> local;
    std::unique_ptr<CoarseSolve> global;
    size_t size=0;
    void apply(const float2* a,float2* z) {
        if(face)face->apply(a,z);
        else if(local)local->apply(a,z);
        else checked(cudaMemcpy(z,a,size,cudaMemcpyDeviceToDevice),"copy diagonal preconditioner");
        if(global)global->apply(a,z);
    }
    double elapsed()const{return (face?face->elapsed:0.)+(local?local->elapsed:0.)+(global?global->elapsed:0.);}
    double setup()const{return (face?face->setup:0.)+(local?local->setup:0.)+(global?global->setup:0.);}
};
