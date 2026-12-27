// Planar self-interaction has no curl block. In a vertical/horizontal
// reflection sector chi the diagonal equations are
//   J - B iK = f,   iK - scale D J = g.
// The partner chi*det exchanges B and D. Put U=J,V=iK for chi and
// U=iK,V=scale J for its partner. Both solve the SAME Schur system
// (I-scale B D) U = f + B g,  V = g + scale D U.
// Only two factorizations for all six walls and one for the twelve caps.
#pragma once
struct Face {
    int first,count,n,parity;
    float scale;
    __host__ __device__ bool cap()const{return first!=0;}
    __host__ __device__ int columns()const{return cap()?48:24;}
};
__global__ void face_dyadics(Face a,double m,const DeviceSite* point,const DeviceImage* rows,
                              const float* real,F* b,F* d) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockDim.y*blockIdx.y+threadIdx.y;
    if(i>=a.count||j>=a.count)return;
    const auto& p=point[a.first+j];
    const auto& image=rows[18*(a.first+i)+int(a.cap())];
    const int pitch=2*a.count;
    F tb[4]{},td[4]{};
    for(int z=0;z<(a.cap()?1:2);z++)for(int x=0;x<2;x++) {
        const V v={image.pos.x-(x?-p.r.x:p.r.x),image.pos.y-(a.cap()?p.v:(z?-p.r.z:p.r.z)),0.};
        double t[3];
        kernel<true,true>(t,m,image.axes,v,p.area);
        // All canonical self frames have n cross (a,b) = (b,-a).
        const float* w=real+image.off+3*p.id[2*x+z];
        for(int u=0;u<2;u++)for(int h=0;h<2;h++) {
            const int pos=(1-u)+h;
            const F dyadic=F{w[pos],float(t[pos])}*((u?1.f:-1.f)*(a.parity&&z?-1.f:1.f));
            const int k=2*u+h;
            tb[k]=tb[k]+dyadic*((h?x:z)?-1.f:1.f);
            td[k]=td[k]+dyadic*((h?z:x)?-1.f:1.f);
        }
    }
    for(int u=0;u<2;u++)for(int h=0;h<2;h++) {
        const int address=2*i+u+pitch*(2*j+h);
        b[address]=tb[2*u+h];d[address]=td[2*u+h];
    }
}
template<bool reverse>
__global__ void face_coordinates(Face a,const F* in,F* out,F* u,F* v) {
    const int j=threadIdx.x+blockIdx.x*blockDim.x;
    const int width=a.count*2;
    if(j>=width)return;
    const int pol=blockIdx.y%2,q=blockIdx.y/2;
    const int base=4*(a.first+j/2+pol*24*a.n)+j%2;
    const int col=j+width*blockIdx.y,partner=col+width*a.columns()/2;
    F a0{},a1{},b0{},b1{};
    if constexpr(reverse) {
        a0=u[col];a1=v[col];b0=v[partner]*(1.f/a.scale);b1=u[partner];
    }
    for(int z=0;z<(a.cap()?1:2);z++)for(int x=0;x<2;x++) {
        const int group=q*2+x+12*z,off=base+4*a.n*group;
        const float e=signature(group,j%2),h=signature(group,j%2+2);
        const float w=a.parity && z?-1.f:1.f,r=x==z?1.f:-1.f;
        if constexpr(!reverse) {
            const F J=in[off]*(w*e),iK=in[off+2].times_i()*(w*h);
            a0=a0+J;a1=a1+iK;
            b0=b0+J*(r*a.scale);b1=b1+iK*r;
        } else {
            const F J=(a0+b0*r)*(w*e),K=(a1+b1*r).times_i()*(-w*h);
            out[off]=a.parity?out[off]+J:J;
            out[off+2]=a.parity?out[off+2]+K:K;
        }
    }
    if constexpr(!reverse) {
        const float norm=a.cap()?.5f:.25f;
        u[col]=a0*norm;v[col]=a1*norm;
        u[partner]=b1*norm;v[partner]=b0*norm;
    }
}

struct FaceSolve {
    struct Symbol {
        Face f{};
        DeviceBuffer<float2> b,d,inverse;
    } symbols[3];
    DeviceBuffer<float2> rhs,x,y;
    cublasHandle_t blas;
    size_t bytes=0,peak=0;
    double setup=0.,elapsed=0.;
    FaceSolve(const Mesh& mesh,double index,const DeviceSite* points,const std::vector<DeviceImage>& raw,
              const float* weights,Handles& ctx,size_t budget):blas(ctx.blas) {
        const double tic=seconds();
        int max_width=0;
        size_t fields=0;
        for(int i=0;i<3;i++) {
            const bool cap=i==2;
            auto& f=symbols[i].f;
            f={cap?mesh.patches[0].count:0,mesh.patches[cap].count,mesh.n,
               i==1?1:0,float(2./(1.+index*index))};
            if(f.count>22000)throw std::runtime_error("face exceeds 32-bit dense indexing");
            max_width=std::max(max_width,2*f.count);
            bytes+=size_t(3)*4*f.count*f.count*sizeof(float2);
            fields=std::max(fields,size_t(2*f.count)*f.columns());
        }
        bytes+=3*fields*sizeof(float2);
        peak=bytes+raw.size()*sizeof(DeviceImage)+size_t(max_width)*max_width*2*sizeof(float2)+(8ULL<<20);
        if(peak>budget)throw std::runtime_error("insufficient memory for the full face Schur systems");
        DeviceBuffer<DeviceImage> rows;
        rows.put(raw.data(),raw.size());
        rhs.reserve(fields);x.reserve(fields);y.reserve(fields);
        DeviceBuffer<float2> a,workspace;
        DeviceBuffer<int> info,piv;
        piv.reserve(max_width);info.reserve(1);
        a.reserve(size_t(max_width)*max_width);
        for(auto& sym:symbols) {
            const Face f=sym.f;
            const int n=f.count,w=2*n,blocks=(n+15)/16;
            const size_t count=size_t(w)*w;
            sym.b.reserve(count);sym.d.reserve(count);sym.inverse.reserve(count);
            face_dyadics<<<dim3(blocks,blocks),dim3(16,16)>>>(f,index,points,rows.ptr,weights,
                       (F*)sym.b.ptr,(F*)sym.d.ptr);
            unit_matrix<<<(count+255)/256,256>>>(a.ptr,w);
            unit_matrix<<<(count+255)/256,256>>>(sym.inverse.ptr,w);
            checked(cudaGetLastError(),"form self-panel symbols");
            const float2 minus{-f.scale,0},one{1.f,0};
            checked(cublasCgemm3m(blas,CUBLAS_OP_N,CUBLAS_OP_N,w,w,w,&minus,sym.b.ptr,w,
                    sym.d.ptr,w,&one,a.ptr,w),"form face Schur complement");
            int work=0;
            checked(cusolverDnCgetrf_bufferSize(ctx.solver,w,w,a.ptr,w,&work),"face Cgetrf size");
            if(size_t(work)>size_t(max_width)*max_width)throw std::runtime_error("unexpected face LU workspace");
            workspace.reserve(work);
            checked(cusolverDnCgetrf(ctx.solver,w,w,a.ptr,w,workspace.ptr,piv.ptr,info.ptr),"face LU");
            int code=0;info.get(&code,1);
            if(code)throw std::runtime_error("singular face Schur complement");
            checked(cusolverDnCgetrs(ctx.solver,CUBLAS_OP_N,w,w,a.ptr,w,piv.ptr,sym.inverse.ptr,w,info.ptr),"face inverse");
            info.get(&code,1);
            if(code)throw std::runtime_error("invalid face inverse");
        }
        setup=seconds()-tic;
        std::cerr<<"face Schur "<<max_width<<" rows in "<<setup<<" s\n";
    }
    void apply(const float2* a,float2* z) {
        const double tic=seconds();
        const float2 one{1.f,0},zero{};
        for(const auto& sym:symbols) {
            const Face f=sym.f;
            const int w=2*f.count,k=f.columns();
            const dim3 grid((w+127)/128,k/2);
            face_coordinates<false><<<grid,128>>>(f,(const F*)a,nullptr,(F*)rhs.ptr,(F*)y.ptr);
            const float2 scale{f.scale,0};
            auto mul=[&](const float2* matrix,float2* src,float2* dst,float2 alpha,float2 beta) {
                checked(cublasCgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,w,k,w,&alpha,
                                     matrix,w,src,w,&beta,dst,w),"apply face block");
            };
            mul(sym.b.ptr,y.ptr,rhs.ptr,one,one);
            mul(sym.inverse.ptr,rhs.ptr,x.ptr,one,zero);
            mul(sym.d.ptr,x.ptr,y.ptr,scale,one);
            face_coordinates<true><<<grid,128>>>(f,nullptr,(F*)z,(F*)x.ptr,(F*)y.ptr);
        }
        checked(cudaDeviceSynchronize(),"Schur face updates");
        elapsed+=seconds()-tic;
    }
};
