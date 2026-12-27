// Fixed right block Jacobi on quadrant patches. A paired patch and its
// involutive image have diagonal blocks D and cross blocks B in the pulled
// back frame. The symmetric and antisymmetric solves use D+B and D-B.
// All other images then reuse these same inverses.
#pragma once
struct PatchPair {
    int first,other;
};
__device__ inline float signature(int image,int component) {
    return (component==1||component==2)?(image>=12?-1.f:1.f):(image%2?-1.f:1.f);
}

// Return the exact column of the local, jump-scaled operator on the panel
// quadrature. Called before subtracting the far point rule from its weights.
__device__ void submatrix(int i,int j,const DeviceSite* points,const DeviceImage* rows,
                          const float* real,int n,double m,F* block,int pitch,float factor) {
    const auto& p=points[j%n];
    const int g=j/n;
    const auto& a=rows[18*i+3*(g/2%6)+(p.cap?(g>=12?2:1):0)];
    const V d{a.pos.x-(g%2?-p.r.x:p.r.x),a.pos.y-(p.cap?p.v:(g>=12?-p.r.z:p.r.z)),a.pos.z};
    double r[12]{},t[12];
    kernel<true>(t,m,a.axes,d,p.area);
    if(a.stride) {
        const float* w=real+a.off+a.stride*p.id[2*(g%2)+(g>=12)];
        if(a.stride==3) {
            for(int u=0;u<2;++u)for(int v=0;v<2;++v)
                r[8+2*u+v]=a.axes.a[u]*w[v]+a.axes.b[u]*w[v+1];
        } else for(int k=0;k<12;k++)r[k]=w[k];
    } else kernel<false>(r,m,a.axes,d,p.area);
    const float scale=float(2./(1.+m*m));
    for(int u=0;u<2;u++)for(int v=0;v<2;v++) {
        const int c=2*u+v;
        const float weight=factor*((v&&p.cap&&g>=12)?-1.f:1.f);
        const float e=weight*signature(g,v),h=weight*signature(g,v+2);
        F* a0=block+u+pitch*v;
        auto get=[&](int k) {return F{float(r[c+k]),float(t[c+k])};};
        *a0=*a0-get(0)*e;
        a0[2+2*pitch]=a0[2+2*pitch]-get(4)*(h*scale);
        a0[2*pitch]=a0[2*pitch]-get(8).times_i()*h;
        a0[2]=a0[2]+get(8).times_i()*(e*scale);
    }
}
__global__ void assemble_submatrices(int n,double m,const DeviceSite* pts,const DeviceImage* rows,
                                     const float* real,const int* ids,const int* partner,int b,
                                     int pieces,F* blocks) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockDim.y*blockIdx.y+threadIdx.y;
    if(i>=b || j>=b)return;
    const int k=blockIdx.z/pieces,src=ids[k*b+j],target=ids[k*b+i];
    const int pitch=4*b;
    F* p=blocks+size_t(blockIdx.z)*pitch*pitch+4*i+4*j*pitch;
    for(int x=0;x<4;x++)for(int y=0;y<4;y++)p[x+y*pitch]={float(i==j&&x==y),0.f};
    if(target<0 || src<0)return;
    submatrix(target,src,pts,rows,real,n,m,p,pitch,1.f);
    if(pieces==2)submatrix(target,src+partner[k]*n,pts,rows,real,n,m,p,pitch,blockIdx.z%2?-1.f:1.f);
}

template<bool scatter>
__global__ void patch_frames(int n,int width,int pieces,int total,const int* ids,
                             const PatchPair* images,F* field,F* dense) {
    const int idx=blockDim.x*blockIdx.x+threadIdx.x;
    if(idx>=total)return;
    const int comp=idx%4,h=idx/4%2,col=idx/8%width;
    const int batch=idx/(8*width),r=batch%(24/pieces),k=batch/(24/pieces);
    const int j=ids[width*k+col];
    const auto q=images[batch];
    const int a=4*(j+n*(q.first+24*h))+comp,b=4*(j+n*(q.other+24*h))+comp;
    const size_t addr=size_t(8)*24*width*k+4*width*(2*r+h)+4*col+comp;
    const size_t odd=addr+size_t(8)*12*width;
    if(j<0) {
        if(!scatter) {
            dense[addr]={};
            if(pieces==2)dense[odd]={};
        }
        return;
    }
    const float sign=signature(q.first,comp),ref=signature(q.other,comp);
    if constexpr(scatter) {
        F x=dense[addr];
        if(pieces==1)field[a]=x*sign;
        else {
            const F y=dense[odd];
            field[a]=(x+y)*(.5f*sign);field[b]=(x-y)*(.5f*ref);
        }
    } else {
        const F x=field[a]*sign;
        if(pieces==1)dense[addr]=x;
        else {
            const F y=field[b]*ref;
            dense[addr]=x+y;dense[odd]=x-y;
        }
    }
}

struct BlockSolve {
    DeviceBuffer<int> ids;
    DeviceBuffer<PatchPair> images;
    DeviceBuffer<float2> inverse,rhs,out;
    cublasHandle_t blas;
    int n,b,pieces,count;
    double setup=0.,elapsed=0.;
    size_t bytes=0,peak=0;
    // Divide the actual surface by median cuts, preserving each quadrant.
    static void partition(const Mesh& mesh,std::vector<int>& list,int lo,int hi,int b) {
        if(hi-lo<=b)return;
        auto eval=[&](int j,bool x){const auto& p=mesh.points[j];return x?p.r.x:p.v;};
        auto span=[&](bool x) {
            auto bounds=std::minmax_element(list.begin()+lo,list.begin()+hi,
                    [&](int a,int t){return eval(a,x)<eval(t,x);});
            return eval(*bounds.second,x)-eval(*bounds.first,x);
        };
        bool x=span(true)>span(false);
        int mid=lo+b*((hi-lo+b-1)/b/2);
        std::nth_element(list.begin()+lo,list.begin()+mid,list.begin()+hi,[&](int a,int t){
            double l=eval(a,x),r=eval(t,x);
            return l==r?a<t:l<r;
        });
        partition(mesh,list,lo,mid,b);partition(mesh,list,mid,hi,b);
    }
    BlockSolve(const Mesh& mesh,double index,const DeviceSite* pts,const std::vector<DeviceImage>& raw,
               const float* weights,cublasHandle_t handle,int block,int pairing,size_t budget)
        :blas(handle),n(mesh.n),b(block),pieces(pairing?2:1) {
        const double tic=seconds();
        std::vector<int> order,peer;
        std::vector<PatchPair> groups;
        for(bool cap:{false,true}) {
            const int begin=int(order.size());
            for(int i=0;i<n;i++)if(mesh.points[i].cap==cap)order.push_back(i);
            partition(mesh,order,begin,int(order.size()),b);
            order.resize(((order.size()+b-1)/b)*b,-1);
            const int other=pairing==1?(cap?12:6):pairing==2?1:0;
            for(int a=begin;a<int(order.size());a+=b) {
                peer.push_back(other);
                for(int q=0;q<24;q++) {
                    const int u=Orbit{1}(q,other);
                    if(q<=u)groups.push_back({q,u});
                }
            }
        }
        count=int(peer.size())*pieces;
        const int width=4*b;
        const size_t matrix=size_t(width)*width,columns=48/pieces;
        const size_t batch=matrix*count,fields=size_t(4)*order.size()*48;
        if(groups.size()!=peer.size()*24/pieces)throw std::logic_error("incomplete patch group");
        bytes=(batch+2*fields)*sizeof(float2)+order.size()*sizeof(int)+groups.size()*sizeof(PatchPair);
        peak=bytes+batch*sizeof(float2)+raw.size()*sizeof(DeviceImage)+
            count*((width+2)*sizeof(int)+2*sizeof(float2*));
        if(peak>budget)
            throw std::runtime_error("insufficient memory for the native block preconditioner");
        ids.put(order.data(),order.size());images.put(groups.data(),groups.size());
        DeviceBuffer<int> opposites;
        opposites.put(peer.data(),peer.size());
        DeviceBuffer<DeviceImage> rows;
        rows.put(raw.data(),raw.size());
        DeviceBuffer<float2> a;
        a.reserve(batch);
        assemble_submatrices<<<dim3((b+7)/8,(b+7)/8,count),dim3(8,8)>>>(n,index,pts,rows.ptr,weights,
                            ids.ptr,opposites.ptr,b,pieces,reinterpret_cast<F*>(a.ptr));
        checked(cudaGetLastError(),"build block Jacobi");
        inverse.reserve(batch);
        DeviceBuffer<float2*> ptr;
        std::vector<float2*> addresses(2*count);
        for(int i=0;i<count;i++) {
            addresses[i]=a.ptr+matrix*i;
            addresses[i+count]=inverse.ptr+matrix*i;
        }
        ptr.put(addresses.data(),addresses.size());
        DeviceBuffer<int> pivot,info;
        pivot.reserve(size_t(width)*count);info.reserve(count);
        auto verify=[&] {
            std::vector<int> code(count);info.get(code.data(),count);
            for(int f:code)if(f)throw std::runtime_error("singular local block in GMRES");
        };
        checked(cublasCgetrfBatched(blas,width,ptr.ptr,width,pivot.ptr,info.ptr,count),"local LU");
        verify();
        checked(cublasCgetriBatched(blas,width,ptr.ptr,width,pivot.ptr,ptr.ptr+count,width,info.ptr,count),
                "local inverse");
        verify();
        rhs.reserve(fields);out.reserve(fields);
        if(fields!=size_t(width)*columns*count)throw std::logic_error("block Jacobi layout");
        setup=seconds()-tic;
        std::cerr<<"right blocks "<<count<<" x "<<width<<" setup "<<setup<<" s\n";
    }
    void apply(const float2* a,float2* z) {
        const double t=seconds();
        const int width=4*b,columns=48/pieces;
        const int size=8*b*int(images.capacity);
        const float2 one{1.f,0.f},zero{};
        patch_frames<false><<<(size+255)/256,256>>>(n,b,pieces,size,ids.ptr,images.ptr,
            reinterpret_cast<F*>(const_cast<float2*>(a)),reinterpret_cast<F*>(rhs.ptr));
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,width,columns,width,
                    &one,inverse.ptr,width,width*width,rhs.ptr,width,width*columns,&zero,
                    out.ptr,width,width*columns,count),"apply patch inverses");
        patch_frames<true><<<(size+255)/256,256>>>(n,b,pieces,size,ids.ptr,images.ptr,
            reinterpret_cast<F*>(z),reinterpret_cast<F*>(out.ptr));
        checked(cudaDeviceSynchronize(),"patch transitions");
        elapsed+=seconds()-t;
    }
};
