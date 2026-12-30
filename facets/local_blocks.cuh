// Right block Jacobi on planar patches of the triangular surface.
// Included inside prism::facets::mfree after Operator.
#pragma once
// A planar self term has no curl. After normalization its two equations
// are J-i D K=f and K+i s D J=g with the SAME 2b x 2b dyadic D, even
// for complex s. With t=sqrt(s), U=t J+i K and V=t J-i K this becomes
// (I-tD) U=t f+i g, (I+tD) V=t f-i g. This is purely local algebra.
// No rotation, reflection, or assumed pairing of patches is involved.
__device__ inline void coarse_pair(Layout g,int i,int j,float factor,F* sum);
__global__ void assemble_local(Layout g,const int* ids,int b,int base,int first,int end,F t,F* dst) {
    const int group=base+blockIdx.z,w=2*b;
    const int row=8*blockIdx.x+threadIdx.x,col=8*blockIdx.y+threadIdx.y;
    if(row>=b || col>=b)return;
    const int i=ids[group*b+row],j=ids[group*b+col];
    if(i>=0 && (i<first || i>=end))return;
    F* d=dst+size_t(2*group)*w*w+2*row+2*col*w;
    const F* src=nullptr;
    F temp[12]{};
    if(i>=0 && j>=0) {
        const auto site=g.sites[i];
        // All triangles in a block share a planar parent.
        for(int p=site.start;p<site.end;++p) {
            const auto s=g.intervals[p];
            if(s.slot>=0 || j<s.begin || j>=s.end)continue;
            src=g.saved+4*(size_t(-1-s.slot)+(j-s.begin));
            break;
        }
        // The two nodes can belong to different children of the same
        // face. Outside their near interval take the direct dyadic in
        // the actual source and test frames, exactly as for R A P.
        if(!src) {
            coarse_pair(g,i,j,1.f,temp);
            src=temp+8;
        }
    }
    for(int u=0;u<2;++u)for(int v=0;v<2;++v) {
        const F eye{float(row==col && u==v),0.f},a=src?t*src[2*u+v]:F{};
        d[u+v*w]=eye-a;
        d[u+v*w+w*w]=eye+a;
    }
}

template<bool scatter>
__global__ void local_fields(int n,int b,int size,const int* ids,F factor,const F* src,F* dst) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=size)return;
    const int group=t/(4*b),p=t/(2*b)%2,id=ids[group*b+t/2%b];
    const int k=4*(id+p*n)+t%2,pos=group*8*b+t%(4*b);
    if constexpr(scatter) {
        if(id>=0) {
            const F u=src[pos],v=src[pos+4*b];
            dst[k]=factor*(u+v);
            dst[k+2]=(v-u).times_i()*.5f;
        }
    } else {
        const F j=id>=0?factor*src[k]:F{},m=id>=0?src[k+2].times_i():F{};
        dst[pos]=j+m;dst[pos+4*b]=j-m;
    }
}

struct LocalBlocks {
    DeviceBuffer<int> ids;
    DeviceBuffer<float2> inverse,rhs,out;
    cublasHandle_t blas;
    int n,b,count;
    F root,half_inverse;

    // Median cuts keep neighbours together even on skinny nonuniform rules.
    static void split(const Products& g,std::vector<int>& list,int lo,int hi,int b) {
        if(hi-lo<=b)return;
        auto coord=[&](int i,int axis) {
            const auto& r=g.points[i].r;
            return axis==0?r.x:axis==1?r.y:r.z;
        };
        int axis=0;
        double span=-1.;
        for(int a=0;a<3;++a) {
            auto bounds=std::minmax_element(list.begin()+lo,list.begin()+hi,
                [&](int i,int j){return coord(i,a)<coord(j,a);});
            double length=coord(*bounds.second,a)-coord(*bounds.first,a);
            if(length>span) {span=length;axis=a;}
        }
        const int mid=lo+b*((hi-lo+b-1)/b/2);
        std::nth_element(list.begin()+lo,list.begin()+mid,list.begin()+hi,[&](int i,int j) {
            const double x=coord(i,axis),y=coord(j,axis);
            return x==y?i<j:x<y;
        });
        split(g,list,lo,mid,b);split(g,list,mid,hi,b);
    }
    LocalBlocks(Operator& op,const Products& g,int block,cublasHandle_t handle)
        :blas(handle),n(op.view.nodes),b(block),count(int(op.stats.blocks)) {
        const double tic=seconds();
        if(!count || size_t(count)*8*b>2147483392ULL)
            throw std::runtime_error("local block indexing limit exceeded");
        std::vector<int> order,starts,offsets;
        order.reserve(size_t(count)*b);
        for(const auto& tri:op.patches) {
            const int begin=int(order.size());
            starts.push_back(tri.first);offsets.push_back(begin/b);
            for(int j=0;j<tri.count;++j)order.push_back(tri.first+j);
            split(g,order,begin,int(order.size()),b);
            order.resize(((order.size()+b-1)/b)*b,-1);
        }
        offsets.push_back(count);
        if(order.size()!=size_t(count)*b)throw std::logic_error("inconsistent GMRES blocks");
        ids.put(order.data(),order.size());
        const int w=2*b;
        const size_t matrix=size_t(w)*w;
        const auto v=op.view.mat.scale;
        const auto t=std::sqrt(Z(v.x,v.y)),u=.5/t;
        if(!std::isfinite(std::abs(t)) || !std::isfinite(std::abs(u)))
            throw std::runtime_error("invalid local GMRES scaling");
        root={float(t.real()),float(t.imag())};half_inverse={float(u.real()),float(u.imag())};
        inverse.reserve(2*matrix*count);
        for(const auto& band:op.bands) {
            Layout local=op.view;
            if(band.offset>=op.resident) {
                auto* dst=op.saved.ptr+4*op.resident;
                const auto* src=op.host.get()+4*(band.offset-op.resident);
                checked(cudaMemcpy(dst,src,band.items*4*sizeof(float2),cudaMemcpyHostToDevice),
                        "upload local GMRES coefficients");
                local.saved=reinterpret_cast<F*>(dst);
            }
            // A band may split a patch. Only write rows in this band.
            int base=offsets[std::upper_bound(starts.begin(),starts.end(),band.first)-starts.begin()-1];
            const int stop=offsets[std::lower_bound(starts.begin(),starts.end(),band.end)-starts.begin()];
            while(base<stop) {
                const int groups=std::min(65535,stop-base);
                assemble_local<<<dim3((b+7)/8,(b+7)/8,groups),dim3(8,8)>>>
                    (local,ids.ptr,b,base,band.first,band.end,root,reinterpret_cast<F*>(inverse.ptr));
                checked(cudaGetLastError(),"assemble local GMRES blocks");
                base+=groups;
            }
        }
        // A second full matrix would halve the usable device budget.
        // Invert small batches and recycle at most 32 MiB of coefficient space.
        const int chunk=std::min(2*count,int((32ULL<<20)/(matrix*sizeof(float2))));
        DeviceBuffer<float2> temp;
        temp.reserve(matrix*chunk);
        DeviceBuffer<float2*> ptr;
        std::vector<float2*> addresses(2*chunk);
        DeviceBuffer<int> pivot,info;
        pivot.reserve(size_t(w)*chunk);info.reserve(chunk);
        std::vector<int> code(chunk);
        for(int start=0;start<2*count;start+=chunk) {
            const int amount=std::min(chunk,2*count-start);
            for(int i=0;i<amount;++i) {
                addresses[i]=inverse.ptr+matrix*(start+i);
                addresses[i+amount]=temp.ptr+matrix*i;
            }
            ptr.put(addresses.data(),2*amount);
            auto verify=[&] {
                info.get(code.data(),amount);
                for(int j=0;j<amount;++j)
                    if(code[j])throw std::runtime_error("singular local block in GMRES");
            };
            checked(cublasCgetrfBatched(blas,w,ptr.ptr,w,pivot.ptr,info.ptr,amount),"local LU");
            verify();
            checked(cublasCgetriBatched(blas,w,ptr.ptr,w,pivot.ptr,ptr.ptr+amount,w,info.ptr,amount),
                    "local inverse");
            verify();
            checked(cudaMemcpy(inverse.ptr+matrix*start,temp.ptr,matrix*amount*sizeof(float2),
                               cudaMemcpyDeviceToDevice),"store local GMRES inverse");
        }
        rhs.reserve(8*order.size());out.reserve(8*order.size());
        op.stats.block_setup=seconds()-tic;
    }
    void apply(const float2* a,float2* z) {
        const int w=2*b,size=2*w*count;
        const float2 one{1.f,0.f},zero{};
        local_fields<false><<<(size+255)/256,256>>>(n,b,size,ids.ptr,root,
                reinterpret_cast<const F*>(a),reinterpret_cast<F*>(rhs.ptr));
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,w,2,w,
                &one,inverse.ptr,w,w*w,rhs.ptr,w,2*w,&zero,out.ptr,w,2*w,2*count),
                "apply local GMRES inverse");
        local_fields<true><<<(size+255)/256,256>>>(n,b,size,ids.ptr,half_inverse,
                reinterpret_cast<const F*>(out.ptr),reinterpret_cast<F*>(z));
        checked(cudaGetLastError(),"local GMRES fields");
    }
};
