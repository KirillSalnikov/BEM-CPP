// Right block Jacobi on patches of the triangular surface.
// Included inside prism::facets::mfree after Operator.
#pragma once
// A planar self term has no curl. After normalization its two equations
// are J-i D K=f and K+i s D J=g with the SAME 2b x 2b dyadic D, even
// for complex s. With t=sqrt(s), U=t J+i K and V=t J-i K this becomes
// (I-tD) U=t f+i g, (I+tD) V=t f-i g. This is purely local algebra.
// No rotation, reflection, or assumed pairing of patches is involved.
__device__ inline void coarse_pair(Layout g,int i,int j,float factor,F* sum);
template<bool joined=false>
__global__ void assemble_local(Layout g,const int* ids,int b,int base,int first,int end,F t,F* dst,int origin=0) {
    const int group=base+blockIdx.z,w=2*b;
    const int row=8*blockIdx.x+threadIdx.x,col=8*blockIdx.y+threadIdx.y;
    if(row>=b || col>=b)return;
    const int i=ids[group*b+row],j=ids[group*b+col];
    if(i>=0 && (i<first || i>=end))return;
    F* d=dst+size_t(2*(group-origin))*w*w+2*row+2*col*w;
    const F* src=nullptr;
    F temp[12]{};
    if(i>=0 && j>=0) {
        if constexpr(!joined) {
            const auto site=g.sites[i];
            for(int p=site.start;p<site.end;++p) {
                const auto s=g.intervals[p];
                if(s.slot>=0 || j<s.begin || j>=s.end)continue;
                src=g.saved+4*(size_t(-1-s.slot)+(j-s.begin));
                break;
            }
        }
        // Across an input edge use both actual frames and the complete near
        // record, including the curl terms. Outside it use the direct kernel.
        if(!src) {
            coarse_pair(g,i,j,1.f,temp);
            src=temp+8;
        }
    }
    for(int u=0;u<2;++u)for(int v=0;v<2;++v) {
        const F eye{float(row==col && u==v),0.f},a=src?t*src[2*u+v]:F{};
        F diagonal=eye;
        if constexpr(joined) {
            // In U,V coordinates the diagonal curl is (C+s*C')/2.
            // Omit the off-diagonal difference only in the right inverse.
            const int q=2*u+v;
            diagonal=eye-(temp[q]+g.mat.scale*temp[q+4])*.5f;
        }
        d[u+v*w]=diagonal-a;
        d[u+v*w+w*w]=diagonal+a;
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

// This storage is exclusive to the optional right inverse. The residual
// still uses the original direct operator, including the full near weights.
__global__ void pack_inverse(const float2* src,__half2* dst,int size,int* overflow) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=size)return;
    const auto a=src[i];
    if(!(fabsf(a.x)<=65504.f && fabsf(a.y)<=65504.f))atomicExch(overflow,1);
    else dst[i]=__floats2half2_rn(a.x,a.y);
}
template<int warps,bool paired=false>
__global__ void block_rhs(int width,const __half2* __restrict__ packed,
        const float2* __restrict__ rhs,float2* __restrict__ out,
        const float2* __restrict__ rhs2=nullptr,float2* __restrict__ out2=nullptr) {
    constexpr int rays=paired?2:1;
    const int group=blockIdx.y+gridDim.y*blockIdx.z;
    const int i=blockIdx.x*32+threadIdx.x;
    const int row=group*2*width+i,src=group*2*width;
    float4 acc[rays]{};
    #pragma unroll 4
    for(int j=threadIdx.y;j<width;j+=warps) {
        size_t k=(size_t(group)*width+j)*width+i;
        const auto a=__half22float2(packed[k]);
        #pragma unroll
        for(int ray=0;ray<rays;ray++) {
            const auto v=ray?rhs2:rhs;
            const float2 x=v[src+j],y=v[src+j+width];
            auto& t=acc[ray];
            t.x+=a.x*x.x;t.x-=a.y*x.y;
            t.y+=a.x*x.y;t.y+=a.y*x.x;
            t.z+=a.x*y.x;t.z-=a.y*y.y;
            t.w+=a.x*y.y;t.w+=a.y*y.x;
        }
    }
    __shared__ float4 accum[rays][warps][32];
    #pragma unroll
    for(int ray=0;ray<rays;ray++)accum[ray][threadIdx.y][threadIdx.x]=acc[ray];
    __syncthreads();
    if(threadIdx.y)return;
    #pragma unroll
    for(int ray=0;ray<rays;ray++) {
        auto& t=acc[ray];
        #pragma unroll
        for(int j=1;j<warps;j++){
            auto r=accum[ray][j][threadIdx.x];
            t.x+=r.x;t.y+=r.y;t.z+=r.z;t.w+=r.w;
        }
        auto dst=ray?out2:out;
        dst[row]={t.x,t.y};dst[row+width]={t.z,t.w};
    }
}
__global__ void copy_diagonal(float2* dst,const float2* src,int w,int size) {
    int r=blockIdx.x*32+threadIdx.x, c=blockIdx.y*8+threadIdx.y;
    if(r<size && c<size) {
        size_t k=size_t(blockIdx.z)*w*w+c*w+r;
        dst[k]=src[k];
    }
}

struct LocalBlocks {
    DeviceBuffer<int> ids;
    DeviceBuffer<float2> inverse,rhs,out;
    cublasHandle_t blas;
    int n,b,count;
    DeviceBuffer<__half2> packed;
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
    LocalBlocks(Operator& op,const Products& g,int block,cublasHandle_t handle,bool schur)
        :blas(handle),n(op.view.nodes),b(block),count(int(op.stats.blocks)) {
        const double tic=seconds();
        if(!count || (schur && count>65535) || size_t(count)*8*b>2147483392ULL)
            throw std::runtime_error("local block indexing limit exceeded");
        std::vector<int> order,starts,offsets;
        order.reserve(size_t(count)*b);
        auto append=[&](const auto& patch) {
            for(int j=0;j<patch.count;++j)order.push_back(patch.first+j);
        };
        auto finish=[&](int begin) {
            split(g,order,begin,int(order.size()),b);
            order.resize(((order.size()+b-1)/b)*b,-1);
        };
        if(!op.regions.empty()) {
            for(const auto& region:op.regions)if(!region.empty()) {
                const int begin=int(order.size());
                for(const auto& patch:region)append(patch);
                finish(begin);
            }
        } else for(const auto& tri:op.patches) {
            const int begin=int(order.size());
            starts.push_back(tri.first);offsets.push_back(begin/b);
            append(tri);
            finish(begin);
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
        if(schur) {
            if(op.stats.host)throw std::runtime_error("Schur blocks require resident near weights");
            packed.reserve(2*matrix*count);
        } else {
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
        }
        // Split a pair of planar systems into small pivoted leaves. The temporary
        // arrays are shared across chunks and the Arnoldi basis is still absent.
        const int chunk=op.block_batch;
        if(!chunk)throw std::logic_error("empty GMRES inverse batch");
        DeviceBuffer<float2> batch;
        if(schur)batch.reserve(matrix*chunk);
        DeviceBuffer<float2> temp;
        temp.reserve(matrix*chunk);
        // All Schur leaves in all chunks occupy the same diagonal slots.
        // Upload their addresses once. Reserve distinct LU and inverse
        // status arrays so no result can overwrite an earlier failure.
        int leaf=w;
        if(schur)while(leaf>64 && leaf%2==0)leaf/=2;
        const int leaves=w/leaf;
        const int checks=schur?2*leaves*chunk+1:chunk;
        // The smaller pivot array at a Schur leaf pays for the enlarged
        // address and status lists inside the original per-system allowance.
        if(size_t(checks+leaf*chunk)*sizeof(int)+size_t(leaves+1)*chunk*sizeof(float2*)>
           size_t(chunk)*((w+1)*sizeof(int)+2*sizeof(float2*)))
            throw std::logic_error("local inverse scratch exceeds plan");
        DeviceBuffer<float2*> ptr;
        std::vector<float2*> addresses((leaves+1)*chunk);
        DeviceBuffer<int> pivot,info;
        pivot.reserve(size_t(leaf)*chunk);info.reserve(checks);
        std::vector<int> code(checks);
        if(schur) {
            for(int i=0;i<chunk;++i) {
                addresses[i]=temp.ptr+matrix*i;
                for(int l=0;l<leaves;++l)
                    addresses[(1+l)*chunk+i]=batch.ptr+matrix*i+l*leaf*(w+1);
            }
            ptr.put(addresses.data(),addresses.size());
        }
        int position=0;
        // Keep the pivoted leaf batch close to saturation. For a split
        // inverse, the two halves use the same scratch after each GEMM.
        auto invert=[&](auto& rec,float2* dst,int size,int amount)->void {
            // For [[A,B],[C,D]], first invert A and S = D - C inv(A) B.
            // Recompute cheap GEMMs to keep only one scratch array live.
            if(schur && size>64 && size%2==0){
                const int m=size/2;
                auto *A=dst,*B=dst+m*w,*C=dst+m,*D=dst+m*w+m;
                float2* T=temp.ptr;
                const int stride=m*m;
                const float2 plus{1.f,0.f},minus{-1.f,0.f},zero{};
                auto product=[&](float2* x,float2* y,float2* z,float2 factor,float2 start){
                    const bool xs=x==T,ys=y==T,zs=z==T;
                    checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,m,m,m,
                           &factor,x,xs?m:w,xs?stride:matrix,y,ys?m:w,ys?stride:matrix,&start,z,
                           zs?m:w,zs?stride:matrix,amount),"local Schur update");
                };
                rec(rec,A,m,amount);                         // A <- inv(A)
                product(A,B,T,plus,zero);                    // T <- A^-1 B
                product(C,T,D,minus,plus);                   // S <- D - C T
                rec(rec,D,m,amount);                         // D <- inv(S)
                product(A,B,T,plus,zero);
                product(T,D,B,minus,zero);                   // B <- -A^-1 B S^-1
                product(C,A,T,plus,zero);
                product(B,T,A,minus,plus);                   // A <- A^-1 - B C A^-1
                product(D,T,C,minus,zero);                   // C <- -S^-1 C A^-1
                return;
            }
            if(!schur) {
                for(int i=0;i<amount;++i) {
                    addresses[i]=dst+matrix*i;
                    addresses[i+amount]=temp.ptr+matrix*i;
                }
                ptr.put(addresses.data(),2*amount);
            }
            if(schur && (size!=leaf || position>=leaves || dst!=batch.ptr+position*leaf*(w+1)))
                throw std::logic_error("invalid Schur diagonal slot");
            auto input=schur?ptr.ptr+(position+1)*chunk:ptr.ptr;
            auto output=schur?ptr.ptr:ptr.ptr+amount;
            int* status=info.ptr+2*position*amount;
            auto verify=[&] {
                info.get(code.data(),amount);
                for(int j=0;j<amount;++j)
                    if(code[j])throw std::runtime_error("singular local block in GMRES");
            };
            checked(cublasCgetrfBatched(blas,size,input,w,pivot.ptr,status,amount),"local LU");
            if(schur)status+=amount;
            else verify();
            checked(cublasCgetriBatched(blas,size,input,w,pivot.ptr,output,w,status,amount),
                    "local inverse");
            if(schur)++position;
            else verify();
            if(w==size)checked(cudaMemcpy(dst,temp.ptr,matrix*amount*sizeof(float2),
                                        cudaMemcpyDeviceToDevice),"store local GMRES inverse");
            else copy_diagonal<<<dim3((size+31)/32,(size+7)/8,amount),dim3(32,8)>>>(dst,temp.ptr,w,size);
        };
        for(int start=0;start<2*count;start+=chunk) {
            const int amount=std::min(chunk,2*count-start);
            if(!schur) {
                invert(invert,inverse.ptr+matrix*start,w,amount);
                continue;
            }
            // Both signs of each planar block stay in the same chunk.
            const int first=start/2;
            const dim3 grid((b+7)/8,(b+7)/8,amount/2);
            F* dst=reinterpret_cast<F*>(batch.ptr);
            if(op.regions.empty())
                assemble_local<false><<<grid,dim3(8,8)>>>(op.view,ids.ptr,b,first,0,n,root,dst,first);
            else assemble_local<true><<<grid,dim3(8,8)>>>(op.view,ids.ptr,b,first,0,n,root,dst,first);
            checked(cudaGetLastError(),"assemble Schur blocks");
            position=0;
            invert(invert,batch.ptr,w,amount);
            if(position!=leaves)throw std::logic_error("inconsistent Schur diagonal layout");
            const int last=2*leaves*amount;
            checked(cudaMemsetAsync(info.ptr+last,0,sizeof(int)),"reset Schur status");
            const int size=int(amount*matrix);
            pack_inverse<<<(size+255)/256,256>>>(batch.ptr,packed.ptr+matrix*start,size,info.ptr+last);
            checked(cudaGetLastError(),"pack Schur inverse");
            // The final chunk can be shorter. Check every LU and inverse
            // before the right inverse is ever applied.
            info.get(code.data(),last+1);
            for(int j=0;j<last;++j)
                if(code[j])throw std::runtime_error("singular local block in GMRES");
            if(code[last])throw std::runtime_error("Schur inverse outside FP16 range");
        }
        rhs.reserve(8*order.size());out.reserve(8*order.size());
        op.stats.block_setup=seconds()-tic;
    }
    void apply(const float2* a,float2* z) {
        const int w=2*b,size=2*w*count;
        const float2 one{1.f,0.f},zero{};
        local_fields<false><<<(size+255)/256,256>>>(n,b,size,ids.ptr,root,
                reinterpret_cast<const F*>(a),reinterpret_cast<F*>(rhs.ptr));
        if(packed.ptr) {
            constexpr int warps=8;
            block_rhs<warps><<<dim3(w/32,count,2),dim3(32,warps)>>>(w,packed.ptr,rhs.ptr,out.ptr);
        }
        else checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,w,2,w,
                &one,inverse.ptr,w,w*w,rhs.ptr,w,2*w,&zero,out.ptr,w,2*w,2*count),
                "apply local GMRES inverse");
        local_fields<true><<<(size+255)/256,256>>>(n,b,size,ids.ptr,half_inverse,
                reinterpret_cast<const F*>(out.ptr),reinterpret_cast<F*>(z));
        checked(cudaGetLastError(),"local GMRES fields");
    }
};
