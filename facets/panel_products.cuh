// Ragged, batched products of triangle tensors with BOTH currents of BOTH
// incident polarizations. A tile has 8 targets sharing one source interval.
// Weights retain their native FP32 layout for every exact product. Packing
// and scattering on the fly avoids a second dense copy or one BLAS launch
// per triangle. Included inside prism::facets::mfree.
#pragma once
struct Tile {int row[8];};
struct TileRange {int first=0,stop=0,start_row=0,end_row=0;};
static_assert(sizeof(Tile)==32 && sizeof(__half2)==4);

__global__ void compress_weights(Layout g,__half2* half_weights,float* scales,int begin,int end) {
    const int idx=begin+blockIdx.x*blockDim.y+threadIdx.y,lane=threadIdx.x;
    if(idx>=end)return;
    const auto s=g.intervals[idx];
    const size_t addr=4*size_t(s.slot<0?-1-s.slot:s.slot);
    const int count=(s.slot<0?4:12)*(s.end-s.begin);
    float h=0.f;
    for(int k=lane;k<count;k+=32) {
        const F a=g.saved[addr+k];
        h=fmaxf(h,fmaxf(fabsf(a.x),fabsf(a.y)));
    }
    for(int d=16;d;d/=2)h=fmaxf(h,__shfl_xor_sync(0xffffffff,h,d));
    const int shift=h>0.f?max(-120,min(120,14-ilogbf(h))):0;
    if(!lane)scales[idx]=ldexpf(1.f,-shift);
    const float factor=ldexpf(1.f,shift);
    for(int k=lane;k<count;k+=32) {
        const F a=g.saved[addr+k];
        half_weights[addr+k]=__floats2half2_rn(a.x*factor,a.y*factor);
    }
}

struct PanelView {
    const Tile* tiles;
    const __half2* compressed;
    const float* scales;
    F* partial;
    template<bool small>
    __device__ __forceinline__ F load(const F* a,size_t i)const {
        if constexpr(small) {
            const float2 v=__half22float2(compressed[i]);
            return {v.x,v.y};
        }
        return a[i];
    }
};

__device__ __forceinline__ F four_sum(F v) {
    #pragma unroll
    for(int d=2;d;d/=2) {
        v.x+=__shfl_xor_sync(0xffffffff,v.x,d);
        v.y+=__shfl_xor_sync(0xffffffff,v.y,d);
    }
    return v;
}

// FP32 micro-GEMM. Four lanes share each pair of target components.
// Hold the complex outputs in registers until the entire panel is consumed.
template<bool small,bool flat>
__device__ void panel_gemm(Layout g,PanelView p,const F* in,int row,Range ref) {
    const int lane=threadIdx.x%4;
    F a[2][4]{};
    const int at=row<0?0:g.intervals[row].slot;
    const size_t offset=row<0?0:4*size_t(flat?-1-at:at);
    if(row>=0)for(int k=lane;k<ref.end-ref.begin;k+=4) {
        const size_t base=offset+(flat?4:12)*k;
        #pragma unroll
        for(int u=0;u<2;++u) {
            #pragma unroll
            for(int v=0;v<2;++v) {
                const int t=2*u+v;
                const F d=p.load<small>(g.saved,base+(flat?0:8)+t).times_i();
                const F c=flat?F{}:p.load<small>(g.saved,base+t);
                const F cc=flat?F{}:p.load<small>(g.saved,base+t+4);
                #pragma unroll
                for(int h=0;h<2;++h) {
                    const F* b=in+4*(ref.begin+k+h*g.nodes)+v;
                    a[h][u]=a[h][u]-d*b[2]-c*b[0];
                    a[h][u+2]=a[h][u+2]+d*b[0]-cc*b[2];
                }
            }
        }
    }
    const float scale=small && row>=0?p.scales[row]:1.f;
    #pragma unroll
    for(int h=0;h<2;++h) {
        #pragma unroll
        for(int i=0;i<4;++i) {
            const F v=four_sum(a[h][i]);
            if(!lane && row>=0)p.partial[size_t(8)*row+4*h+i]=v*scale;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned tf(float v) {
    unsigned z;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(z) : "f"(v));
    return z;
}
struct TileProduct {
    float a[4]{},b[4]{};
    __device__ __forceinline__ void add(F c0,F c1,F c2,F c3,unsigned x,unsigned y) {
        // TF32 A times real and imaginary parts of the four current columns.
        // PTX m16n8k8: lanes in each quartet own one row in each half.
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3])
                     : "r"(tf(c0.x)),"r"(tf(c1.x)),"r"(tf(c2.x)),"r"(tf(c3.x)),"r"(x),"r"(y));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(b[0]),"+f"(b[1]),"+f"(b[2]),"+f"(b[3])
                     : "r"(tf(c0.y)),"r"(tf(c1.y)),"r"(tf(c2.y)),"r"(tf(c3.y)),"r"(x),"r"(y));
    }
    __device__ __forceinline__ F result(int u)const {
        return {a[2*u]-b[2*u+1],a[2*u+1]+b[2*u]};
    }
};

template<bool small,bool flat>
__device__ void panel_tf32(Layout g,PanelView p,const F* in,int row,Range ref) {
    const int group=threadIdx.x/4,col=threadIdx.x%4,node=col/2,v=col%2;
    const int at= row<0?0:g.intervals[row].slot;
    const size_t offset=row<0?0:4*size_t(flat?-1-at:at);
    // Columns 0,1 and 2,3 represent Re,Im of J for h=0 and h=1.
    // The following two pairs represent K. Reuse the same matrix for both.
    const int input=4*((group/2%2)*g.nodes+ref.begin)+2*(group/4)+v;
    TileProduct d,c,cc;
    for(int k=0;k<ref.end-ref.begin;k+=4) {
        unsigned x[2];
        F vals[3][4];
        #pragma unroll
        for(int side=0;side<2;++side) {
            const int j=k+node+2*side;
            const bool valid=j<ref.end-ref.begin;
            const F t=valid?in[input+4*j]:F{};
            x[side]=tf(group%2?t.y:t.x);
            const size_t base=offset+(flat?4:12)*j+v;
            #pragma unroll
            for(int u=0;u<2;++u) {
                #pragma unroll
                for(int l=0;l<(flat?1:3);++l)
                    vals[l][2*side+u]=valid && row>=0?p.load<small>(g.saved,base+2*u+4*l):F{};
            }
        }
        constexpr int z=flat?0:2;
        d.add(vals[z][0],vals[z][1],vals[z][2],vals[z][3],x[0],x[1]);
        if constexpr(!flat) {
            c.add(vals[0][0],vals[0][1],vals[0][2],vals[0][3],x[0],x[1]);
            cc.add(vals[1][0],vals[1][1],vals[1][2],vals[1][3],x[0],x[1]);
        }
    }
    const float scale=small && row>=0?p.scales[row]:1.f;
    #pragma unroll
    for(int u=0;u<2;++u) {
        const F own=d.result(u).times_i();
        const F pair{__shfl_xor_sync(0xffffffff,own.x,2),__shfl_xor_sync(0xffffffff,own.y,2)};
        const F curl=flat?F{}:(col<2?c.result(u):cc.result(u));
        const F out=pair*(col<2?-1.f:1.f)-curl;
        if(row>=0)p.partial[size_t(8)*row+4*(col%2)+2*(col/2)+u]=out*scale;
    }
}
#endif

template<bool small,bool tensor>
__global__ void panel_products(Layout g,PanelView p,const F* in,int first,int end) {
    const int tile=first+blockIdx.x*blockDim.y+threadIdx.y;
    if(tile>=end)return;
    const int row=p.tiles[tile].row[threadIdx.x/4];
    const auto ref=g.intervals[p.tiles[tile].row[0]];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr(tensor) {
        if(ref.slot<0)panel_tf32<small,true>(g,p,in,row,ref);
        else panel_tf32<small,false>(g,p,in,row,ref);
    } else
#endif
    {
        if(ref.slot<0)panel_gemm<small,true>(g,p,in,row,ref);
        else panel_gemm<small,false>(g,p,in,row,ref);
    }
}

__global__ void reduce_products(Layout g,const F* in,F* out,const F* partial,int first,int end) {
    const int i=first+blockDim.y*blockIdx.x+threadIdx.y,k=threadIdx.x;
    if(i>=end)return;
    const auto site=g.sites[i];
    F a{};
    for(int p=site.start;p<site.end;++p)a=a+partial[size_t(8)*p+k];
    const int addr=4*(i+k/4*g.nodes)+k%4;
    const F y=out[addr]+a;
    out[addr]=in[addr]+(k%4>=2?g.mat.scale*y:y);
}

struct PanelProducts {
    DeviceBuffer<Tile> tiles;
    DeviceBuffer<F> partial;
    DeviceBuffer<__half2> compact;
    DeviceBuffer<float> scales;
    std::vector<Tile> list;
    int mode=0;
    bool small()const{return mode>=3;}
    size_t plan(int choice,size_t ranges,size_t bytes) {
        if(!choice)return 0;
        mode=choice;
        if(choice==2 || choice==4) {
            cudaFuncAttributes attr{};
            checked(cudaFuncGetAttributes(&attr,panel_products<false,true>),"tensor product architecture");
            if(attr.binaryVersion<80 || (attr.ptxVersion && attr.ptxVersion<80))
                throw std::invalid_argument("TF32 panels need a CUDA build for sm_80 or newer");
        }
        // At most one tile per interval. Allocate the exact count below.
        return (sizeof(Tile)+8*sizeof(F))*ranges+(small()?bytes/2+sizeof(float)*ranges:0);
    }
    TileRange append(std::vector<int>& last,const std::vector<std::vector<mapped::JobPair>>& near,
                     int first,int end,int row) {
        TileRange desc{int(list.size()),0,row,0};
        std::fill(last.begin(),last.end(),-1);
        for(int i=first;i<end;++i)for(const auto& job:near[i]) {
            int& tail=last[2*job.patch+int(job.slot<0)];
            if(tail<0) {
                tail=int(list.size());
                list.push_back({{-1,-1,-1,-1,-1,-1,-1,-1}});
            }
            auto& t=list[tail];
            int k=0;
            while(t.row[k]>=0)++k;
            t.row[k]=row++;
            if(k==7)tail=-1;
        }
        desc.stop=int(list.size());desc.end_row=row;
        return desc;
    }
    void allocate(size_t ranges,size_t bytes) {
        tiles.put(list.data(),list.size());
        std::vector<Tile>().swap(list);
        partial.reserve(8*ranges);
        if(small()) {
            compact.reserve(bytes/sizeof(float2));
            scales.reserve(ranges);
        }
    }
    void pack(Layout g,size_t offset,TileRange r) {
        compress_weights<<<(r.end_row-r.start_row+3)/4,dim3(32,4)>>>
            (g,compact.ptr+4*offset,scales.ptr,r.start_row,r.end_row);
        checked(cudaGetLastError(),"compress panel coefficients");
    }
    void multiply(Layout g,size_t offset,TileRange r,int first,int end,const F* x,F* y) {
        PanelView p{tiles.ptr,small()?compact.ptr+4*offset:nullptr,scales.ptr,partial.ptr};
        const dim3 threads(32,4);
        const int blocks=(r.stop-r.first+3)/4;
        if(mode==1)panel_products<false,false><<<blocks,threads>>>(g,p,x,r.first,r.stop);
        if(mode==2)panel_products<false,true><<<blocks,threads>>>(g,p,x,r.first,r.stop);
        if(mode==3)panel_products<true,false><<<blocks,threads>>>(g,p,x,r.first,r.stop);
        if(mode==4)panel_products<true,true><<<blocks,threads>>>(g,p,x,r.first,r.stop);
        reduce_products<<<(end-first+15)/16,dim3(8,16)>>>(g,x,y,partial.ptr,first,end);
        checked(cudaGetLastError(),"batched panel products");
    }
};
