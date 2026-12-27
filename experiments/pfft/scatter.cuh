#pragma once
#include <climits>

// Invert the node -> grid incidence once. Each CUDA block owns a 4^3
// cube, so all six or twelve complex channels can be accumulated without atomics.
// Storage is proportional to the number of touched cubes, not w^3 per
// node. The same 1-D interpolation weights are used for both transfers.
struct ScatterList {
    std::vector<int> begin, ids;
    void build(const int *m, int n, int w, const int *origins) {
        const int nx=(m[0]+3)/4, ny=(m[1]+3)/4, nz=(m[2]+3)/4;
        const size_t count=size_t(nx)*ny*nz;
        std::vector<int> cursor(count);
        auto visit=[&](auto put) {
            for(int i=0;i<n;++i) {
                const int *r=origins+3*i;
                for(int x=r[0]/4;x<=(r[0]+w-1)/4;++x)
                    for(int y=r[1]/4;y<=(r[1]+w-1)/4;++y)
                        for(int z=r[2]/4;z<=(r[2]+w-1)/4;++z)
                            put((x*ny+y)*nz+z,i);
            }
        };
        visit([&](int k,int){++cursor[k];});
        begin.resize(count+1);
        for(size_t k=0;k<count;k++) {
            if(cursor[k]>INT_MAX-begin[k])throw std::runtime_error("pFFT scatter list too large");
            begin[k+1]=begin[k]+cursor[k];
            cursor[k]=begin[k];
        }
        ids.resize(begin[count]);
        visit([&](int k,int i){ids[cursor[k]++]=i;});
    }
};

// Load a tile of sources into shared memory. The angular channels are
// independent, but their weights and padded-grid addresses are identical.
template<int pols>
__global__ void scatter_grid(C* grid, const C* field, const int3* origin,
                             const float* weight, int n, int w,
                             int mx, int my, int mz, size_t pitch,
                             const int* begin, const int* ids) {
    constexpr int batch=64;
    const int first=begin[blockIdx.x],last=begin[blockIdx.x+1];
    if(first==last)return;
    const int ny=(my+3)/4,nz=(mz+3)/4;
    const int t=threadIdx.x, x=4*(blockIdx.x/(ny*nz)), y=4*(blockIdx.x/nz%ny), z=4*(blockIdx.x%nz);
    const int u=t/16,v=t/4%4,s=t%4;
    __shared__ float factor[3][batch][4];
    __shared__ float4 src[3*pols][batch];
    float4 acc[3*pols]{};
    for(int base=first;base<last;base+=batch) {
        if(base+t<last) {
            const int i=ids[base+t];
            const int3 r=origin[i];
            const int shift[3]={x-r.x,y-r.y,z-r.z};
            const float* a=weight+size_t(i)*3*w;
            #pragma unroll
            for(int j=0;j<3;j++) {
                #pragma unroll
                for(int k=0;k<4;k++) {
                    const int col=shift[j]+k;
                    factor[j][t][k]=(col>=0 && col<w)?a[j*w+col]:0.f;
                }
            }
            #pragma unroll
            for(int p=0;p<3*pols;p++)
                src[p][t]=reinterpret_cast<const float4*>(field)[3*(i+n*(p/3))+p%3];
        }
        __syncthreads();
        const int count=min(batch,last-base);
        for(int i=0;i<count;i++) {
            float c=factor[0][i][u]*factor[1][i][v]*factor[2][i][s];
            #pragma unroll
            for(int p=0;p<3*pols;p++) {
                float4 f=src[p][i];
                acc[p].x+=c*f.x;acc[p].y+=c*f.y;
                acc[p].z+=c*f.z;acc[p].w+=c*f.w;
            }
        }
        __syncthreads();
    }
    if(x+u>=mx || y+v>=my || z+s>=mz)return;
    const size_t pos=(size_t(x+u)*my+y+v)*mz+z+s;
    #pragma unroll
    for(int k=0;k<3*pols;k++) {
        grid[pos+2*k*pitch]=C{acc[k].x,acc[k].y};
        grid[pos+(2*k+1)*pitch]=C{acc[k].z,acc[k].w};
    }
}

// Each cube reads its fields just once. Contract the three interpolation
// factors in succession, accumulating a single vector per cube and node.
template<int pols>
__global__ void gather_grid(const C* grid,C* field,const int3* origin,
                            const float* weight,int n,int w,
                            int mx,int my,int mz,size_t pitch,
                            const int* begin,const int* ids) {
    const int first=begin[blockIdx.x],last=begin[blockIdx.x+1];
    if(first==last)return;
    const int ny=(my+3)/4,nz=(mz+3)/4;
    const int t=threadIdx.x, x=4*(blockIdx.x/(ny*nz)), y=4*(blockIdx.x/nz%ny), z=4*(blockIdx.x%nz);
    __shared__ float4 sample[3*pols][64];
    if(t<64) {
        const int u=x+t/16,v=y+t/4%4,s=z+t%4;
        const size_t pos=(size_t(u)*my+v)*mz+s;
        #pragma unroll
        for(int p=0;p<3*pols;p++) {
            C a{},b{};
            if(u<mx && v<my && s<mz) {
                a=grid[pos+2*p*pitch];
                b=grid[pos+(2*p+1)*pitch];
            }
            sample[p][t]=make_float4(a.x,a.y,b.x,b.y);
        }
    }
    __syncthreads();
    for(int k=first+t;k<last;k+=blockDim.x) {
        const int i=ids[k];
        const int3 r=origin[i];
        const int delta[3]={x-r.x,y-r.y,z-r.z};
        float factor[3][4];
        const float* a=weight+size_t(i)*3*w;
        #pragma unroll
        for(int j=0;j<3;j++) {
            #pragma unroll
            for(int q=0;q<4;q++) {
                const int col=delta[j]+q;
                factor[j][q]=(col>=0 && col<w)?a[j*w+col]:0.f;
            }
        }
        float4 accum[3*pols]{};
        #pragma unroll 1
        for(int l=0;l<16;l++) {
            const float scale=factor[0][l/4]*factor[1][l%4];
            #pragma unroll
            for(int s=0;s<4;s++) {
                const float f=scale*factor[2][s];
                #pragma unroll
                for(int p=0;p<3*pols;p++) {
                    const float4 b=sample[p][4*l+s];
                    accum[p].x+=b.x*f;accum[p].y+=b.y*f;
                    accum[p].z+=b.z*f;accum[p].w+=b.w*f;
                }
            }
        }
        #pragma unroll
        for(int p=0;p<3*pols;p++) {
            C* res=field+6*(i+n*(p/3))+2*(p%3);
            atomicAdd(&res[0].x,accum[p].x);atomicAdd(&res[0].y,accum[p].y);
            atomicAdd(&res[1].x,accum[p].z);atomicAdd(&res[1].y,accum[p].w);
        }
    }
}
