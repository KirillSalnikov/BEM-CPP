#include "packing.hpp"
namespace prism::angular {
constexpr int width=128;
template<typename T>
__global__ void columns(float* entries,Layout d,const Mode* modes,int mirror,bool project,
                        int n,const ComplexPair<T>* block,Moments* results) {
    const int j=blockIdx.x,i=threadIdx.x;
    Moments z=pack_column(entries,d,modes,mirror,project,n,block,j,i,width);
    __shared__ double sums[4][width];
    sums[0][i]=z.power;
    sums[1][i]=z.projected;
    sums[2][i]=z.gap;
    sums[3][i]=z.trace;
    for(int stride=width/2;stride;stride/=2) {
        __syncthreads();
        if(i<stride)
            for(int p=0;p<4;++p) sums[p][i]+=sums[p][i+stride];
    }
    if(i==0) results[j]={sums[0][0],sums[1][0],sums[2][0],sums[3][0]};
}

template<typename T>
void launch_pack(float* entries,Layout d,const Mode* modes,int mirror,bool project,
                 int n,const ComplexPair<T>* block,Moments* results) {
    columns<<<n,width>>>(entries,d,modes,mirror,project,n,block,results);
}
template void launch_pack(float*,Layout,const Mode*,int,bool,int,const ComplexPair<float>*,Moments*);
template void launch_pack(float*,Layout,const Mode*,int,bool,int,const ComplexPair<double>*,Moments*);

__global__ void full_block(float* entries,Layout d,const Mode* modes,bool doubled,
                           int n,const ComplexPair<double>* block,int first) {
    const int j=blockIdx.y+first,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || j>=n) return;
    const Mode in=modes[j],out=modes[i];
    if(abs(in.m)>d.M || abs(out.m)>d.M || (!doubled && out.m<in.m)) return;
    const auto value=block[size_t(n)*blockIdx.y+i];
    const double scale=sqrt(in.l+.5)*sqrt(out.l+.5);
    add_pair(entries,d,in,out,doubled,value.r*scale,value.i*scale);
}
void launch_full_block(float* entries,Layout d,const Mode* modes,bool doubled,
                       int n,const ComplexPair<double>* block,int first,int count) {
    if(count<0) count=n;
    if(first<0 || count<1 || first+count>n) throw std::invalid_argument("invalid T panel");
    full_block<<<dim3((n+width-1)/width,count),width>>>(entries,d,modes,doubled,n,block,first);
}
} // namespace prism::angular
