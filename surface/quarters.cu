// Launch one quadrant of a complex D6h sector without ever assembling
// the full A, B or observation matrix on the host or the device.
#include "illumination.hpp"
#include <math_constants.h>
namespace prism {
template<class T,class W>
__global__ void assemble_quarter(FlatView view,int sector,int eta,int row,int col,ComplexPair<T>* out) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    const int j=blockDim.y*blockIdx.y+threadIdx.y;
    if(i<view.rows && j<view.n)
        matrix_tile<false,W,false,true>(view,sector,eta,0,
             view.first+i+row*view.n,j+col*view.n,out);
}
template<class T>
void launch_quarter(FlatView v,int s,int h,int row,int col,ComplexPair<T>* out,bool mixed) {
    const dim3 threads(16,8),grid((v.rows+15)/16,(v.n+7)/8);
    if(mixed) assemble_quarter<T,float><<<grid,threads>>>(v,s,h?1:-1,row,col,out);
    else assemble_quarter<T,double><<<grid,threads>>>(v,s,h?1:-1,row,col,out);
}
template<class T,int half>
__global__ void half_waves(WaveView view,const Mode* modes,ComplexPair<T>* ptr,bool input) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i<view.d.n)
        view.synthesize<T,half>(i,j,0,modes[j],input?ptr:nullptr,input?nullptr:ptr);
}
template<class T>
void launch_half_waves(WaveView v,int side,int count,const Mode* modes,ComplexPair<T>* ptr,bool input) {
    const dim3 grid((v.d.n+127)/128,count);
    if(side==0) half_waves<T,0><<<grid,128>>>(v,modes,ptr,input);
    else half_waves<T,1><<<grid,128>>>(v,modes,ptr,input);
}
template void launch_quarter(FlatView,int,int,int,int,ComplexPair<float>*,bool);
template void launch_quarter(FlatView,int,int,int,int,ComplexPair<double>*,bool);
template void launch_half_waves(WaveView,int,int,const Mode*,ComplexPair<float>*,bool);
template void launch_half_waves(WaveView,int,int,const Mode*,ComplexPair<double>*,bool);
} // namespace prism

namespace prism {
template<bool mirror,class T,class W>
__global__ void assemble_submatrix(FlatView view,int s,int eta,int flip,Slab rows,Slab cols,
                                    ComplexPair<T>* ptr) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    const int j=blockDim.y*blockIdx.y+threadIdx.y;
    if(i<view.rows && j<cols.count)
        matrix_tile<mirror,W,false,false,true>(view,s,eta,flip,
             view.first+i+rows.side*view.n,cols.offset(view.n)+j,ptr,
             static_cast<ComplexPair<T>*>(nullptr),rows,cols);
}

template<class T,class W>
void submatrix_grid(FlatView v,int s,int h,int flip,Slab rows,Slab cols,ComplexPair<T>* ptr) {
    const dim3 threads(16,8),grid((v.rows+15)/16,(cols.count+7)/8);
    if(flip) assemble_submatrix<true,T,W><<<grid,threads>>>(v,s,h?1:-1,flip,rows,cols,ptr);
    else assemble_submatrix<false,T,W><<<grid,threads>>>(v,s,h?1:-1,flip,rows,cols,ptr);
}
template<class T>
void launch_submatrix(FlatView v,int s,int h,int flip,Slab rows,Slab cols,ComplexPair<T>* ptr,bool mixed) {
    if(mixed) submatrix_grid<T,float>(v,s,h,flip,rows,cols,ptr);
    else submatrix_grid<T,double>(v,s,h,flip,rows,cols,ptr);
}

template<class T,int half>
__global__ void subwaves(WaveView view,int mirror,Slab rows,const Mode* modes,
                         ComplexPair<T>* ptr,bool input) {
    const int r=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(r<rows.count)
        view.synthesize<T,half>(r+rows.first,j,mirror,modes[j],input?ptr:nullptr,
                                input?nullptr:ptr,rows);
}
template<class T>
void launch_subwaves(WaveView v,int mirror,Slab rows,int count,const Mode* modes,ComplexPair<T>* ptr,bool input) {
    const dim3 grid((rows.count+127)/128,count);
    if(rows.side==0) subwaves<T,0><<<grid,128>>>(v,mirror,rows,modes,ptr,input);
    else subwaves<T,1><<<grid,128>>>(v,mirror,rows,modes,ptr,input);
}
template void launch_submatrix(FlatView,int,int,int,Slab,Slab,ComplexPair<float>*,bool);
template void launch_submatrix(FlatView,int,int,int,Slab,Slab,ComplexPair<double>*,bool);
template void launch_subwaves(WaveView,int,Slab,int,const Mode*,ComplexPair<float>*,bool);
template void launch_subwaves(WaveView,int,Slab,int,const Mode*,ComplexPair<double>*,bool);

// P is the composition of GETRF's row swaps. Gather a panel out of place.
// A swap sequence can contain long cycles, so individual swaps are not
// independent and cannot safely be scattered in parallel.
__global__ void permute_panel(int n,const int* perm,const ComplexPair<float>* source,
                              ComplexPair<float>* output) {
    const int row=blockDim.x*blockIdx.x+threadIdx.x;
    const size_t column=size_t(blockIdx.y)*n;
    if(row<n) output[column+row]=source[column+perm[row]];
}
void launch_permute_panel(int n,int width,const int* perm,const ComplexPair<float>* src,
                          ComplexPair<float>* tmp) {
    permute_panel<<<dim3((n+255)/256,width),256>>>(n,perm,src,tmp);
}

// Check every X block before any optional download. Square the complex
// norm in FP64, including for blocks stored in FP32.
template<class T>
__global__ void upper_norm(const ComplexPair<T>* tile,size_t count,unsigned long long* output) {
    double best=0.;
    const size_t stride=size_t(blockDim.x)*gridDim.x;
    for(size_t i=threadIdx.x+size_t(blockIdx.x)*blockDim.x;i<count;i+=stride) {
        const double a=tile[i].r,b=tile[i].i,r2=a*a+b*b;
        best=isfinite(r2)?fmax(r2,best):CUDART_INF;
    }
    for(int n=16;n;n>>=1) best=fmax(best,__shfl_down_sync(0xffffffffu,best,n));
    // Nonnegative double values have the same ordering as unsigned bits.
    if(!(threadIdx.x&31))atomicMax(output,static_cast<unsigned long long>(__double_as_longlong(best)));
}
template<class T>
void launch_upper_norm(const ComplexPair<T>* tile,size_t count,void* output) {
    const auto blocks=std::min<size_t>(4096,(count+255)/256);
    upper_norm<<<blocks,256>>>(tile,count,static_cast<unsigned long long*>(output));
}
template void launch_upper_norm(const ComplexPair<float>*,size_t,void*);
template void launch_upper_norm(const ComplexPair<double>*,size_t,void*);
} // namespace prism
