#include "illumination.hpp"

namespace prism {
template<bool split, class W, class T>
__global__ void assemble_tiles(FlatView view,int sector,int eta,int mirror,ComplexPair<T>* out) {
    const int local=blockDim.x*blockIdx.x+threadIdx.x;
    const int j=blockDim.y*blockIdx.y+threadIdx.y;
    const int extent=split?view.n:2*view.n;
    const int i=view.first+local+blockIdx.z*view.n;
    if(local<view.rows && j<extent) matrix_tile<split,W>(view,sector,eta,mirror,i,j,out);
}

template<class W,class T>
void launch(FlatView view,int sector,int h,int mirror,ComplexPair<T>* out) {
    const int n=mirror ? view.n : 2*view.n;
    if(!view.rows) view.rows=view.n;
    const dim3 threads(16,8),grid((view.rows+15)/16,(n+7)/8,mirror?1:2);
    const int eta=h?1:-1;
    if(mirror) assemble_tiles<true,W><<<grid,threads>>>(view,sector,eta,mirror,out);
    else assemble_tiles<false,W><<<grid,threads>>>(view,sector,eta,mirror,out);
}
void launch_matrix(FlatView v,int s,int h,int flip,ComplexPair<float>* a,bool mixed) {
    if(mixed) launch<float>(v,s,h,flip,a);
    else launch<double>(v,s,h,flip,a);
}
void launch_matrix(FlatView v,int s,int h,int flip,ComplexPair<double>* a,bool) {launch<double>(v,s,h,flip,a);}

template<bool split>
__global__ void assemble_pair(FlatView view,int sector,int eta,int mirror,ComplexPair<float>* out,
                              ComplexPair<float>* other) {
    const int row=blockDim.x*blockIdx.x+threadIdx.x;
    const int j=blockDim.y*blockIdx.y+threadIdx.y;
    if(row<view.rows && j<(split?view.n:2*view.n))
        matrix_tile<split,float,true>(view,sector,eta,mirror,view.first+row,j,out,other);
}
void launch_dual_matrix(FlatView v,int s,int h,int flip,ComplexPair<float>* out,ComplexPair<float>* other) {
    const dim3 threads(16,8),grid((v.rows+15)/16,((flip?v.n:2*v.n)+7)/8);
    if(flip) assemble_pair<true><<<grid,threads>>>(v,s,h?1:-1,flip,out,other);
    else assemble_pair<false><<<grid,threads>>>(v,s,h?1:-1,flip,out,out);
}

__global__ void associated(WaveView view) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<view.d.n) view.generate(i,blockIdx.y);
}
void launch_legendre(WaveView view) {
    associated<<<dim3((view.d.n+127)/128,view.d.M+1),128>>>(view);
}
template<class T>
__global__ void synthesize(WaveView view,int mirror,const Mode* modes,
                            ComplexPair<T>* rhs,ComplexPair<T>* adjoint) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,j=blockIdx.y;
    if(i<view.d.n) view.synthesize(i,j,mirror,modes[j],rhs,adjoint);
}
template<class T>
void wave_grid(WaveView v,int mirror,int q,const Mode* modes,ComplexPair<T>* rhs,ComplexPair<T>* obs) {
    synthesize<<<dim3((v.d.n+127)/128,q),128>>>(v,mirror,modes,rhs,obs);
}
void launch_waves(WaveView v,int m,int q,const Mode* p,ComplexPair<float>* b,ComplexPair<float>* o) {
    wave_grid(v,m,q,p,b,o);
}
void launch_waves(WaveView v,int m,int q,const Mode* p,ComplexPair<double>* b,ComplexPair<double>* o) {
    wave_grid(v,m,q,p,b,o);
}
} // namespace prism

namespace prism {
template<class T>
__global__ void sum_columns(int n,int width,int first,int total,int row,int rows,
                            const ComplexPair<T>* src,const ComplexPair<double>* phases,
                            ComplexPair<double>* sums) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x,code=blockIdx.y;
    if(i>=n)return;
    const int id=row+i+code*rows;
    double a=sums[id].r,b=sums[id].i;
    for(int j=0;j<width;++j) {
        const auto z=phases[first+j+code*total];
        const auto x=src[size_t(j)*n+i];
        a+=z.r*x.r-z.i*x.i;
        b+=z.r*x.i+z.i*x.r;
    }
    sums[id]={a,b};
}
template<class T>
void launch_sum(int n,int width,int first,int total,int row,int rows,const ComplexPair<T>* src,
                const ComplexPair<double>* phases,ComplexPair<double>* sums) {
    sum_columns<<<dim3((n+127)/128,2),128>>>(n,width,first,total,row,rows,src,phases,sums);
}
template void launch_sum(int,int,int,int,int,int,const ComplexPair<float>*,
                         const ComplexPair<double>*,ComplexPair<double>*);
template void launch_sum(int,int,int,int,int,int,const ComplexPair<double>*,
                         const ComplexPair<double>*,ComplexPair<double>*);
} // namespace prism
