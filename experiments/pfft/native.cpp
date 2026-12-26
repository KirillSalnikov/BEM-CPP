#include "native.hpp"
#include "bricks.hpp"
#include <fftw3.h>
#include <climits>

namespace prism::facets {
namespace {
using Real=float;
using F=std::complex<float>;
using Tensor=std::array<F,12>;
#define FFT(x) fftwf_##x
#include "spectrum.hpp"
#undef FFT

// Same integrated plane-wave least squares as trial.stencil.
constexpr int width=12;
constexpr double step=1.18,cutoff=Correction::radius,band=2.26;
double sinc(double x){return x==0 ? 1. : std::sin(x*band)/(x*band);}
struct Stencil {
    double L[width][width]{};
    Stencil(){
        for(int i=0;i<width;i++)for(int j=0;j<=i;j++){
            double s=sinc(i-j);
            for(int k=0;k<j;k++)s-=L[i][k]*L[j][k];
            if(i==j && !(s>0))throw std::runtime_error("invalid pFFT Gram matrix");
            L[i][j]=i==j?std::sqrt(s):s/L[j][j];
        }
    }
    void fit(double fraction,float* dst) const{
        double y[width];
        for(int i=0;i<width;i++){
            double s=sinc(fraction+width/2-1-i);
            for(int j=0;j<i;j++)s-=L[i][j]*y[j];
            y[i]=s/L[i][i];
        }
        for(int i=width-1;i>=0;i--){
            for(int j=i+1;j<width;j++)y[i]-=L[j][i]*y[j];
            y[i]/=L[i][i];dst[i]=float(y[i]);
        }
    }
};
int smooth(int n){
    for(;;n++){
        int k=n;
        for(int d:{2,3,5,7})while(k%d==0)k/=d;
        if(k==1)return n;
    }
}
}
NativeGrid::NativeGrid(const Products& g,size_t budget,const unsigned char* active) {
    const int n=g.points.size();
    auto xyz=[](V r){return std::array<double,3>{r.x,r.y,r.z};};
    auto low=xyz(g.points.front().r);
    for(const auto& p:g.points)for(int j=0;j<3;j++)low[j]=std::min(low[j],xyz(p.r)[j]);
    int dims[3]={};
    std::vector<int> origin(size_t(n)*3);
    std::vector<float> weights(size_t(n)*3*width);
    Stencil st;
    for(int i=0;i<n;i++)for(int j=0;j<3;j++){
        double x=(xyz(g.points[i].r)[j]-low[j])/step;
        if(!(x>=0 && x<100000))throw std::runtime_error("invalid pFFT extent");
        int a=int(x);
        origin[3*i+j]=a;
        dims[j]=std::max(dims[j],a+width);
        st.fit(x-a,weights.data()+size_t(3*i+j)*width);
    }
#ifdef PRISM_MULTILEVEL
    dims[0]=4*smooth((dims[0]+3)/4);
#endif
    size_t space=1,oct=1;
    for(auto& d:dims){d=smooth(d);space*=2*d;oct*=d+1;}
#ifdef PRISM_MULTILEVEL
    constexpr int block=4;
    if(space>INT_MAX)throw std::runtime_error("pFFT indexing limit");
    Bricks bricks(dims,n,width,origin.data());
    size_t bytes=96*(oct+2*bricks.cells+16ULL*dims[1]*dims[2])+
                 4*(bricks.offset.size()+size_t(dims[0])*dims[0]);
#else
    constexpr int block=8;
    size_t bytes=sizeof(F)*(12*oct+12*(space/4+size_t(block)*4*dims[1]*dims[2]));
#endif
    if(space>INT_MAX || bytes>=budget)throw std::runtime_error("GMRES arrays exceed budget for pFFT");
    // All corrected panels need -W, including nodes beyond the split radius.
    // Remaining sources within the radius need 1-W. Skip the zero self term.
    std::vector<std::vector<Correction>> rows(n);
#pragma omp parallel for schedule(dynamic,32)
    for(int i=0;i<n;i++){
        if(active && !active[i])continue;
        const V r=g.points[i].r;
        for(const auto& s:g.triangles){
            if(length(r-s.a)>s.longest+std::max(g.reach,cutoff))continue;
            const bool self=i>=s.first && i<s.first+s.count;
            const V x=s.f.local(r-s.a);
            const double dist=self?0.:(x-s.closest(x)).norm2();
            bool near=self||dist<sq(g.reach);
            if(!near && dist>=sq(cutoff))continue;
            for(int j=s.first;j<s.first+s.count;j++)if(i!=j){
                double d=length(r-g.points[j].r);
                if(!near && d>=cutoff)continue;
                double f=(near?0.:1.)-split(d,cutoff);
                if(f!=0)rows[i].push_back({near ? ~j : j});
            }
        }
    }
    size_t count=0;
    for(const auto& row:rows)count+=row.size();
    const size_t extra=count*sizeof(Correction)+(n+1)*sizeof(Offset);
    if(extra>budget-bytes)throw std::runtime_error("GMRES arrays exceed budget for pFFT corrections");
    pairs.reserve(count);
    offsets.reserve(n+1);offsets.push_back(0);
    for(auto& row:rows){
        pairs.insert(pairs.end(),row.begin(),row.end());
        offsets.push_back(pairs.size());
        std::vector<Correction>().swap(row);
    }
    std::vector<Tensor> kernel;
    if(!fftwf_init_threads())throw std::runtime_error("FFTW threads");
    fftwf_plan_with_nthreads(1);
    Spectrum{g,dims,space,oct,step,cutoff,kernel}.build_kernel();
    fft.reset(create_gpu(dims,block,n,width,origin.data(),weights.data(),kernel.data(),2));
    if(fft->bytes()+extra>budget)throw std::runtime_error("GMRES arrays exceed budget for cuFFT");
}
}
