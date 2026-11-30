// Eight FP64 directions in a vector, with six independent current components.
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <complex>
#include <cstdlib>
#include <memory>

using Complex=std::complex<double>;
struct alignas(64) Lanes { double re[8],im[8]; };
static inline void pack(Lanes& out,const Complex* x,int n){
    for(int j=0;j<8;++j){out.re[j]=j<n?x[j].real():0;out.im[j]=j<n?x[j].imag():0;}
}
extern "C" int spectrum_m2l(int n,int angles,int channels,int tile,int kernels,
    const int* ptr,const int* src,const int* ids,const Complex* coefficients,const Complex* moments,Complex* out){
    if(channels!=6 || angles<1 || n<1 || kernels<1 || tile<8 || tile%8)return 1;
    const int blocks=tile/8;
    std::unique_ptr<Lanes[]> packed(new Lanes[size_t(n)*6*blocks]);
    std::unique_ptr<Lanes[]> coeff(new Lanes[size_t(kernels)*blocks]);
#pragma omp parallel
    for(int first=0;first<angles;first+=tile){
        const int used=std::min(angles-first,tile),step=(used+7)/8;
#pragma omp for schedule(static) nowait
        for(int node=0;node<n;++node)for(int h=0;h<6;++h)for(int b=0;b<step;++b)
            pack(packed[(size_t(b)*n+node)*6+h],moments+(size_t(node)*6+h)*angles+first+8*b,std::min(used-8*b,8));
#pragma omp for schedule(static)
        for(int k=0;k<kernels;++k)for(int b=0;b<step;++b)
            pack(coeff[size_t(b)*kernels+k],coefficients+size_t(k)*angles+first+8*b,std::min(used-8*b,8));
#pragma omp for collapse(2) schedule(static)
        for(int b=0;b<step;++b)for(int node=0;node<n;++node){
            __m512d real[6],imag[6];
            for(int h=0;h<6;++h)real[h]=imag[h]=_mm512_setzero_pd();
            for(int i=ptr[node];i<ptr[node+1];++i){
                const auto& kernel=coeff[size_t(b)*kernels+ids[i]];
                const __m512d kr=_mm512_load_pd(kernel.re),ki=_mm512_load_pd(kernel.im);
                const Lanes* source=packed.get()+(size_t(b)*n+src[i])*6;
#pragma GCC unroll 6
                for(int h=0;h<6;++h){
                    const __m512d xr=_mm512_load_pd(source[h].re),xi=_mm512_load_pd(source[h].im);
                    real[h]=_mm512_fmadd_pd(kr,xr,_mm512_fnmadd_pd(ki,xi,real[h]));
                    imag[h]=_mm512_fmadd_pd(kr,xi,_mm512_fmadd_pd(ki,xr,imag[h]));
                }
            }
            for(int h=0;h<6;++h){
                Lanes value;
                _mm512_store_pd(value.re,real[h]);_mm512_store_pd(value.im,imag[h]);
                auto dest=out+(size_t(node)*6+h)*angles+first+8*b;
                for(int j=0;j<std::min(used-8*b,8);++j)dest[j]={value.re[j],value.im[j]};
            }
        }
    }
    return 0;
}
