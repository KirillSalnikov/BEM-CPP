#ifndef BEM_FUSED_ORBIT_H
#define BEM_FUSED_ORBIT_H
#include <array>
#include <cstdint>

#if defined(__AVX512F__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif
namespace bem_fused_orbit {

using Pair=std::array<int16_t,2>;
struct Lanes {double r[24],i[24];};
// Four rows x three vectors x two components fit in 24 zmm registers.
// A pair of RHSs contains all 24 signed images of each seed. The row
// scale is positive and constant for every entry, so apply it once.
inline void solve(const Pair* values,const double* scale,int rows,int cols,
                  const Lanes* input,Lanes* output){
    for(int row=0;row<rows;row+=4) {
#if defined(__AVX512F__) && !defined(__CUDACC__)
        __m512d re[4][3]{},im[4][3]{};
        for(int j=0;j<cols;j++){
            #pragma GCC unroll 4
            for(int i=0;i<4;i++){
                const auto& a=values[(row+i)*cols+j];
                const __m512d ar=_mm512_set1_pd(double(a[0]));
                const __m512d ai=_mm512_set1_pd(double(a[1]));
                #pragma GCC unroll 3
                for(int l=0;l<3;l++) {
                    const __m512d xr=_mm512_loadu_pd(input[j].r+8*l);
                    const __m512d xi=_mm512_loadu_pd(input[j].i+8*l);
                    re[i][l]=_mm512_fmadd_pd(ar,xr,re[i][l]);
                    im[i][l]=_mm512_fmadd_pd(ar,xi,im[i][l]);
                    re[i][l]=_mm512_fnmadd_pd(ai,xi,re[i][l]);
                    im[i][l]=_mm512_fmadd_pd(ai,xr,im[i][l]);
                }
            }
        }
        for(int i=0;i<4;i++){
            const __m512d w=_mm512_set1_pd(scale[row+i]);
            for(int l=0;l<3;l++) {
                _mm512_storeu_pd(output[row+i].r+8*l,_mm512_mul_pd(w,re[i][l]));
                _mm512_storeu_pd(output[row+i].i+8*l,_mm512_mul_pd(w,im[i][l]));
            }
        }
#else
        for(int i=0;i<4;i++){
            Lanes tmp{};
            for(int j=0;j<cols;j++){
                const auto& a=values[(row+i)*cols+j];
                #pragma omp simd
                for(int l=0;l<24;l++){
                    tmp.r[l]+=a[0]*input[j].r[l]-a[1]*input[j].i[l];
                    tmp.i[l]+=a[0]*input[j].i[l]+a[1]*input[j].r[l];
                }
            }
            for(int l=0;l<24;l++){
                output[row+i].r[l]=tmp.r[l]*scale[row+i];
                output[row+i].i[l]=tmp.i[l]*scale[row+i];
            }
        }
#endif
    }
}
}
#endif
