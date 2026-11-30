#include <cstdint>
#include <complex>
using C=std::complex<double>;
// Original column order, original coefficients, and the same arithmetic as the full CSR.
extern "C" void compressed_correction(int n,const int* ptr,const int* col,const uint16_t* ids,const C* table,const C* x,C* out){
    const C j_k(0,1./80.);
#pragma omp parallel for schedule(static)
    for(int row=0;row<n;++row){
        C a=0,b=0;
        for(int k=ptr[row];k<ptr[row+1];++k){
            const C* value=table+3*ids[k];
            C j=x[col[k]],m=x[n+col[k]];
            a+=j_k*value[0]*j+value[1]*m;
            b+=value[2]*j-j_k*value[0]*m;
        }
        out[row]=a;out[n+row]=b;
    }
}
