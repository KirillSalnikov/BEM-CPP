// Fuse phase, even/odd angular interpolation and reduction per parent and channel.
#include <algorithm>
#include <complex>
#include <vector>
#include <omp.h>

using Complex = std::complex<double>;
using Gemm = void (*)(int,int,int,int,int,int,double,const double*,int,const double*,int,double,double*,int);

extern "C" void angular_transfer(Gemm gemm,int parents,int channels,int fine,int coarse,int down,int threads,
    const int* ptr,const int* children,const int* phase_index,const Complex* phases,
    const double* fine_weight,const double* coarse_weight,const double* theta_even,const double* theta_odd,
    const double* phi_even,const double* phi_odd,Complex* child,Complex* parent) {
    const int from=down?coarse:fine, to=down?fine:coarse;
    const int fine_count=2*fine*fine, coarse_count=2*coarse*coarse;
#pragma omp parallel num_threads(threads)
    {
        std::vector<double> input(2*from*from), phi(2*from*to), even(2*to*to), odd(2*to*to);
#pragma omp for schedule(static)
        for(int task=0;task<parents*channels;++task) {
            const int par=task/channels, channel=task%channels;
            Complex* large=parent+size_t(task)*coarse_count;
            for(int e=ptr[par];e<ptr[par+1];++e) {
                const int node=children[e];
                Complex* small=child+(size_t(node)*channels+channel)*fine_count;
                const Complex* phase=phases+size_t(phase_index[node])*coarse_count;
                if(!theta_even) {
                    for(int k=0;k<coarse_count;++k) {
                        if(down)small[k]+=large[k]*std::conj(phase[k]);
                        else large[k]+=small[k]*phase[k];
                    }
                    continue;
                }
                for(int parity=0;parity<2;++parity) {
                    for(int i=0;i<from;++i)for(int j=0;j<from;++j) {
                        const int k=2*i*from+j;
                        Complex a=down?large[k]*std::conj(phase[k])*coarse_weight[k]:small[k];
                        Complex b=down?large[k+from]*std::conj(phase[k+from])*coarse_weight[k+from]:small[k+from];
                        const auto v=parity?a-b:a+b;
                        input[k]=v.real();input[k+from]=v.imag();
                    }
                    auto& dest=parity?odd:even;
                    gemm(101,111,112,2*from,to,from,1,input.data(),from,parity?phi_odd:phi_even,from,0,phi.data(),to);
                    gemm(101,111,111,to,2*to,from,1,parity?theta_odd:theta_even,from,phi.data(),2*to,0,dest.data(),2*to);
                }
                for(int i=0;i<to;++i)for(int j=0;j<to;++j) {
                    const int k=2*i*to+j;
                    const Complex ev(even[k],even[k+to]), od(odd[k],odd[k+to]);
                    if(down) {
                        small[k]+=(ev+od)/fine_weight[k];
                        small[k+to]+=(ev-od)/fine_weight[k+to];
                    } else {
                        large[k]+=(ev+od)*phase[k];
                        large[k+to]+=(ev-od)*phase[k+to];
                    }
                }
            }
        }
    }
}
