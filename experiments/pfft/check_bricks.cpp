// Compare operator applications before any GMRES residual correction.
#include "gpu.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

DeviceFFT *create_dense(const int*,int,int,int,const void*,const void*,const void*,int);

int main(){
    using C=std::complex<float>;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> rand(-1,1);
    const int m[]={40,27,35};
    constexpr int n=29, w=6;
    std::vector<int> origin(3*n);
    std::vector<float> weights(3*n*w);
    std::vector<C> kernel(12*(m[0]+1)*(m[1]+1)*(m[2]+1));
    for(int i=0;i<3*n;i++)origin[i]=rng()%(m[i%3]-w+1);
    for(int i=0;i<3;i++)origin[i]=m[i]-w;
    for(auto &x:weights)x=rand(rng);
    for(auto &x:kernel)x={rand(rng),rand(rng)};
    for(int cols:{1,2}) {
        std::vector<C> a(n*6*cols);
        for(auto &x:a)x={rand(rng),rand(rng)};
        auto b=a;
        auto run=[&](auto create,std::vector<C> &v) {
            std::unique_ptr<DeviceFFT> op(create(m,4,n,w,origin.data(),weights.data(),kernel.data(),cols));
            op->apply(v.data());
            std::cout<<op->bytes()<<" bytes, ";
        };
        run(create_dense,a);
        run(create_gpu,b);
        double error=0,ref=0;
        for(size_t i=0;i<a.size();i++){
            error+=std::norm(a[i]-b[i]);
            ref+=std::norm(a[i]);
        }
        double rel=std::sqrt(error/ref);
        std::cout<<cols<<" columns, relative difference "<<rel<<"\n";
        if(!(rel<5e-6))return 1;
    }
}
