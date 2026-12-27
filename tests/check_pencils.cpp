// Compare all supported line lengths against the unpruned cuFFT path.
// The small, odd cross-section also exercises partial slabs and cubes.
#include "../experiments/pfft/gpu.hpp"
#include <cmath>
#include <complex>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

int main() {
    using F=std::complex<float>;
    std::mt19937 rng(8149);
    std::uniform_real_distribution<float> random(-1,1);
    auto sample=[&](){return F(random(rng),random(rng));};
    constexpr int n=137,width=4;
    std::set<int> lengths{118,686};
    for(int a:{5,6,7,8,9,10,12})
        for(int b:{5,6,7,8,9,10,12})
            for(int c:{5,6,7,8,9,10,12}) {
                const int size=a*b*c;
                if(c<=b && b<=a && a*b<=120 && !(size%2) && size>=192 && size<=864)
                    lengths.insert(size);
            }
    double peak=0.;
    int fused[3]{};
    for(bool middle:{false,true})for(int length:lengths) {
        int dims[]={5,middle?length/2:7,middle?105:length/2};
        std::vector<int> origins(n*3);
        std::vector<float> weights(n*3*width);
        std::vector<F> kernel(12*6*(dims[1]+1)*(dims[2]+1)),f(n*12);
        for(int i=0;i<3*n;i++)origins[i]=rng()%(dims[i%3]-width+1);
        for(auto& x:weights)x=random(rng);
        for(auto& x:kernel)x=sample();
        for(auto& x:f)x=sample();
        auto reference=f;
        auto streamed=f;
        auto apply=[&](bool native,std::vector<F>& x) {
            std::unique_ptr<DeviceFFT> fft(create_gpu(dims,8,n,width,origins.data(),
                                        weights.data(),kernel.data(),2,native));
            const int expected=native?(int(middle)+int(length!=118 && length!=686)):0;
            if(fft->fused_axes()!=expected)throw std::runtime_error("incorrect line FFT dispatch");
            if(native)++fused[expected];
            fft->apply(x.data());
            if(native && !middle && length==118) {
                using Z=std::complex<double>;
                std::vector<double> xyz(3*n);
                for(int i=0;i<n;++i)xyz[3*i]=.25*i;
                std::vector<Z> a(f.begin(),f.end()),b(a);
                const size_t before=fft->bytes();
                fft->direct(xyz.data(),a.data(),1.3116,0.,40.);
                fft->direct(xyz.data(),b.data(),1.3116,0.,40.);
                const size_t buffers=xyz.size()*sizeof(double)+2*a.size()*sizeof(Z);
                if(fft->bytes()!=before+buffers || a!=b)
                    throw std::runtime_error("FP64 diagnostic buffers are not reused");
            }
        };
        apply(false,reference);
        apply(true,f);
        {
            std::unique_ptr<DeviceFFT> fft(create_gpu(dims,8,n,width,origins.data(),
                                        weights.data(),kernel.data(),1,true));
            const int expected=int(middle)+int(length!=118 && length!=686);
            if(fft->fused_axes()!=expected)throw std::runtime_error("incorrect single-column FFT dispatch");
            fft->apply(streamed.data());
            fft->apply(streamed.data()+6*n);
        }
        double diff=0.,power=0.,split_diff=0.;
        for(size_t i=0;i<f.size();i++) {
            diff+=std::norm(f[i]-reference[i]);
            split_diff+=std::norm(streamed[i]-reference[i]);
            power+=std::norm(reference[i]);
        }
        double relative=std::sqrt(std::max(diff,split_diff)/power);
        if(!std::isfinite(split_diff))throw std::runtime_error("nonfinite single-column FFT");
        if(!(relative<3.e-6)) {
            std::cerr<<"pFFT "<<2*dims[1]<<" by "<<2*dims[2]<<", relative error "<<relative<<"\n";
            return 1;
        }
        peak=std::max(peak,relative);
    }
    std::cout<<"Fused on two axes "<<fused[2]<<", on one "<<fused[1]<<", cuFFT "<<fused[0]
             <<", largest relative difference "<<peak<<"\n";
}
