#include "prism_orbit_rows_gpu.h"
#include "prism_orbit_inverse.h"
#include <cmath>
#include <cstdlib>
#include <iostream>

using C=std::complex<double>;
using Vector=std::vector<C>;

int main() try {
    // Includes fixed edges and a shorter final core. The nonuniform mask
    // exercises the weight at the source of each reflected contribution.
    MullerP2BuildOptions options;
    options.edge_mode=MullerEdgeMode::HDivBdm1;
    const auto mesh=build_muller_p2_mesh(regular_prism(6,1.65,2,1.,0,false,true),options);
    bem_tmatrix::D6hOrbit group;
    group.build(mesh);
    bem_tmatrix::PrismGroupMaps maps;
    maps.build(group);
    const int n=group.size();
    std::vector<int> image,sign;
    group.vertical_image_map(mesh,image,sign);
    PrismOrbitInverse inverse;
    inverse.build(mesh,maps,7,[](const std::vector<int>& ids){
        const int d=4*ids.size();
        Vector block(d*d);
        for(int i=0;i<d;++i)for(int j=0;j<d;++j)
            block[i*d+j]=C(.002*std::sin(i+2*j+ids[0]),.004*std::cos(j-3*i));
        for(int i=0;i<d;++i)block[i*d+i]+=C(1+.003*i,.2);
        return block;
    },5,16);
    std::vector<double> coverage(n);
    Vector x(n),flip(n),ref(n),v(n),out(n);
    for(int i=0;i<n;++i)coverage[i]=double(i%3)/2.;
    constexpr double blend=.5;
    for(const char* setting:{"0","1","13"}) {
        setenv("BEM_ORBIT_CUDA_TILE",setting,1);
        PrismOrbitRowsGPU rows;
        rows.build(inverse,coverage,image,sign,blend,nullptr);
        for(double scale:{1.,1.e-12}) {
            for(int i=0;i<n;++i){
                x[i]=scale*C(std::sin(.019*i),std::cos(.083*i));
                flip[image[i]]=-double(sign[i])*x[i];
            }
            inverse.apply(x.data(),ref.data());
            inverse.apply(flip.data(),v.data());
            for(int i=0;i<n;++i)ref[i]*=.5*(1.-blend*coverage[i]);
            for(int i=0;i<n;++i)ref[image[i]]+=.5*sign[i]*(1.-blend*coverage[i])*v[i];
            rows.apply(x.data(),out.data());
            double diff=0,power=0;
            for(int i=0;i<n;i++){diff+=std::norm(ref[i]-out[i]);power+=std::norm(ref[i]);}
            const double error=std::sqrt(diff/power);
            if(!(error<2.e-6))throw std::runtime_error("device orbit step differs from host");
            std::cout<<"orbit tile "<<setting<<" scale "<<scale<<" relative "<<error<<std::endl;
        }
    }
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
