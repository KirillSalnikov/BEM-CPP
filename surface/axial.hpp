#pragma once
#include "probes.hpp"
#include "../facets/directions.hpp"

namespace prism {
// A reverse ray travels from -detector to -incident. Only s=+/-1 can
// radiate on the axis, even though its illumination is oblique. Contract
// the two reverse analyzers in sector coordinates and avoid storing
// another 2*nt complete copies of the physical surface currents.
struct AxialReverse {
    directions::Incidence ray;
    std::vector<directions::Jones> field;
    AxialReverse(const directions::Grid& grid,Probes& probe):
        ray(grid.rays.front()),field(grid.angles.size()) {
        for(double theta:grid.angles) {
            const double st=std::sin(theta),ct=std::cos(theta);
            const auto back=ray.d*(-ct)-ray.a*st;
            probe.rays.push_back({back,ray.a*ct-ray.d*st});
            probe.rays.push_back({back,ray.b*(-1.)});
        }
        probe.count=int(probe.rays.size());
    }

    template<class T>
    void project(const Probes& probe,const Basis& group,const Matrix<T>& rhs,double wave) {
        const int n=probe.n,rows=8*n;
        if(group.s!=1 || rhs.nr!=rows || rhs.nc!=2*probe.count)
            throw std::logic_error("unexpected reciprocal sector");
        Matrix<Z> weight(rows,4);
        const double scale=wave/(8*pi*pi);
        // Precompose the reverse detector with both arms of the D6h orbit.
        // Component t>=2 is axial under reflection through the equator.
        #pragma omp parallel for schedule(static)
        for(int j=0;j<2*n;++j) {
            const int other=(j+n)%(2*n);
            for(int g=0;g<12;g++) {
                const auto& p=probe.cloud[2*n*g+j];
                const Z w=Probes::phase(g,group);
                const Z phase=std::polar(scale*p.weight,.5*pi+ray.d.dot(p.r));
                const double a=ray.a.dot(p.a),b=ray.a.dot(p.b);
                const double c=-ray.b.dot(p.a),d=-ray.b.dot(p.b);
                const double f[2][4]={{a,b,c,d},{c,d,-a,-b}};
                for(int pol=0;pol<2;++pol) for(int t=0;t<4;t++) {
                    const Z v=phase*((g>=6 && t>=2)?-f[pol][t]:f[pol][t]);
                    weight(4*j+t,pol)+=v*w;
                    weight(4*other+t,pol+2)+=v*std::conj(w)*double(Probes::flip(t));
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for(int k=2;k<probe.count;++k) {
            for(int i=0;i<2;++i) {
                Z value{};
                for(int arm=0;arm<2;++arm) for(int j=0;j<rows;++j)
                    value+=weight(j,i+2*arm)*Z(rhs(j,k+arm*probe.count));
                field[(k-2)/2][2*i+k%2]+=value;
            }
        }
    }
};
}
