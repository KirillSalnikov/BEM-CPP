#pragma once
#include "angular.hpp"
#include "flat.hpp"

namespace prism::angular {
// Each mirror subspace is orthonormal. The two norms for the +/-m columns
// in the physical basis are equal to the half sum of their mirror norms.
// Thus even the maximum column defect can be measured without forming the
// expanded block on the host.
struct Moments {
    double power=0,projected=0,gap=0,trace=0;
    PRISM_HD void add(Moments x,double weight=1.) {
        power+=weight*x.power;
        projected+=weight*x.projected;
        gap+=weight*x.gap;
        trace+=weight*x.trace;
    }
};

inline void merge(std::vector<Moments>& all,const std::vector<Moments>& sub,
                  const Basis& b,const std::vector<int>& ids,int mirror) {
    for(size_t j=0;j<sub.size();++j) {
        const int i=ids[j];
        const Mode m=b.waves[i];
        if(mirror && m.m!=0) {
            all[i].add(sub[j],.5);
            all[m.partner].add(sub[j],.5);
        } else all[i].add(sub[j]);
    }
}

// One writer per (n,t,l,m) in this parity subspace. The other mirror
// sector and the other horizontal parity are accumulated by later launches.
PRISM_HD inline void add_mirror_pair(float* entries,Layout d,Mode in,Mode out,
                                      int mirror,double re,double im,const size_t* offsets=nullptr) {
    const bool left=mirror && out.m!=0,right=mirror && in.m!=0;
    const double scale=std::sqrt((in.l+.5)*(out.l+.5))*
                       (left && right?.5:left || right?.7071067811865475244:1.);
    for(int a=0;a<=(left?1:0);++a) for(int b=0;b<=(right?1:0);++b) {
        auto src=in,dst=out;
        if(a) dst.m=-dst.m;
        if(b) src.m=-src.m;
        const double f=scale*(a?mirror*dst.flip():1)*(b?mirror*src.flip():1);
        add_pair(entries,d,src,dst,!mirror,f*re,f*im,offsets);
    }
}

template<typename T>
PRISM_HD inline Moments pack_column(float* entries,Layout d,const Mode* modes,int mirror,
                                    bool project,int n,const ComplexPair<T>* block,
                                    int j,int start,int stride) {
    Moments total;
    const Mode in=modes[j];
    for(int i=start;i<n;i+=stride) {
        const Mode out=modes[i];
        const double sign=(in.l+out.l)&1?-1.:1.;
        const auto x=block[size_t(n)*j+i], y=block[size_t(n)*i+j];
        const double r=x.r,u=x.i,v=sign*y.r,w=sign*y.i;
        const double a=project?.5*(r+v):r,b=project?.5*(u+w):u;
        total.power+=sq(r)+sq(u);
        total.gap+=sq(r-v)+sq(u-w);
        total.projected+=sq(a)+sq(b);
        if(i==j) total.trace=r;
        add_mirror_pair(entries,d,in,out,mirror,a,b);
    }
    return total;
}

// On large problems a T block fits on the host but the expanded copy
// in complex128 can be several GiB. Pack the two mirror contributions
// directly into the angular table when no T file is requested.
template<class T>
inline void pack_host(Coefficients& table,const Basis& b,const std::vector<int>& ids,
                      int mirror,bool project,const Matrix<T>& block,std::vector<Moments>& all) {
    const int n=ids.size();
    if(n!=block.nr || n!=block.nc || table.device) throw std::invalid_argument("host packing shape");
    std::vector<Moments> part(n);
    #pragma omp parallel for schedule(dynamic,16)
    for(int j=0;j<n;++j) {
        const auto in=b.waves[ids[j]];
        Moments z;
        z.trace=block(j,j).real();
        for(int i=0;i<n;++i) {
            const auto out=b.waves[ids[i]];
            const Z x=block(i,j), y=double(parity(in.l+out.l))*Z(block(j,i));
            const Z u=project?.5*(x+y):x;
            z.power+=std::norm(x);
            z.gap+=std::norm(x-y);
            z.projected+=std::norm(u);
            add_mirror_pair(table.entries.data(),table.layout,in,out,mirror,u.real(),u.imag(),table.indices());
        }
        part[j]=z;
    }
    merge(all,part,b,ids,mirror);
}

#ifdef PRISM_CUDA
template<typename T>
void launch_pack(float*,Layout,const Mode*,int,bool,int,const ComplexPair<T>*,Moments*);
// The standalone postprocessor receives complete physical blocks in
// complex128, including both mirror signs, possibly from an IITM run.
void launch_full_block(float*,Layout,const Mode*,bool,int,const ComplexPair<double>*,
                       int first=0,int columns=-1);
#endif
} // namespace prism::angular
