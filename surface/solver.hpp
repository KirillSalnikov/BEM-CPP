#pragma once
#include "assembly.hpp"
#include <chrono>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <omp.h>

namespace prism {
inline double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
extern "C" {
void cgesv_(int*,int*,C*,int*,int*,C*,int*,int*);
void zgesv_(int*,int*,Z*,int*,int*,Z*,int*,int*);
void cgemm_(const char*,const char*,int*,int*,int*,const C*,const C*,int*,const C*,int*,const C*,C*,int*);
void zgemm_(const char*,const char*,int*,int*,int*,const Z*,const Z*,int*,const Z*,int*,const Z*,Z*,int*);
}
template<class T>
inline void solve(Matrix<T> &a,Matrix<T>& b) {
    std::vector<int> ip(a.nr);
    int info=0;
    auto f = [] {
        if constexpr(std::is_same_v<T,C>) return cgesv_;
        else return zgesv_;
    }();
    f(&a.nr,&b.nc,a.raw(),&a.nr,ip.data(),b.raw(),&b.nr,&info);
    if(info!=0) throw std::runtime_error("GESV failed, info="+std::to_string(info));
}
template<class T>
inline void multiply(Matrix<T> &a,Matrix<T> &b,Matrix<T> &z) {
    T one=1, zero=0;
    auto f = [] {
        if constexpr(std::is_same_v<T,C>) return cgemm_;
        else return zgemm_;
    }();
    f("N","N",&a.nr,&b.nc,&a.nc,&one,a.raw(),&a.nr,b.raw(),&b.nr,&zero,z.raw(),&z.nr);
}

// Diagnostics before optional reciprocity projection, full blocks in the
// regular M,N spherical-wave convention.
struct Stats {
    double power=0,ext=0,recip=0,max_defect=0;
    double final_power=0,final_defect=0;
    void include(const Basis& b,Matrix<Z>& t,bool enforce) {
        const double count=b.s==1||b.s==2 ? 2. : 1.;
        std::vector<double> norms(t.nr),gaps(t.nr);
        auto columns=[&](double& total,double& defect) {
            #pragma omp parallel for schedule(static)
            for(int j=0;j<t.nr;++j) {
                double norm=0.;
                for(int i=0;i<t.nr;++i) norm+=std::norm(t(i,j));
                norms[j]=norm;
            }
            for(int j=0;j<t.nr;++j) {
                total+=count*norms[j];
                defect=std::max(defect,std::abs(norms[j]+t(j,j).real())/(1+norms[j]));
            }
        };
        columns(power,max_defect);
        for(int j=0;j<t.nr;++j) ext-=count*t(j,j).real();
        // One owner per unordered pair, tiled to keep both columns and
        // transposed rows resident. A diagonal entry is unchanged.
        constexpr int tile=32;
        #pragma omp parallel for schedule(dynamic)
        for(int first=0;first<t.nr;first+=tile) {
            for(int row=first;row<t.nr;row+=tile)
                for(int j=first;j<std::min(first+tile,t.nr);++j) {
                    double gap=0.;
                    for(int i=std::max(j+1,row);i<std::min(row+tile,t.nr);++i) {
                        const double sign=parity(b.waves[i].l+b.waves[j].l);
                        const Z x=t(i,j), y=sign*t(j,i);
                        gap+=std::norm(x-y);
                        if(enforce) {
                            const Z z=(x+y)*.5;
                            t(i,j)=z; t(j,i)=sign*z;
                        }
                    }
                    gaps[j]+=gap;
                }
        }
        for(double gap:gaps) recip+=2*count*gap;
        if(enforce) columns(final_power,final_defect);
        else {final_power=power; final_defect=max_defect;}
    }
};
} // namespace prism
