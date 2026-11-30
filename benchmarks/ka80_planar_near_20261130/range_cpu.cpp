#include "muller_fmm_cpu_avx512.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
struct Run{int first,signed_count;};
#include "range_kernel.h"
template<class T>std::vector<T> read(const std::string& path){
    std::ifstream in(path,std::ios::binary|std::ios::ate);auto n=in.tellg();
    if(n<0 || n%sizeof(T))throw std::runtime_error(path);
    std::vector<T> out(n/sizeof(T));in.seekg(0);
    if(!in.read(reinterpret_cast<char*>(out.data()),n))throw std::runtime_error(path);
    return out;
}
int main(int argc,char** argv)try{
    if(argc!=7 || (std::string(argv[6])!="cpu" && std::string(argv[6])!="cpu_project"))throw std::invalid_argument("range_cpu geometry ranges current queries output cpu");
    const std::string geo=argv[1],dir=argv[2];
    const auto pos=read<Vec3>(geo+"/points.bin"),basis=read<Vec3>(geo+"/basis.bin");
    const auto dof=read<int>(geo+"/dofs.bin"),order=read<int>(dir+"/range_order"),tg=read<int>(dir+"/range_targets");
    const auto ptr=read<int64_t>(dir+"/range_ptr");const auto runs=read<Run>(dir+"/ranges");
    using C=std::complex<double>;const auto x=read<C>(argv[3]);auto query=read<int>(argv[4]);
    const int n=x.size()/2,np=order.size();
    if(order.size()!=pos.size() || ptr.size()!=tg.size() || ptr.back()!=int64_t(runs.size()) ||
       tg.back()!=np || basis.size()!=size_t(np)*6)throw std::runtime_error("schedule dimensions");
    std::array<std::vector<double>,15> source;for(auto& v:source)v.resize(np);
    std::vector<int> group(np);
    #pragma omp parallel for schedule(static)
    for(size_t g=0;g<tg.size()-1;++g)for(int p=tg[g];p<tg[g+1];++p){
        int id=order[p];group[id]=g;
        auto coords=pos[id];source[0][p]=coords.x;source[1][p]=coords.y;source[2][p]=coords.z;
        C sums[6]={};
        for(int j=0;j<6;++j){
            const auto v=basis[6*id+j];const int k=dof[6*(id/7)+j];
            for(int c=0;c<2;++c){const C q=x[c*n+k];sums[3*c]+=v.x*q;sums[3*c+1]+=v.y*q;sums[3*c+2]+=v.z*q;}
        }
        for(int c=0;c<6;++c){source[3+2*c][p]=sums[c].real();source[4+2*c][p]=sums[c].imag();}
    }
    std::vector<std::array<C,12>> fields(query.size());const double ri=1.3116;
    const auto tick=std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic,64)
    for(size_t i=0;i<query.size();++i){
        const int target=query[i],g=group[target];
        bem_cpu::avx512::range_two_media(source,runs.data()+ptr[g],runs.data()+ptr[g+1],
            pos[target],80.,80.*ri,1.,1.,1.,ri*ri,fields[i]);
    }
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
    std::ofstream out(argv[5],std::ios::binary);
    if(std::string(argv[6])=="cpu_project"){
        if(query.size()!=order.size())throw std::runtime_error("full projection requires every target");
        const auto norms=read<Vec3>(geo+"/normals.bin");
        std::vector<int> inverse(np,-1);
        for(int k=0;k<np;++k){int id=query[k];if(inverse.at(id)!=-1)throw std::runtime_error("duplicate target");inverse[id]=k;}
        std::vector<double> result(4*n);
        #pragma omp parallel for schedule(static)
        for(size_t t=0;t<norms.size();++t){
            const auto h=norms[t];
            for(int j=0;j<6;++j){
                C y[2]={};
                for(int q=0;q<7;++q){
                    const size_t point=t*7+q;
                    const auto& f=fields[inverse[point]];
                    const Vec3 v=basis[point*6+j],a=v.cross(h);
                    const double w[3]={v.x*h.y-h.x*v.y,v.x*h.z-h.x*v.z,v.y*h.z-h.y*v.z};
                    const double d[3]={a.x,a.y,a.z};
                    for(int k=0;k<3;++k){
                        y[0]+=C(0,d[k]/80)*f[3+k]+w[k]*f[6+k];
                        y[1]+=w[k]*f[k]-C(0,d[k]/80)*f[9+k];
                    }
                }
                for(int c=0;c<2;++c){
                    const size_t id=2*(c*n+dof[6*t+j]);
                    #pragma omp atomic update
                    result[id]+=y[c].real();
                    #pragma omp atomic update
                    result[id+1]+=y[c].imag();
                }
            }
        }
        if(!out.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(double)))throw std::runtime_error("projected output");
    }else if(!out.write(reinterpret_cast<const char*>(fields.data()),fields.size()*sizeof(fields[0])))throw std::runtime_error("output");
    std::cout<<seconds<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
