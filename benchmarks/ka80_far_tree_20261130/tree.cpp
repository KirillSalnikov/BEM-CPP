#include <iostream>
#include "octree.h"
#include "sphere_interpolation.h"
#include "native_hankel.inc"
#include <array>
#include <map>
#include <fstream>
#include <string>

template<class T> void save(const std::string& path,const std::vector<T>& x){
    std::ofstream f(path,std::ios::binary);
    if(!f.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(T)))throw std::runtime_error(path);
}

void symbols(const std::string& out,const std::vector<std::array<double,3>>& displacement,int p,double k){
    SphereQuad q;q.init(p);
    std::vector<cdouble> coeff(size_t(q.L)*displacement.size());
#pragma omp parallel for schedule(dynamic,8)
    for(size_t i=0;i<displacement.size();++i){
        auto d=displacement[i];
        double r=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
        for(auto& v:d)v/=r;
        std::vector<cldouble> radial(p+1);
        cldouble ip(1,0);
        for(int h=0;h<=p;++h){
            radial[h]=(2.L*h+1)*ip*spherical_hankel1_extended(h,cldouble((long double)k*r,0));
            ip*=cldouble(0,1);
        }
        for(int j=0;j<q.L;++j){
            const long double mu=(long double)q.dirs[3*j]*d[0]+(long double)q.dirs[3*j+1]*d[1]+(long double)q.dirs[3*j+2]*d[2];
            long double a=1,b=mu;
            cldouble sum=radial[0]+mu*radial[1];
            for(int h=2;h<=p;++h){
                long double c=((2.L*h-1)*mu*b-(h-1.L)*a)/h;
                sum+=c*radial[h];a=b;b=c;
            }
            coeff[i*q.L+j]=cdouble(sum);
        }
    }
    save(out,coeff);
}

int main(int argc,char** argv)try{
    if(argc!=4)throw std::runtime_error("points.bin native-grid output-directory");
    std::ifstream f(argv[1],std::ios::binary);constexpr int n=5311488;
    std::vector<double> pts(3*n);
    if(!f.read(reinterpret_cast<char*>(pts.data()),3LL*n*8))throw std::runtime_error("geometry");
    Octree tree;tree.build(pts.data(),n,pts.data(),n,256,3);
    std::vector<int> lookup(tree.nodes.size(),-1);
    const std::string out=argv[3];
    std::ifstream grid(argv[2],std::ios::binary);
    for(int depth=0;depth<=6;++depth){
        auto nodes=depth==6?tree.leaves:tree.level_nodes[depth];
        for(size_t j=0;j<nodes.size();++j)lookup[nodes[j]]=j;
        std::vector<int> parent,ptr(1,0),src,symbol;
        std::vector<std::array<double,3>> center,disp;
        std::map<std::array<int,3>,int> keys;
        for(int id:nodes){
            auto& node=tree.nodes[id];
            if(depth==6){
                int xyz[3];grid.read(reinterpret_cast<char*>(xyz),sizeof(xyz));
                if(!grid||xyz[0]!=node.gx||xyz[1]!=node.gy||xyz[2]!=node.gz)throw std::runtime_error("leaf ordering differs");
            }
            center.push_back({node.center[0],node.center[1],node.center[2]});
            parent.push_back(depth?lookup[node.parent]:-1);
            for(int t=node.far_start;t<node.far_start+node.far_count;++t){
                int other=tree.far_list[t];auto& v=tree.nodes[other];
                if(v.level!=depth)throw std::runtime_error("mixed levels");
                auto r=keys.emplace(std::array<int,3>{node.gx-v.gx,node.gy-v.gy,node.gz-v.gz},keys.size());
                if(r.second)disp.push_back({node.center[0]-v.center[0],node.center[1]-v.center[1],node.center[2]-v.center[2]});
                src.push_back(lookup[other]);symbol.push_back(r.first->second);
            }
            ptr.push_back(src.size());
        }
        auto pre=out+"/d"+std::to_string(depth)+"_";
        save(pre+"center",center);save(pre+"parent",parent);save(pre+"ptr",ptr);save(pre+"src",src);save(pre+"index",symbol);
        std::cout<<"depth "<<depth<<" nodes "<<nodes.size()<<" pairs "<<src.size()<<" symbols "<<disp.size()<<std::endl;
        if(!disp.empty()){
            symbols(pre+"ext",disp,depth==6?16:depth==5?23:50,80.);
            symbols(pre+"int",disp,depth==6?19:depth==5?26:60,80.*1.3116);
        }
    }
    for(auto orders:{std::array<int,2>{16,23},{23,50},{19,26},{26,60}}){
        SphereQuad a,b;a.init(orders[0]);b.init(orders[1]);SphereInterpolation link(a,b);
        auto prefix=out+"/interp"+std::to_string(orders[0])+"_";
        save(prefix+"te",link.theta_even);save(prefix+"to",link.theta_odd);save(prefix+"pe",link.phi_even);save(prefix+"po",link.phi_odd);
    }
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
