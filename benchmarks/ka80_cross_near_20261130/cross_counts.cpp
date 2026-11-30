// Count native versus all Gauss pairs in each transverse pair and axial shift.
// Each bucket is a face-lattice cell, split by the original native leaf ID.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
template<class T>std::vector<T> read(const std::string& path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);auto end=f.tellg();
    if(end<0||end%sizeof(T))throw std::runtime_error(path);
    std::vector<T> out(end/sizeof(T));f.seekg(0);
    if(!f.read(reinterpret_cast<char*>(out.data()),end))throw std::runtime_error(path);
    return out;
}
struct Part{int leaf,count;};
struct Bucket{int count=0;std::vector<Part> parts;};
using Coordinates=std::array<int16_t,8>;
using Rows=std::array<int8_t,8>;
int main(int argc,char** argv)try{
    if(argc!=6)throw std::invalid_argument("tree planar geometry W D");
    std::string tree=argv[1],planar=argv[2],dir=argv[3];
    const int w=std::stoi(argv[4]),d=std::stoi(argv[5]),nd=2*d+1;
    auto owner=read<int>(tree+"/leaf"),ptr=read<int>(tree+"/ptr"),col=read<int>(tree+"/col");
    const int n=ptr.size()-1;
    std::vector<uint8_t> adj(size_t(n)*n);
    for(int i=0;i<n;++i)for(int j=ptr[i];j<ptr[i+1];++j)adj[size_t(i)*n+col[j]]=1;
    auto cell=read<std::array<int,3>>(planar+"/triangle_cells");
    auto tcoord=read<Coordinates>(dir+"/edge_t"),scoord=read<Coordinates>(dir+"/edge_s");
    auto trow=read<Rows>(dir+"/row_t"),srow=read<Rows>(dir+"/row_s");
    auto fam=read<int8_t>(dir+"/family");
    const int bins=4*w*w*nd;
    std::vector<std::array<int64_t,2>> result(bins);
    for(int a=0;a<8;++a)for(int b=0;b<8;++b){
        const int index=fam[a*8+b];if(index<0)continue;
        int lo=32767,hi=-32768;
        for(size_t i=0;i<cell.size();++i){
            if(cell[i][0]==a&&trow[i][b]>=0){int v=tcoord[i][b];lo=std::min(lo,v);hi=std::max(hi,v);}
            if(cell[i][0]==b&&srow[i][a]>=0){int v=scoord[i][a];lo=std::min(lo,v);hi=std::max(hi,v);}
        }
        const int len=hi-lo+1;
        if(len<1 || len>1024)throw std::runtime_error("coordinate domain");
        std::vector<Bucket> t(w*len),s(w*len);
        for(size_t i=0;i<cell.size();++i){
            const bool ist=cell[i][0]==a,iss=cell[i][0]==b;
            if(!ist&&!iss)continue;
            int row=ist?trow[i][b]:srow[i][a];
            if(row<0)continue;
            Bucket& dest=(ist?t:s).at(row*len+(ist?tcoord[i][b]:scoord[i][a])-lo);
            for(int k=0;k<7;++k){
                int l=owner[7*i+k];
                auto it=std::find_if(dest.parts.begin(),dest.parts.end(),[&](Part p){return p.leaf==l;});
                if(it==dest.parts.end())dest.parts.push_back({l,1});else ++it->count;
            }
            dest.count+=7;
        }
        #pragma omp parallel for schedule(static)
        for(int bin=0;bin<w*w*nd;++bin){
            int tr=bin/(w*nd),sr=(bin/nd)%w,dv=bin%nd-d;
            int64_t all=0,near=0;
            for(int j=std::max(0,dv);j<std::min(len,len+dv);++j){
                const auto& x=t[tr*len+j];const auto& y=s[sr*len+j-dv];
                all+=x.count*y.count;
                for(auto p:x.parts){
                    const uint8_t* z=adj.data()+size_t(p.leaf)*n;
                    for(auto q:y.parts)near+=p.count*q.count*z[q.leaf];
                }
            }
            auto& r=result[index*w*w*nd+bin];r[0]+=all;r[1]+=near;
        }
    }
    std::ofstream file(dir+"/counts",std::ios::binary);
    if(!file.write(reinterpret_cast<const char*>(result.data()),result.size()*sizeof(result[0])))throw std::runtime_error("write histogram");
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
