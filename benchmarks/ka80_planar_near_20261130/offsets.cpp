// For a translation of two face cells count all point pairs, and how many are native near.
// Include point-self in the histogram; the final report removes its zero kernel.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template<class T> std::vector<T> read(const std::string& name){
    std::ifstream in(name,std::ios::binary|std::ios::ate);
    auto end=in.tellg();
    if(end<0 || end%sizeof(T))throw std::runtime_error(name);
    std::vector<T> data(end/sizeof(T));
    in.seekg(0);
    if(!in.read(reinterpret_cast<char*>(data.data()),end))throw std::runtime_error(name);
    return data;
}
using XYZ=std::array<int,3>;
struct Part {int leaf;int count;};
struct Cell {std::vector<Part> parts;int count=0,phase=0;};

int main(int argc,char** argv)try{
    if(argc!=3 && argc!=4)throw std::invalid_argument("offsets tree_directory planar_directory");
    std::string tree=argv[1],work=argv[2];
    const auto leaf=read<int>(tree+"/leaf"),ptr=read<int>(tree+"/ptr"),col=read<int>(tree+"/col");
    const auto grid=read<XYZ>(tree+"/grid"),tri=read<XYZ>(work+"/triangle_cells");
    const int leaves=grid.size();
    if(tri.size()*7!=leaf.size() || ptr.size()!=grid.size()+1)throw std::runtime_error("dimensions");
    // GFMM's authoritative near lists include leaf-self.
    std::vector<unsigned char> adj(size_t(leaves)*leaves);
    for(int a=0;a<leaves;++a)for(int j=ptr[a];j<ptr[a+1];++j)adj[size_t(a)*leaves+col[j]]=1;
    const bool split=argc==4;
    const int phases=split?4:1;
    const auto phase=split?read<uint8_t>(std::string(argv[3])+"/phases"):std::vector<uint8_t>();
    if(split && phase.size()!=tri.size())throw std::runtime_error("phase table size");
    std::ofstream output(split?std::string(argv[3])+"/phase_counts.csv":work+"/offset_counts.csv");
    output<<"face,du,dv,"<<(split?"phase,":"")<<"all_pairs,native_pairs\n";
    for(int face=0;face<8;++face){
        const auto shifts=read<std::array<int,2>>(work+"/possible"+std::to_string(face));
        int nx=0,ny=0;
        for(auto [f,u,v]:tri)if(f==face){nx=std::max(nx,u+1);ny=std::max(ny,v+1);}
        std::vector<Cell> cells(nx*ny);
        for(size_t t=0;t<tri.size();++t){
            auto [f,u,v]=tri[t];if(f!=face)continue;
            auto& cell=cells[u*ny+v];
            if(split){
                if(phase[t]>=phases || (cell.count && cell.phase!=phase[t]))throw std::runtime_error("inconsistent cell phase");
                cell.phase=phase[t];
            }
            for(int k=0;k<7;++k){
                const int id=leaf[t*7+k];
                auto it=std::find_if(cell.parts.begin(),cell.parts.end(),[id](Part p){return id==p.leaf;});
                if(it==cell.parts.end())cell.parts.push_back({id,1});else ++it->count;
                ++cell.count;
            }
        }
        std::vector<std::array<int64_t,2>> result(shifts.size()*phases);
        #pragma omp parallel for schedule(dynamic,4)
        for(size_t j=0;j<shifts.size();++j){
            const auto [du,dv]=shifts[j];

            for(int u=std::max(0,du);u<std::min(nx,nx+du);++u)
            for(int v=std::max(0,dv);v<std::min(ny,ny+dv);++v){
                auto& a=cells[u*ny+v];
                auto& b=cells[(u-du)*ny+v-dv];
                auto& result_phase=result[j*phases+a.phase];
                result_phase[0]+=a.count*b.count;int64_t near=0;
                for(auto a1:a.parts){
                    const auto* row=adj.data()+size_t(a1.leaf)*leaves;
                    for(auto b1:b.parts)near+=a1.count*b1.count*row[b1.leaf];
                }
                result_phase[1]+=near;
            }
        }
        for(size_t j=0;j<shifts.size();++j)for(int k=0;k<phases;++k){
            output<<face<<','<<shifts[j][0]<<','<<shifts[j][1]<<',';
            if(split)output<<k<<',';
            output<<result[j*phases+k][0]<<','<<result[j*phases+k][1]<<'\n';
        }
    }
    if(!output)throw std::runtime_error("histogram write");
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
