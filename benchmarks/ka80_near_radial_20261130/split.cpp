#include <algorithm>
#include <fstream>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <array>
#include <string>
#include <cstdint>
struct Run{int first,count;};
template<class T>std::vector<T> load(std::string path){
    std::ifstream f(path,std::ios::binary|std::ios::ate);std::streamoff s=f.tellg();if(s<0||s%sizeof(T))throw std::runtime_error(path);
    std::vector<T> v(s/sizeof(T));f.seekg(0);if(!f.read((char*)v.data(),s))throw std::runtime_error(path);return v;
}
template<class T>void save(std::string path,const std::vector<T>& a){
    std::ofstream f(path,std::ios::binary);if(!f.write((const char*)a.data(),a.size()*sizeof(T)))throw std::runtime_error(path);
}
int main(int argc,char** argv)try{
    if(argc!=4)throw std::runtime_error("schedule cells dest");
    std::string dir=argv[1],dest=argv[3];
    auto runs=load<Run>(dir+"/ranges");auto ptr=load<int64_t>(dir+"/range_ptr");
    auto order=load<int>(dir+"/range_order"),group=load<int>(dir+"/range_targets");
    auto cell=load<std::array<int,3>>(argv[2]);
    auto sizes=load<std::array<int,3>>(dest+"/plane_sizes");auto tags=load<uint8_t>(dest+"/tags");
    int n=order.size();std::vector<int> next(n),code(n),target(n);std::vector<uint8_t> faces(n);
    int end=n;
    for(int i=n-1;i>=0;--i){
        int id=order[i];auto c=cell[id/7];faces[i]=c[0];auto z=sizes.at(c[0]);int p=z[0],ku=z[1],kv=z[2];
        if(i+1<n && faces[i]!=faces[i+1])end=i+1;
        next[i]=end;
        // Each source code includes its intra-cell slot; one target constant selects its table row.
        int stride=2*kv+1,duv=c[1]*stride+c[2];
        code[i]=-duv*p+tags[id];
        target[id]=((tags[id]*(2*ku+1)+ku)*stride+kv+duv)*p;
    }
    std::vector<int64_t> q[2];for(auto& a:q)a.push_back(0);
    std::ofstream out0(dest+"/cross_ranges",std::ios::binary),out1(dest+"/same_ranges",std::ios::binary);
    int64_t pairs[2]={},counts[2]={};std::vector<Run> buf[2];
    for(size_t g=0;g+1<group.size();++g){
        const int f=faces[group[g]],ng=group[g+1]-group[g];auto c=cell[order[group[g]]/7];
        for(int64_t j=ptr[g];j<ptr[g+1];++j){
            auto r=runs[j];int stop=r.first+std::abs(r.count);
            for(int s=r.first;s<stop;){
                int e=std::min(stop,next[s]),k=faces[s]==f;
                if(k){auto z=sizes[f];for(int a=s;a<e;++a){
                    auto source=cell[order[a]/7];
                    if(abs(source[1]-c[1])>z[1]||abs(source[2]-c[2])>z[2])throw std::runtime_error("unrepresented displacement");
                }}
                buf[k].push_back({s,r.count>0?e-s:s-e});counts[k]++;pairs[k]+=int64_t(e-s)*ng;s=e;
            }
        }
        for(int k=0;k<2;++k){
            auto& o=k?out1:out0;auto& b=buf[k];
            if(!o.write((const char*)b.data(),b.size()*sizeof(Run)))throw std::runtime_error("ranges write");
            b.clear();q[k].push_back(counts[k]);
        }
    }
    save(dest+"/cross_ptr",q[0]);save(dest+"/same_ptr",q[1]);save(dest+"/source_code",code);
    save(dest+"/target_code",target);save(dest+"/source_face",faces);
    if(pairs[0]!=4998055224LL||pairs[1]!=9529997160LL)throw std::runtime_error("incorrect split");
    std::cout<<pairs[0]<<" "<<pairs[1]<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
