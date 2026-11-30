// Compress complete bit patterns of three complex128 coefficients. No rounding.
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <cstdio>
using Row=std::array<uint64_t,6>;
struct Hash {
    size_t operator()(const Row& row)const noexcept{
        size_t h=0;
        for(uint64_t a:row){a^=a>>33;a*=0xff51afd7ed558ccdULL;h^=a+(h<<6)+(h>>2);}
        return h;
    }
};
int main(int argc,char** argv)try{
    if(argc!=3)throw std::runtime_error("near_values.bin output-prefix");
    std::ifstream in(argv[1],std::ios::binary|std::ios::ate);
    auto total=in.tellg();
    if(total<=0 || total%sizeof(Row))throw std::runtime_error("coefficient file length");
    in.seekg(0);
    const std::string prefix=argv[2];std::ofstream ids(prefix+".ids.tmp",std::ios::binary);
    std::unordered_map<Row,uint16_t,Hash> keys;
    std::vector<Row> values,chunk(65536);std::vector<uint16_t> labels(chunk.size());
    uint64_t nnz=0;
    while(in.read(reinterpret_cast<char*>(chunk.data()),chunk.size()*sizeof(Row)) || in.gcount()){
        size_t count=in.gcount()/sizeof(Row);
        for(size_t j=0;j<count;++j){
            auto it=keys.find(chunk[j]);
            if(it==keys.end()){
                if(values.size()>=65536)throw std::runtime_error("too many corrections for uint16");
                it=keys.emplace(chunk[j],static_cast<uint16_t>(values.size())).first;values.push_back(chunk[j]);
            }
            labels[j]=it->second;
        }
        if(!ids.write(reinterpret_cast<const char*>(labels.data()),count*sizeof(uint16_t)))throw std::runtime_error("write labels");
        nnz+=count;
    }
    ids.close();
    std::ofstream dict(prefix+".values.tmp",std::ios::binary);
    if(!dict.write(reinterpret_cast<const char*>(values.data()),sizeof(Row)*values.size()))throw std::runtime_error("write values");
    dict.close();
    if(std::streamoff(nnz*sizeof(Row))!=total || !ids || !dict)throw std::runtime_error("incomplete dictionary");
    if(std::rename((prefix+".ids.tmp").c_str(),(prefix+".ids").c_str()) ||
       std::rename((prefix+".values.tmp").c_str(),(prefix+".values").c_str()))throw std::runtime_error("publish files");
    std::cout<<nnz<<" "<<values.size()<<"\n";
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
