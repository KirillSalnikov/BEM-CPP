// Exact signed complement as contiguous source ranges. A target row shares
// its native leaf, face and lattice cell. The sorted index is used for both currents.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

template<class T>std::vector<T> read(const std::string& path) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    auto n=in.tellg();
    if(n<0 || n%sizeof(T))throw std::runtime_error(path);
    std::vector<T> v(n/sizeof(T));in.seekg(0);
    if(!in.read(reinterpret_cast<char*>(v.data()),n))throw std::runtime_error(path);
    return v;
}
template<class T>void save(const std::string& path,const std::vector<T>& v) {
    std::ofstream out(path,std::ios::binary);
    if(!out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T)))throw std::runtime_error(path);
}
using XYZ=std::array<int,3>;
struct Group{int leaf,face,u,v,start,count,triangle;};
struct Run{int first,signed_count;};
int main(int argc,char** argv)try{
    if(argc!=4 && argc!=6 && argc!=7 && argc!=8)throw std::invalid_argument("schedule tree planar candidate_leaf_radius [edge_directory axial_width]");
    const std::string tree=argv[1],dir=argv[2];
    const int radius=std::stoi(argv[3]);
    const auto tick=std::chrono::steady_clock::now();
    const auto owners=read<int>(tree+"/leaf"),ptr=read<int>(tree+"/ptr"),col=read<int>(tree+"/col");
    const auto grid=read<XYZ>(tree+"/grid"),cells=read<XYZ>(dir+"/triangle_cells");
    const bool phased=argc==8;
    const std::string phase_dir=phased?argv[7]:dir;
    const auto limits=read<int>(phased?phase_dir+"/phase_limits":dir+"/signed_limits");
    const auto phases=phased?read<uint8_t>(phase_dir+"/phases"):std::vector<uint8_t>();
    if(phased && phases.size()!=cells.size())throw std::runtime_error("target phase count");
    const int n=grid.size(),np=owners.size();
    if(ptr.size()!=size_t(n+1) || cells.size()*7!=owners.size())throw std::runtime_error("sizes");
    std::array<std::vector<uint8_t>,8> masks;
    for(int i=0;i<8;++i)masks[i]=read<uint8_t>((phased?phase_dir+"/phase_mask":dir+"/signed_mask")+std::to_string(i));
    using EdgeCoordinates=std::array<int16_t,8>;
    const bool edges=argc>=6;
    const std::string output=edges?argv[4]:dir;
    const int axial=edges?std::stoi(argv[5]):0;
    std::vector<EdgeCoordinates> et,es;
    if(edges){
        et=read<EdgeCoordinates>(output+"/edge_t");es=read<EdgeCoordinates>(output+"/edge_s");
        if(et.size()!=cells.size() || es.size()!=cells.size())throw std::runtime_error("edge geometry");
    }
    using EdgeRows=std::array<int8_t,8>;
    const bool masked=argc>=7;
    const int strip=masked?std::stoi(argv[6]):0;
    std::vector<EdgeRows> rt,rs;std::vector<int8_t> families;std::vector<uint8_t> edge_mask;
    if(masked){
        rt=read<EdgeRows>(output+"/row_t");rs=read<EdgeRows>(output+"/row_s");
        families=read<int8_t>(output+"/family");edge_mask=read<uint8_t>(output+"/mask");
        if(rt.size()!=cells.size() || rs.size()!=cells.size() || families.size()!=64 ||
           edge_mask.size()!=size_t(4*strip*strip*(2*axial+1)))throw std::runtime_error("edge mask geometry");
    }
    std::vector<int> order(np);std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](int a,int b) {
        if(owners[a]!=owners[b])return owners[a]<owners[b];
        if(cells[a/7]!=cells[b/7])return cells[a/7]<cells[b/7];
        if(edges){
            if(et[a/7]!=et[b/7])return et[a/7]<et[b/7];
            if(es[a/7]!=es[b/7])return es[a/7]<es[b/7];
        }
        if(masked){
            if(rt[a/7]!=rt[b/7])return rt[a/7]<rt[b/7];
            if(rs[a/7]!=rs[b/7])return rs[a/7]<rs[b/7];
        }
        return a<b;
    });
    std::vector<Group> groups;std::vector<int> starts(n+1);
    for(int i=0;i<np;){
        int j=i+1,id=order[i],leaf=owners[id];auto cell=cells[id/7];
        while(j<np && owners[order[j]]==leaf && cells[order[j]/7]==cell &&
              (!edges || (et[order[j]/7]==et[id/7] && es[order[j]/7]==es[id/7])) &&
              (!masked || (rt[order[j]/7]==rt[id/7] && rs[order[j]/7]==rs[id/7])))++j;
        groups.push_back({leaf,cell[0],cell[1],cell[2],i,j-i,id/7});++starts[leaf+1];i=j;
    }
    std::partial_sum(starts.begin(),starts.end(),starts.begin());
    std::vector<int> xyz(64*64*64,-1);
    for(int a=0;a<n;++a){auto [x,y,z]=grid[a];xyz.at((x*64+y)*64+z)=a;}
    struct Neighbor{int leaf;bool near;};
    std::vector<std::vector<Neighbor>> around(n);
    for(int a=0;a<n;++a){
        auto [x,y,z]=grid[a];std::vector<uint8_t> nearby(n);
        for(int k=ptr[a];k<ptr[a+1];++k)nearby[col[k]]=1;
        int check=0;
        for(int i=std::max(0,x-radius);i<=std::min(63,x+radius);++i)
        for(int j=std::max(0,y-radius);j<=std::min(63,y+radius);++j)
        for(int k=std::max(0,z-radius);k<=std::min(63,z+radius);++k){
            const int b=xyz[(64*i+j)*64+k];
            if(b>=0){around[a].push_back({b,bool(nearby[b])});check+=nearby[b];}
        }
        if(check!=ptr[a+1]-ptr[a])throw std::runtime_error("candidate cutoff missed native neighbor");
        std::sort(around[a].begin(),around[a].end(),[](Neighbor i,Neighbor j){return i.leaf<j.leaf;});
    }
    const int ng=groups.size();std::vector<int64_t> offsets(ng+1);
    std::vector<Run> runs;
    int64_t pos=0,neg=0;
    for(int pass=0;pass<2;++pass){
        #pragma omp parallel for schedule(dynamic,32) reduction(+:pos,neg)
        for(int row=0;row<ng;++row){
            const Group& t=groups[row];const int k=limits[t.face],len=2*k+1;
            const auto* mask=masks[t.face].data()+(phased?size_t(phases[t.triangle])*len*len:0);
            int64_t head=pass?offsets[row]:0;int first=0,count=0,sign=0;
            auto flush=[&](){if(sign){if(pass)runs[head]={first,sign*count};++head;}};
            for(const auto& b:around[t.leaf]){
                for(int j=starts[b.leaf];j<starts[b.leaf+1];++j){
                    const auto& s=groups[j];const int du=t.u-s.u,dv=t.v-s.v;
                    bool inside=s.face==t.face && std::abs(du)<=k && std::abs(dv)<=k && mask[(du+k)*len+dv+k];
                    if(edges && s.face!=t.face){
                        const int tv=et[t.triangle][s.face],sv=es[s.triangle][t.face];
                        inside=tv!=INT16_MIN && sv!=INT16_MIN && std::abs(tv-sv)<=axial;
                        if(inside && masked){
                            const int family=families[8*t.face+s.face],a=rt[t.triangle][s.face],b=rs[s.triangle][t.face];
                            inside=edge_mask[((family*strip+a)*strip+b)*(2*axial+1)+tv-sv+axial];
                        }
                    }
                    const int val=int(b.near)-int(inside);
                    if(!val)continue;
                    if(pass==0){if(val>0)pos+=int64_t(t.count)*s.count;else neg+=int64_t(t.count)*s.count;}
                    if(val==sign && first+count==s.start)count+=s.count;
                    else{flush();first=s.start;count=s.count;sign=val;}
                }
            }
            flush();
            if(pass && head!=offsets[row+1])std::abort();
            if(!pass)offsets[row+1]=head;
        }
        if(!pass){std::partial_sum(offsets.begin(),offsets.end(),offsets.begin());runs.resize(offsets.back());}
    }
    std::vector<int> target(ng+1);for(int i=0;i<ng;++i)target[i]=groups[i].start;target[ng]=np;
    const std::string dest=phased?phase_dir:output;
    save(dest+"/range_order",order);save(dest+"/range_targets",target);
    save(dest+"/range_ptr",offsets);save(dest+"/ranges",runs);
    std::cout<<"{\"target_groups\":"<<ng<<",\"ranges\":"<<runs.size()<<",\"positive\":"<<pos
             <<",\"negative\":"<<neg<<",\"bytes\":"<<(order.size()+target.size())*4+(offsets.size()+runs.size())*8
             <<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count()<<"}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
