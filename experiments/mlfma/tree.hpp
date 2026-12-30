#pragma once
#include "../../facets/device.hpp"
#include <set>

namespace prism::facets::ml {
using Key=std::array<int,3>;
struct Link {int src,shift,flip;};
struct TreeLevel {
    double edge=16;
    std::vector<Key> keys,shift;
    std::vector<int> owner,start,ids,links;
    std::vector<Link> pairs;
    std::set<std::pair<int,int>> forced;
    void group(const std::vector<Key>& input) {
        std::map<Key,int> index;
        for(auto k:input)index.emplace(k,0);
        for(auto &kv:index){kv.second=int(keys.size());keys.push_back(kv.first);}
        start.resize(keys.size()+1);
        for(auto k:input){int b=index.at(k);owner.push_back(b);start[b+1]++;}
        for(size_t i=1;i<start.size();i++)start[i]+=start[i-1];
        auto next=start;
        ids.resize(input.size());
        for(int i=0;i<int(input.size());i++)ids[next[owner[i]]++]=i;
    }
};
struct Tree {
    std::vector<TreeLevel> levels;
    std::vector<int> local,offset;
    size_t direct=0;
    bool compact,tuned;
    template<class Near> Tree(const Products& g,const Near& near,bool compact=false,int edge=16,
                              bool tuned=false):compact(compact),tuned(tuned){
        if(tuned && !compact)throw std::invalid_argument("tuned waves require compact MLFMA");
        if(edge<8 || edge>32 || (!compact && edge!=16))
            throw std::invalid_argument("invalid MLFMA leaf");
        std::vector<Key> cell;
        // Match scripts/mlfma.py on box faces, including symmetry planes.
        // Never snap the physical coordinates used to evaluate a kernel.
        auto index=[edge](double x){
            const double t=x/edge, face=std::round(t);
            return int(std::floor(std::abs(t-face)<=1.e-11?face:t));
        };
        for(auto& p:g.points){
            auto r=p.r;
            cell.push_back({index(r.x),index(r.y),index(r.z)});
        }
        levels.emplace_back();
        levels[0].edge=edge;
        levels[0].group(cell);
        // Keep every corrected panel entirely in the direct list. A panel
        // can extend across several leaves, including well-separated ones.
        auto& leaf=levels[0];
        std::vector<std::set<int>> touched(g.triangles.size());
        for(size_t j=0;j<touched.size();j++){
            auto &t=g.triangles[j];
            for(int i=t.first;i<t.first+t.count;i++)touched[j].insert(leaf.owner[i]);
        }
        for(size_t i=0;i<near.size();i++)for(auto& job:near[i])
            for(int b:touched[job.patch])leaf.forced.emplace(leaf.owner[i],b);
        while(true){
            auto &child=levels.back();
            int span=0;
            for(auto k:child.keys)for(int x:k)span=std::max(span,std::max(-x,x+1));
            // A slightly wider final level can avoid an entire up/down pair.
            // Match the root extent in the independent memory planner.
            if(span<=(tuned?5:4))break;
            if(levels.size()>=6)throw std::runtime_error("MLFMA tree too deep");
            cell.clear();
            for(auto k:child.keys){
                for(int& x:k)x=int(floor(.5*x));
                cell.push_back(k);
            }
            TreeLevel parent;
            parent.edge=2*child.edge;
            parent.group(cell);
            for(auto p:child.forced)parent.forced.emplace(parent.owner[p.first],parent.owner[p.second]);
            levels.push_back(std::move(parent));
        }
        std::vector<std::vector<int>> prev(1,std::vector<int>{0});
        std::vector<size_t> weights(g.points.size(),1);
        std::vector<std::vector<size_t>> counts;
        for(auto& l:levels){
            std::vector<size_t> size(l.keys.size());
            for(size_t i=0;i<weights.size();i++)size[l.owner[i]]+=weights[i];
            counts.push_back(size);weights=std::move(size);
        }
        size_t classified=0;
        for(int h=int(levels.size())-1;h>=0;--h){
            auto &l=levels[h];
            auto *p=h+1<int(levels.size())?&levels[h+1]:nullptr;
            int n=int(l.keys.size());
            std::map<Key,int> cache;
            std::vector<std::vector<int>> next(n);
            for(int i=0;i<n;i++){
                l.links.push_back(int(l.pairs.size()));
                for(int b:prev[p?p->owner[i]:0])
                    for(int t=p?p->start[b]:0;t<(p?p->start[b+1]:n);t++){
                        int j=p?p->ids[t]:t;
                        Key diff;
                        int d2=0,flip=0;
                        for(int a=0;a<3;a++){
                            int x=l.keys[i][a]-l.keys[j][a];
                            if(x<0)flip|=1<<a;
                            diff[a]=abs(x);d2+=x*x;
                        }
                        if(d2<(compact?5:8) || l.forced.count({i,j}))next[i].push_back(j);
                        else {
                            auto id=cache.emplace(diff,int(cache.size()));
                            if(id.second)l.shift.push_back(diff);
                            l.pairs.push_back({j,id.first->second,flip});
                            classified+=counts[h][i]*counts[h][j];
                        }
                    }
            }
            l.links.push_back(int(l.pairs.size()));
            prev.swap(next);
        }
        auto& bottom=levels.front();
        for(size_t i=0;i<prev.size();i++){
            offset.push_back(int(local.size()));
            for(int b:prev[i]){
                if(local.size()+counts[0][b]>2147483647ULL)throw std::runtime_error("MLFMA local list overflow");
                local.insert(local.end(),bottom.ids.begin()+bottom.start[b],bottom.ids.begin()+bottom.start[b+1]);
            }
            std::sort(local.begin()+offset.back(),local.end());
            direct+=counts[0][i]*(local.size()-offset.back());
        }
        offset.push_back(int(local.size()));
        if(direct+classified!=g.points.size()*g.points.size())throw std::logic_error("MLFMA pair partition");
    }
};

inline int order(double edge,double k,bool compact,bool tuned=false){
    double x=sqrt(3.)*edge*k;
    const double margin=tuned?1.5:(compact?2.6:3.4);
    return int(ceil(x+margin*cbrt(x)+2));
}
struct Tap {int id;float w;};
using Rows=std::vector<std::vector<Tap>>;
// Local polynomial interpolation on the sphere. A negative encoded index
// denotes a reflected polar sample with longitude shifted by pi.
inline Rows interpolation(int low,int high,bool polar,int d){
    auto angle=[](int j,int n,bool polar){
        if(!polar)return pi*j/n;
        if(j<0)return -acos(-gauss(n).x[-1-j]);
        if(j>=n)return 2*pi-acos(-gauss(n).x[2*n-j-1]);
        return acos(-gauss(n).x[j]);
    };
    Rows rows(polar?high:2*high);
    for(int i=0;i<int(rows.size());i++){
        double x=angle(i,high,polar);
        int start=i*low/high;
        while(polar && angle(start,low,polar)>x)--start;
        while(polar && angle(start+1,low,polar)<=x)++start;
        start-=d/2-1;
        for(int j=start;j<start+d;j++){
            double w=1,y=angle(j,low,polar);
            for(int t=start;t<start+d;t++)if(t!=j){
                double z=angle(t,low,polar);
                w*=(x-z)/(y-z);
            }
            int id=polar?(j>=low?j-2*low:j):(j+2*low)%(2*low);
            // Both tangent vectors reverse on crossing a pole.
            rows[i].push_back({id,float(id<0?-w:w)});
        }
    }
    return rows;
}
}
