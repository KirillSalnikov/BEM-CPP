#pragma once
#include "flat.hpp"

// When all product weights do not fit beside the LU tiles, send only
// the active source group. A four-way matrix tile needs one half of
// the representative sources and one sign of x. Mirror tiles need both
// signs. The positive and negative z images share each group.
namespace prism {
struct SourcePanel {
    std::vector<DeviceSite> points;
    std::vector<DeviceImage> images;
    std::vector<size_t> offsets;
    std::vector<double> weights[2];
    std::vector<float> reduced[2];
    bool compact;

    explicit SourcePanel(const Near& tables,Slab cols):compact(tables.reduced) {
        const auto& mesh=tables.mesh;
        const int n=mesh.n;
        if(cols.first<0 || cols.count<1 || cols.first+cols.count>n || tables.rows.size()!=size_t(n))
            throw std::invalid_argument("invalid source group");
        points.resize(n);
        std::vector<int> source_id[2][2];  // kind, flip
        for(int i=cols.first;i<cols.first+cols.count;++i) {
            const auto& p=mesh.points[i];
            auto& indices=source_id[p.cap];
            const int id=int(indices[0].size()),next=id+int(!p.cap);
            points[i]={p.r,p.weight,{id,next,id,next},int(p.cap),p.v};
            for(int f:{0,1}) {
                indices[f].push_back(mesh.source_id(i,f?-1:1,1));
                if(!p.cap) indices[f].push_back(mesh.source_id(i,f?-1:1,-1));
            }
        }
        size_t used=0;
        images.reserve(size_t(n)*18);
        offsets.resize(n+1);
        for(int i=0;i<n;++i) {
            offsets[i]=used;
            for(const auto& item:tables.rows[i]) {
                const auto length=source_id[item.kind][0].size();
                const int stride=length?item.weights.stride:0;
                images.push_back({item.pos,item.axes,used,stride});
                used+=stride*length;
            }
        }
        offsets[n]=used;
        for(int f:{0,1}) {
            if(compact) reduced[f].resize(used);
            else weights[f].resize(used);
        }
        #pragma omp parallel for schedule(dynamic,8)
        for(int i=0;i<n;++i) {
            for(int k=0;k<18;++k) {
                const auto& input=tables.rows[i][k];
                const auto& image=images[18*i+k];
                const int stride=image.stride;
                if(!stride) continue;
                for(int f:{0,1}) {
                    const auto& ids=source_id[input.kind][f];
                    auto gather=[&](auto& dst,const auto& src) {
                        auto* cursor=dst.data()+image.off;
                        for(int j:ids) {
                            std::copy_n(src.data()+size_t(j)*stride,stride,cursor);
                            cursor+=stride;
                        }
                    };
                    if(compact) gather(reduced[f],input.weights.reduced);
                    else gather(weights[f],input.weights.values);
                }
            }
        }
    }
    size_t bytes(int first,int last,bool mirror) const {
        const size_t total=offsets[last]-offsets[first];
        return (total*(compact?sizeof(float):sizeof(double))+18*(last-first)*sizeof(DeviceImage))
            *(mirror?2:1);
    }
    // Offset zero corresponds to the first weight of this target band.
    // Append a second image descriptor table for the other x sign only
    // when the same kernel evaluates both sign combinations.
    std::vector<DeviceImage> slice(int first,int last,bool mirror) const {
        const size_t count=18*(last-first),begin=offsets[first],span=offsets[last]-begin;
        std::vector<DeviceImage> data;
        data.reserve(count*(mirror?2:1));
        for(int f=0;f<=(mirror?1:0);++f) {
            const auto a=images.begin()+18*first;
            data.insert(data.end(),a,a+count);
            for(size_t j=0;j<count;++j) data[j+f*count].off=data[j+f*count].off-begin+f*span;
        }
        return data;
    }
};

struct SourceGroups {
    std::vector<SourcePanel> groups;
    explicit SourceGroups(const Near& near) {
        auto parts=slabs(near.mesh.n,1);
        size_t bytes=0;
        groups.reserve(parts.size());
        for(const auto& part:parts) {
            groups.emplace_back(near,part);
            const auto& g=groups.back();
            bytes+=g.offsets.back()*2*(g.compact?sizeof(float):sizeof(double));
        }
        if(bytes!=near.bytes()) throw std::runtime_error("incomplete source partition");
    }
    const SourcePanel& select(Slab cols) const {return groups.at(cols.first?1:0);}
};
} // namespace prism
