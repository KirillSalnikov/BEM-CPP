#pragma once
#include "flat.hpp"
#include "staging.hpp"

// When all product weights do not fit beside the LU tiles, send only
// the active source group. A matrix tile needs its own partition of
// the representative sources and one sign of x. Mirror tiles need both
// signs. The positive and negative z images share each group.
namespace prism {
struct SourcePanel {
    std::vector<DeviceSite> points;
    std::vector<DeviceImage> images;
    std::vector<size_t> offsets;
    std::vector<double> weights[2];
    std::vector<float> reduced[2];
    std::vector<int> source_id[2][2];  // kind, flip
    std::unique_ptr<Saved<float>> backing[2];
    bool compact;
    Slab columns;

    explicit SourcePanel(const Near& tables,Slab cols,Staging* store=nullptr)
        : compact(tables.reduced),columns(cols) {
        const auto& mesh=tables.mesh;
        const int n=mesh.n;
        if(cols.first<0 || cols.count<1 || cols.first+cols.count>n || tables.rows.size()!=size_t(n))
            throw std::invalid_argument("invalid source group");
        points.resize(n);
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
        if(store) {
            if(!compact) throw std::invalid_argument("paged panels require FP32 weights");
            for(auto& slot:backing) slot=std::make_unique<Saved<float>>(*store,used);
            return;
        }
        for(int f:{0,1}) {
            if(compact) reduced[f].resize(used);
            else weights[f].resize(used);
        }
        gather(tables,0,n);
    }

    // Collect only one band of targets. For a disk-backed panel reduced[]
    // is a temporary array whose indices are relative to the first target.
    void gather(const Near& tables,int first,int last) {
        const size_t start=offsets[first];
        #pragma omp parallel for schedule(dynamic,8)
        for(int i=first;i<last;++i) {
            for(int k=0;k<18;++k) {
                const auto& input=tables.rows[i][k];
                const auto& image=images[18*i+k];
                const int stride=image.stride;
                if(!stride) continue;
                for(int f:{0,1}) {
                    const auto& ids=source_id[input.kind][f];
                    auto copy=[&](auto& dst,const auto& src) {
                        auto* cursor=dst.data()+(image.off-start);
                        for(int j:ids) {
                            std::copy_n(src.data()+size_t(j)*stride,stride,cursor);
                            cursor+=stride;
                        }
                    };
                    if(compact) copy(reduced[f],input.weights.reduced);
                    else copy(weights[f],input.weights.values);
                }
            }
        }
    }
    void save_band(const Near& tables,int first,int last,std::vector<float>& io) {
        const size_t count=offsets[last]-offsets[first];
        if(!count) return;
        for(auto& strip:reduced) strip.resize(count);
        gather(tables,first,last);
        for(int f:{0,1}) {
            backing[f]->transfer<true>(offsets[first],count,io,
                [&](float* output,size_t offset,size_t length) {
                    std::copy_n(reduced[f].data()+offset,length,output);
                });
            std::vector<float>().swap(reduced[f]);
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
    std::vector<float> io;
    explicit SourceGroups(const Near& near,int divisions=2,Staging* store=nullptr) {
        auto parts=slabs(near.mesh.n,1,divisions);
        size_t bytes=0;
        groups.reserve(parts.size());
        for(const auto& part:parts) {
            groups.emplace_back(near,part,store);
            const auto& g=groups.back();
            bytes+=g.offsets.back()*2*(g.compact?sizeof(float):sizeof(double));
        }
        if(!store && bytes!=near.bytes())
            throw std::runtime_error("incomplete source partition");
    }
    const SourcePanel& select(Slab cols) const {
        for(const auto& g:groups)
            if(g.columns.first==cols.first && g.columns.count==cols.count) return g;
        throw std::invalid_argument("missing source panel");
    }
};
} // namespace prism
