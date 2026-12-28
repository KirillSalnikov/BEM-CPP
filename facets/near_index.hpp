#pragma once
#include "../surface/geometry.hpp"
#include <limits>

namespace prism::facets {
// A longest-edge subdivision emits descendants of a facet consecutively.
// Bound contiguous runs of the original search spheres. Walking the tree
// left to right preserves interval indices and the GPU accumulation order.
class NearIndex {
    struct Sphere { V center; double bound; };
    struct Box { V low,high; int first,last,right; };
    std::vector<Sphere> spheres;
    std::vector<Box> boxes;
    static V low(V a,V b) {return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};}
    static V high(V a,V b) {return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};}
    int build(int first,int last) {
        const int node=int(boxes.size());
        boxes.emplace_back();
        if(last-first<=8) {
            V a=spheres[first].center,b=a;
            for(int j=first;j<last;++j) {
                const auto& s=spheres[j];
                // Round the broad phase outwards. Leaves always repeat
                // the original squared-distance test, including equality.
                const V c=s.center;
                const double r=std::sqrt(s.bound);
                const double d=r+32*std::numeric_limits<double>::epsilon()*
                    (1+r+std::max({std::abs(c.x),std::abs(c.y),std::abs(c.z)}));
                a=low(a,c-V{d,d,d});b=high(b,c+V{d,d,d});
            }
            boxes[node]={a,b,first,last,-1};
        } else {
            const int mid=first+(last-first)/2;
            const int l=build(first,mid);
            const int r=build(mid,last);
            boxes[node]={low(boxes[l].low,boxes[r].low),high(boxes[l].high,boxes[r].high),
                         first,last,r};
        }
        return node;
    }
    template<class Emit> void visit(int node,V v,const Emit& emit)const {
        const auto& b=boxes[node];
        if(v.x<b.low.x || v.x>b.high.x || v.y<b.low.y || v.y>b.high.y ||
           v.z<b.low.z || v.z>b.high.z)return;
        if(b.right<0) {
            for(int j=b.first;j<b.last;++j)
                if((v-spheres[j].center).norm2()<=spheres[j].bound)emit(j);
        } else {
            visit(node+1,v,emit);
            visit(b.right,v,emit);
        }
    }
public:
    template<class Triangles> NearIndex(const Triangles& triangles,double reach) {
        if(triangles.empty() || triangles.size()>1000000)
            throw std::invalid_argument("invalid patch count in near index");
        spheres.reserve(triangles.size());
        for(const auto& s:triangles) {
            const V a=(s.a+s.b+s.c)*(1./3.);
            const double r=reach+std::sqrt(std::max({(s.a-a).norm2(),(s.b-a).norm2(),
                                                    (s.c-a).norm2()}))+1.e-10;
            spheres.push_back({a,r*r});
        }
        boxes.reserve((triangles.size()+1)/2+1);
        build(0,int(spheres.size()));
    }
    template<class Emit> void query(V v,const Emit& emit)const {visit(0,v,emit);}
};
} // namespace prism::facets
