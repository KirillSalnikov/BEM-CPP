#pragma once
#include "solver.hpp"

namespace prism {

// Keep the already computed mirror blocks, without expanding an n by n
// complex128 sector. The rows of the isometry U have at most one nonzero
// per mirror sign. The physical block is the sum of U B U^t over the signs.
// Reconstruct both (i,j) and (j,i) before enforcing reciprocity, in exactly
// the same order as expand() and Stats::include().
template<class T>
struct SectorPanels {
    static constexpr size_t budget=32ULL<<20;
    struct Index { int id=-1,sign=1; bool paired=false; };
    struct Part {
        Matrix<T> data;
        std::vector<Index> map;
        Z value(int i,int j) const {
            const auto a=map[i],b=map[j];
            if(a.id<0 || b.id<0) return {};
            const double scale=a.paired&&b.paired?.5:a.paired||b.paired?1/std::sqrt(2.):1.;
            return double(a.sign*b.sign)*(Z(data(a.id,b.id))*scale);
        }
    };
    std::vector<Part> parts;
    void add(const Basis& b,const std::vector<int>& ids,int mirror,Matrix<T>& block) {
        if(block.nr!=int(ids.size()) || block.nc!=block.nr || parts.size()>=2)
            throw std::invalid_argument("incompatible mirror block in sector writer");
        std::vector<Index> map(b.waves.size());
        for(int i=0;i<block.nr;++i) {
            const int j=ids[i];
            const auto& w=b.waves[j];
            const bool paired=mirror && w.m!=0;
            map[j]={i,1,paired};
            if(paired) map.at(w.partner)={i,mirror*w.flip(),true};
        }
        parts.push_back({std::move(block),std::move(map)});
        block=Matrix<T>(0,0);
    }

    template<class Sink>
    void emit(const Basis& b,bool project,bool zero,Stats& stats,Sink sink) const {
        const int n=b.waves.size();
        if(!n) throw std::invalid_argument("empty spherical basis");
        const int width=int(std::min<size_t>(n,budget/(sizeof(Z)*n)));
        if(!width) throw std::length_error("sector column exceeds panel buffer");
        const double mult=b.s==1||b.s==2 ? 2.:1.;
        std::vector<Z> panel(size_t(n)*width);
        std::vector<double> raw(width),final(width),gap(width);
        auto value=[&](int i,int j) {
            Z v{};
            if(!zero) for(const auto& part:parts) v+=part.value(i,j);
            return v;
        };
        for(int first=0;first<n;first+=width) {
            const int count=std::min(n-first,width);
            // Columns are disjoint. Keep the row loop in the same order as
            // Stats so the column energy checks do not change with threads.
            #pragma omp parallel for schedule(static)
            for(int col=0;col<count;++col) {
                const int j=first+col;
                double power=0.,corrected=0.,delta=0.;
                for(int i=0;i<n;++i) {
                    const Z x=value(i,j);
                    Z z=x;
                    if(i>j || (project && i<j)) {
                        const Z y=value(j,i);
                        const double sign=parity(b.waves[i].l+b.waves[j].l);
                        if(i>j) delta+=std::norm(x-sign*y);
                        if(project) z=i>j?(x+sign*y)*.5:sign*((y+sign*x)*.5);
                    }
                    power+=std::norm(x);
                    corrected+=std::norm(z);
                    panel[size_t(n)*col+i]=z;
                }
                raw[col]=power;final[col]=corrected;gap[col]=delta;
            }
            for(int col=0;col<count;++col) {
                const double trace=panel[size_t(n)*col+first+col].real();
                stats.power+=mult*raw[col];
                stats.final_power+=mult*final[col];
                stats.ext-=mult*trace;
                stats.recip+=2*mult*gap[col];
                stats.max_defect=std::max(stats.max_defect,std::abs(raw[col]+trace)/(1+raw[col]));
                stats.final_defect=std::max(stats.final_defect,std::abs(final[col]+trace)/(1+final[col]));
            }
            sink(panel.data(),first,count);
        }
    }
};
} // namespace prism
