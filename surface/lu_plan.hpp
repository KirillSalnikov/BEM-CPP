#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace prism {

// Extra device storage only. Host staging and the factorization itself have
// independent budgets. The CPU planner can evaluate this without a CUDA SDK.
struct LuOptions {
    size_t vram=std::numeric_limits<size_t>::max();
    size_t economy=0; // budget for all solver arrays including the wave panels
    std::string gemm="auto";
    bool three_m(size_t rows,bool single,bool mixed) const {
        return single && (gemm=="3m" || (gemm=="auto" && mixed && rows>=4096));
    }
    void validate(bool block,bool single) const {
        if(!block && (gemm!="auto" || vram!=std::numeric_limits<size_t>::max()))
            throw std::invalid_argument("LU device cache and GEMM options require block LU");
        if(gemm!="auto" && gemm!="standard" && gemm!="3m")
            throw std::invalid_argument("invalid LU GEMM option");
        if(!single && gemm=="3m") throw std::invalid_argument("3m requires FP32");
    }
};

// Keep short last panels, but avoid rounding a complete tile into two uploads.
inline size_t lu_panel_width(size_t rows,size_t limit) {
    size_t width=std::min(rows,limit);
    if(width<rows && width>64) width=width/32*32;
    return width;
}

inline size_t lu_base_words(size_t rows,size_t span,size_t width) {
    return rows*(rows+2*std::max(rows,span)+width);
}

// Keep all spherical inputs together if they are only slightly wider than
// a square tile. The two pivot buffers must grow together. Charge both
// against the optional device budget before allocating any factor cache.
inline size_t spherical_span(size_t rows,size_t cols,size_t cache_words) {
    return cols>rows && cols-rows>cache_words/(2*rows)?rows:cols;
}

struct LuLayout {
    // When all V tiles are resident, the first one can use the observer
    // buffer. At back substitution the lower row has already expired.
    int lower=0, rights=0, upper=0;
    bool last=false, overlap=false;
    size_t lower_words=0, right_words=0, upper_words=0, panel_words=0;
    size_t words() const {return lower_words+right_words+upper_words+panel_words;}
    int cached_rhs() const {return rights+int(last);}
    // At back substitution the lower row has expired. Put the last
    // host-backed solutions there, in descending order of reuse. Once
    // every remaining row is on device, the retired diagonal is free too.
    int reuse_lower(int parts,size_t rhs) const {
        return last && rhs ? int(std::min<size_t>(parts-1-rights,lower_words/rhs)) : 0;
    }
};

inline LuLayout lu_layout(int parts,size_t d,size_t cols,size_t width,size_t span,
                          size_t budget_words,bool pinned) {
    LuLayout p;
    if(!budget_words || parts<2 || !d || !cols || !width) return p;
    const size_t tile=d*d, rhs=d*cols, panel=d*width;
    // Once D_last is consumed, exchange it with the last solved RHS.
    // Wide inputs that are split into several passes use host storage.
    p.last=span>=cols;
    const int upper=parts*(parts-1)/2;
    const size_t all_tiles=size_t(parts-2+upper)*tile+size_t(parts-1)*rhs;
    if(pinned && width<d && panel<=budget_words && (!p.last || all_tiles>budget_words)) {
        p.overlap=true;
        p.panel_words=panel;
        budget_words-=panel;
    }
    const auto cost=size_t(parts-2)*tile;
    if(cost<=budget_words) {
        p.lower=parts-1;
        p.lower_words=cost;
    } else {
        p.lower=int(budget_words/tile);
        p.lower_words=size_t(p.lower)*tile;
    }
    budget_words-=p.lower_words;
    if(p.last) {
        p.rights=int(std::min<size_t>(parts-1,budget_words/rhs));
        p.right_words=size_t(p.rights)*rhs;
    }
    // The earliest upper rows have the largest number of future users.
    budget_words-=p.right_words;
    p.upper=int(std::min<size_t>(upper,budget_words/tile));
    p.upper_words=p.upper*tile;
    return p;
}

// A lower block V(i,j) expires at the end of row i. Holding its slot in
// RAM for the next row may avoid many more reads than retaining the next
// upper block X. Count file reads and writes in complex elements. Only
// host-backed blocks enter the count. The calculation uses no field data.
template<class Parts>
size_t lu_lower_reserve(const Parts& parts,const LuLayout& layout,
                        size_t cols,size_t capacity) {
    const int p=int(parts.size()),first=layout.lower;
    if(!capacity || first>=p-1 || p<3) return 0;
    const size_t d=parts.front().rows(),tile=d*d;
    if(capacity>=size_t(p-1)*(p+2)/2*tile+p*d*cols) return 0;
    const size_t panels=(cols+d-1)/d;
    const int reuse=layout.reuse_lower(p,d*cols);
    auto traffic=[&](size_t reserve) {
        size_t fixed=0,words=0;
        int cached=layout.upper;
        for(int i=0;i<p;++i) {
            const size_t n=parts[i].rows();
            size_t live=0;
            for(int j=first;j<i;++j) {
                const size_t size=n*parts[j].rows();
                const size_t stored=std::min(size,capacity-fixed-live);
                live+=stored;
                // One store, Schur products for k>j and the RHS panels.
                // The first host operand can remain in the upload buffer.
                size_t reads=p-1-j+panels;
                if(j==first) reads=i==j+1?1:reads-1;
                words+=(size-stored)*(1+reads);
            }
            auto keep=[&](size_t size,size_t visits) {
                const size_t used=fixed+std::max(live,reserve);
                const size_t stored=std::min(size,capacity-used);
                fixed+=stored;
                words+=(size-stored)*visits;
            };
            for(int j=i+1;j<p;++j) {
                if(cached) {--cached;continue;}
                // Store X once, use it for all subsequent rows and again
                // during back substitution.
                keep(n*parts[j].rows(),p-i+panels);
            }
            if(i<layout.rights || (layout.last && i==p-1)) continue;
            const int pos=p-1-i;
            const bool moved=layout.last && (pos<=reuse || (i==layout.rights && pos==reuse+1));
            keep(n*cols,2+pos+(moved?0:i+int(i>0 && pos>0)));
        }
        return words;
    };
    size_t best=0,cost=traffic(0);
    for(int slots=1;slots<p-first && best<capacity;++slots) {
        const size_t held=std::min(capacity,slots*tile);
        const size_t test=traffic(held);
        if(test<cost) {best=held;cost=test;}
        if(held==capacity) break;
    }
    return best;
}

// Count only lower blocks guaranteed a reservation. They are overwritten
// at the next row. Each avoids a store, Schur reads and at least one RHS
// pass. The first uncached tile can stay in the upload buffer across calls.
// Ignore savings on upper blocks, extra passes and mirror systems.
template<class Parts>
size_t lu_lower_savings(const Parts& parts,const LuLayout& layout,
                        size_t cols,size_t capacity) {
    const int p=int(parts.size()),first=layout.lower;
    const size_t held=lu_lower_reserve(parts,layout,cols,capacity);
    size_t saved=0;
    for(int i=first+1;i<p;++i) {
        size_t rest=held;
        for(int j=first;j<i && rest;++j) {
            const size_t n=size_t(parts[i].rows())*parts[j].rows();
            const size_t cached=std::min(n,rest);
            const int reads=j==first ? (i==j+1?1:p-j-1) : p-j;
            saved+=cached*(1+reads);
            rest-=cached;
        }
    }
    return saved;
}

struct LuMetrics {
    size_t peak_extra=0, async_bytes=0;
    size_t host_lower=0;
    int lower=0, upper=0, rhs=0, reused=0, overlap=0, systems=0, three=0, three_rhs=0, triangular=0;
    void include(const LuLayout& layout,size_t bytes,bool three_m,bool rhs_three_m) {
        peak_extra=std::max(peak_extra,layout.words()*bytes);
        lower+=layout.lower;
        upper+=layout.upper;
        rhs+=layout.cached_rhs();
        overlap+=layout.overlap;
        three+=three_m;
        three_rhs+=rhs_three_m;
        ++systems;
    }
    template<class F>
    void report(F field) const {
        field("lu_systems",systems);
        field("lu_extra_gpu_bytes",peak_extra);
        field("lu_host_lower_reserve_bytes",host_lower);
        field("lu_cached_lower_tiles",lower);
        field("lu_cached_rhs_tiles",rhs);
        field("lu_reused_rhs_tiles",reused);
        field("lu_cached_upper_tiles",upper);
        field("lu_overlap_systems",overlap);
        field("lu_async_upload_bytes",async_bytes);
        field("lu_3m_systems",three);
        field("lu_3m_rhs_systems",three_rhs);
        field("lu_triangular_panels",triangular);
    }
};
} // namespace prism
