#ifndef BEM_STREAMING_SECTOR_GMRES_H
#define BEM_STREAMING_SECTOR_GMRES_H
#include "streaming_host_gmres.h"
#include <array>
#include <cstdlib>
#include <cstring>

namespace bem_streaming {

template<class BasisEntry>
inline double sector_orthogonalize(const BasisEntry* basis, Complex* image, int width,
                                   int col, int stride, Complex* h) {
    return orthogonalize_sector_columns([&](int row){return basis+size_t(row)*width;},
                                        image,width,col+1,stride,h+col);
}

constexpr double max_sector_first_pass_factor=1024.;

// Separate GCRO spaces for the irreducible symmetry sectors. The stored
// coordinates belong to the fixed, right-preconditioned operator, so a
// caller must discard this object whenever that operator or its basis changes.
class SectorRecycleSpace {
    std::array<int,13> offsets_;
    std::vector<RecycleSpace> spaces_;
public:
    SectorRecycleSpace(const std::array<int,13>& offsets,int capacity,unsigned mask=4095):offsets_(offsets) {
        if(offsets[0]!=0 || capacity<0 || capacity>64 || mask>4095)throw std::invalid_argument("sector recycle dimensions");
        spaces_.reserve(12);
        for(int s=0;s<12;++s) {
            const int n=offsets[s+1]-offsets[s];
            if(n<0)throw std::invalid_argument("sector recycle offsets");
            spaces_.emplace_back(std::max(1,n),n && (mask&(1u<<s))?capacity:0);
        }
    }
    bool matches(const std::array<int,13>& offsets)const{return offsets==offsets_;}
    RecycleSpace& sector(int s){return spaces_.at(s);}
    int merge_from(const SectorRecycleSpace& other){
        if(offsets_!=other.offsets_)throw std::invalid_argument("sector recycle merge offsets");
        int added=0;for(int s=0;s<12;++s)added+=spaces_[s].merge_from(other.spaces_[s]);
        return added;
    }
    int rank()const{int r=0;for(const auto& s:spaces_)r+=s.rank();return r;}
    double storage_gib()const{double b=0;for(const auto& s:spaces_)b+=s.storage_gib();return b;}
};
struct SectorResult:HostResult {
    std::array<int,12> sector_iterations{};
    size_t basis_peak_bytes=0;
};
inline bool sector_recycle_dgks_enabled() {
    const char* value=std::getenv("BEM_SECTOR_RECYCLE_DGKS");
    if(!value || std::strcmp(value,"0")==0)return false;
    if(std::strcmp(value,"1")==0)return true;
    throw std::invalid_argument("BEM_SECTOR_RECYCLE_DGKS must be 0 or 1");
}
inline bool sector_recycle_fast_update_enabled() {
    const char* value=std::getenv("BEM_SECTOR_RECYCLE_FAST_UPDATE");
    if(!value || std::strcmp(value,"0")==0)return false;
    if(std::strcmp(value,"1")==0)return true;
    throw std::invalid_argument("BEM_SECTOR_RECYCLE_FAST_UPDATE must be 0 or 1");
}
inline unsigned sector_recycle_refresh_interval() {
    const char* setting=std::getenv("BEM_SECTOR_RECYCLE_REFRESH");
    if(!setting)return 1;
    char* end=nullptr;
    const long value=std::strtol(setting,&end,10);
    if(end==setting || *end || value<1 || value>64)
        throw std::invalid_argument("BEM_SECTOR_RECYCLE_REFRESH must be between 1 and 64");
    return static_cast<unsigned>(value);
}
inline bool adaptive_sector_checks() {
    const char* value=std::getenv("BEM_SECTOR_ADAPTIVE_CHECK");
    if(!value || std::strcmp(value,"0")==0)return false;
    if(std::strcmp(value,"1")==0)return true;
    throw std::invalid_argument("BEM_SECTOR_ADAPTIVE_CHECK must be 0 or 1");
}
// All sectors share one batched operator call, but retain independent Arnoldi
// coefficients and stopping tests. The action is already right-preconditioned
// in unitary symmetry coordinates. Small symmetry defects are corrected by
// full residual replacements; only the original strict action accepts a solve.
template<class BasisEntry>
inline SectorResult sector_gmres_storage(const Action& action,const Action& strict,
        const Complex* b,Complex* x,const std::array<int,13>& offsets,
        int restart,double tol,int limit,bool verbose,int strict_interval,
        SectorRecycleSpace* recycle,double projected_factor,double first_pass_factor,
        const Action& first_replacement, double true_restart_at=0.) {
    const auto start=std::chrono::steady_clock::now();const int n=offsets[12];
    if(n<1 || offsets[0]!=0 || restart<1 || limit<1 || tol<=0 || !std::isfinite(tol) || strict_interval<1 ||
       !std::isfinite(projected_factor) || projected_factor<=0 || projected_factor>.5 ||
       !std::isfinite(first_pass_factor) || first_pass_factor<0 || first_pass_factor>max_sector_first_pass_factor)
        throw std::invalid_argument("sector GMRES dimensions");
    for(int s=0;s<12;++s)if(offsets[s]>offsets[s+1])throw std::invalid_argument("sector offsets");
    if(recycle && !recycle->matches(offsets))throw std::invalid_argument("sector recycle layout mismatch");
    if(!std::isfinite(true_restart_at) || true_restart_at<0. || true_restart_at>=1.)
        throw std::invalid_argument("invalid true residual restart threshold");
    restart=std::min(restart,limit);SectorResult result;
    std::fill(x,x+n,Complex(0));const double bn=norm(b,n);
    if(bn==0){result.residual=0;return result;}
    std::vector<Complex> r(b,b+n),w(n),action_input(n);
    // A modal RHS need not excite every symmetry sector. Reserve only its
    // active segments and materialize successive Arnoldi vectors on demand.
    // Strict residual replacement can activate any sector in a later cycle.
    struct State {std::vector<BasisEntry> basis;std::vector<Complex> h,c,s,g,y,rc,raw_h,couplings;int used=0,rank=0;bool active=false;double projected=0;};
    std::array<State,12> states;
    for(auto& q:states){q.h.resize(size_t(restart+1)*restart);q.c.resize(restart);q.s.resize(restart);q.g.resize(restart+1);q.y.resize(restart);q.rc.resize(restart+1);if(recycle)q.raw_h.resize(q.h.size());}
    const double target=tol*bn/std::sqrt(12.);int cycles=0;bool use_recycle=true;
    const bool adaptive_checks=adaptive_sector_checks();
    const bool adaptive_projection=sector_recycle_dgks_enabled();
    const unsigned refresh_interval=sector_recycle_refresh_interval();
    const bool fast_update=sector_recycle_fast_update_enabled();
    double inner_factor=first_pass_factor>0?first_pass_factor:projected_factor;
    double post_intermediate_factor=0.;
    if(first_replacement) {
        if(const char* setting=std::getenv("BEM_SECTOR_POST_INTERMEDIATE_FACTOR")) {
            char* end=nullptr;
            post_intermediate_factor=std::strtod(setting,&end);
            if(end==setting || *end || !std::isfinite(post_intermediate_factor) ||
               post_intermediate_factor<0 || post_intermediate_factor>64)
                throw std::invalid_argument("sector post-intermediate factor must be in [0,64]");
        }
    }
    bool tried_replacement=false;
    bool awaiting_true_restart=true_restart_at>tol;
    double restart_trigger=.5*true_restart_at;
    const char* release_setting=std::getenv("BEM_SECTOR_RELEASE_CHECK_BASIS");
    const bool release_basis=release_setting && std::strcmp(release_setting,"1")==0;
    const auto check_strict=[&]() {
        // The residual check follows the solution update and recycle-space learning.
        // The next Arnoldi cycle builds every live basis vector again from r.
        if(release_basis) {
            size_t bytes=0;
            for(auto& q:states) {
                bytes+=q.basis.size()*sizeof(BasisEntry);
                std::vector<BasisEntry>().swap(q.basis);
            }
            if(verbose)std::printf("  [sector basis] released before strict check: %.3f MiB\n",bytes/1048576.);
        }
        const auto before=std::chrono::steady_clock::now();strict(x,w.data());
        result.strict_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();++result.strict_checks;cycles=0;
        for(int i=0;i<n;++i)r[i]=b[i]-w[i];
        result.residual=norm(r.data(),n)/bn;
        if(!std::isfinite(result.residual))throw std::runtime_error("nonfinite sector residual");
        // A correction starts with the residual of the original operator.
        // Try the next gate closer to tolerance. If a near-target candidate
        // fails the gate, return to the conservative projected tolerance.
        inner_factor=adaptive_checks && result.residual>4*tol ? 1.7*projected_factor : projected_factor;
        if(verbose)std::printf("  [sector GMRES] full FP64 residual %.6e\n",result.residual);
    };
    while(result.iterations<limit && result.residual>tol) {
        const auto before_recycle=std::chrono::steady_clock::now();
        bool projected=false;
#pragma omp parallel for schedule(static) reduction(||:projected)
        for(int s=0;s<12;++s) {
            auto& q=states[s];q.rank=recycle && use_recycle?recycle->sector(s).rank():0;
            q.couplings.assign(size_t(q.rank)*restart,Complex(0));
            std::fill(q.raw_h.begin(),q.raw_h.end(),Complex(0));
            if(q.rank){recycle->sector(s).correct(x+offsets[s],r.data()+offsets[s]);projected=true;}
        }
        if(recycle)result.recycle_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before_recycle).count();
        // Approximate recycled images cannot accept a solve or make a
        // zero-iteration loop when mixed and strict actions differ.
        if(projected && norm(r.data(),n)<=tol*bn) {
            check_strict();
            if(result.residual<=tol)break;
            use_recycle=false;++result.recycle_fallbacks;
            for(auto& q:states){q.rank=0;q.couplings.clear();}
        }
        for(int s=0;s<12;++s) {
            auto& q=states[s];const int lo=offsets[s],hi=offsets[s+1];
            const double rn=norm(r.data()+lo,hi-lo);q.used=0;q.active=rn>inner_factor*target;q.projected=rn;
            std::fill(q.h.begin(),q.h.end(),Complex(0));std::fill(q.g.begin(),q.g.end(),Complex(0));q.g[0]=rn;
            if(q.active) {
                q.basis.reserve(size_t(hi-lo)*(restart+1));q.basis.resize(hi-lo);
                for(int i=lo;i<hi;++i)q.basis[i-lo]=r[i]/rn;
            } else std::vector<BasisEntry>().swap(q.basis);
        }
        size_t basis_bytes=0;int active_sectors=0;
        for(const auto& q:states){basis_bytes+=q.basis.capacity()*sizeof(BasisEntry);active_sectors+=q.active;}
        result.basis_peak_bytes=std::max(result.basis_peak_bytes,basis_bytes);
        if(verbose)std::printf("  [sector basis] active=%d reserved_MiB=%.3f full_MiB=%.3f\n",active_sectors,
            basis_bytes/1048576.,double(n)*(restart+1)*sizeof(BasisEntry)/1048576.);
        // The projection schedules an FP64 evaluation. Only a measured residual
        // below the requested threshold completes the early restart stage.
        const bool may_restart=awaiting_true_restart;
        bool early_restart=false;
        for(int col=0;col<restart && result.iterations<limit;++col) {
            bool any=false;for(const auto& q:states)any=any||q.active;if(!any)break;
            for(int s=0;s<12;++s)for(int i=offsets[s];i<offsets[s+1];++i)
                action_input[i]=states[s].active?Complex(states[s].basis[size_t(col)*(offsets[s+1]-offsets[s])+i-offsets[s]]):Complex(0);
            const auto before=std::chrono::steady_clock::now();action(action_input.data(),w.data());
            const auto after=std::chrono::steady_clock::now();result.action_seconds+=std::chrono::duration<double>(after-before).count();
            // Parallelize across sectors, not individual dot products; each
            // thread owns its Hessenberg block and a disjoint vector segment.
#pragma omp parallel for schedule(static)
            for(int s=0;s<12;++s) {
                auto& q=states[s];const int lo=offsets[s],hi=offsets[s+1];
                if(!q.active)continue;
                const int width=hi-lo;q.basis.resize(size_t(col+2)*width);
                BasisEntry* next_basis=q.basis.data()+size_t(col+1)*width;
                if(q.rank) {
                    const auto& space=recycle->sector(s);
                    if(adaptive_projection)space.project_sector(w.data()+lo,col,restart,q.couplings);
                    else space.project(w.data()+lo,col,restart,q.couplings);
                }
                const double next=sector_orthogonalize(q.basis.data(),w.data()+lo,width,col,restart,q.h.data());
                q.h[size_t(col+1)*restart+col]=next;
                if(recycle)for(int row=0;row<=col+1;++row)q.raw_h[size_t(row)*restart+col]=q.h[size_t(row)*restart+col];
                for(int i=lo;i<hi;++i)next_basis[i-lo]=next>1e-300?w[i]/next:Complex(0);
                for(int row=0;row<col;++row) {
                    const Complex a=q.h[size_t(row)*restart+col],bb=q.h[size_t(row+1)*restart+col];
                    q.h[size_t(row)*restart+col]=std::conj(q.c[row])*a+std::conj(q.s[row])*bb;
                    q.h[size_t(row+1)*restart+col]=-q.s[row]*a+q.c[row]*bb;
                }
                const Complex a=q.h[size_t(col)*restart+col],bb=q.h[size_t(col+1)*restart+col];
                const double d=std::hypot(std::abs(a),std::abs(bb));
                q.c[col]=d>1e-300?a/d:Complex(1);q.s[col]=d>1e-300?bb/d:Complex(0);
                q.h[size_t(col)*restart+col]=std::conj(q.c[col])*a+std::conj(q.s[col])*bb;
                q.h[size_t(col+1)*restart+col]=0;
                q.g[col+1]=-q.s[col]*q.g[col];q.g[col]=std::conj(q.c[col])*q.g[col];
                q.used=col+1;q.projected=std::abs(q.g[col+1]);++result.sector_iterations[s];
                if(q.projected<inner_factor*target || next<1e-300)q.active=false;
            }
            ++result.iterations;result.orthogonalization_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-after).count();
            double projected2=0;for(const auto& q:states)projected2+=q.projected*q.projected;
            if(verbose)std::printf("  [T sector GMRES %d] projected %.6e elapsed_s=%.3f\n",result.iterations,std::sqrt(projected2)/bn,
                std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
            // Match the adaptive global GMRES acceptance attempt. Waiting
            // for every individual sector to hit its budget can oversolve
            // the complete packed RHS. The strict gate still decides.
            if(std::sqrt(projected2)<=inner_factor*tol*bn)break;
            if(may_restart && std::sqrt(projected2)<=restart_trigger*bn) {
                early_restart=true;
                break;
            }
        }
        double projected2=0;bool any_active=false;
        for(const auto& q:states){projected2+=q.projected*q.projected;any_active=any_active||q.active;}
        const double projected_norm=std::sqrt(projected2);
        ++cycles;
        // Defer at most one scheduled replacement after anchoring to a true
        // residual. An early termination, final iteration or near-target
        // acceptance attempt still performs the original strict action.
        const bool extend_cycle=adaptive_checks && result.strict_checks>0 &&
            result.residual>4*tol && cycles==strict_interval && projected_norm<=2*tol*bn;
        const bool verify=early_restart || projected_norm<=std::max(1.,inner_factor)*tol*bn ||
            result.iterations>=limit || !any_active || (cycles>=strict_interval && !extend_cycle);
        for(int s=0;s<12;++s) {
            auto& q=states[s];const int used=q.used;
            for(int row=used-1;row>=0;--row) {
                Complex v=q.g[row];for(int col=row+1;col<used;++col)v-=q.h[size_t(row)*restart+col]*q.y[col];
                if(std::abs(q.h[size_t(row)*restart+row])<1e-300)throw std::runtime_error("singular sector Arnoldi projection");
                q.y[row]=v/q.h[size_t(row)*restart+row];
            }
            if(!verify) {
                std::fill(q.rc.begin(),q.rc.end(),Complex(0));q.rc[used]=q.g[used];
                for(int row=used-1;row>=0;--row){const Complex a=q.rc[row],bb=q.rc[row+1];q.rc[row]=q.c[row]*a-std::conj(q.s[row])*bb;q.rc[row+1]=q.s[row]*a+std::conj(q.c[row])*bb;}
            }
            for(int i=offsets[s];i<offsets[s+1];++i) {
                const int width=offsets[s+1]-offsets[s],local=i-offsets[s];
                Complex update=0,residual=0;
                for(int col=0;col<used;++col){
                    const Complex v(q.basis[size_t(col)*width+local]);
                    update+=v*q.y[col];
                    if(!verify)residual+=v*q.rc[col];
                }
                w[i]=update;if(!verify && used)r[i]=residual+Complex(q.basis[size_t(used)*width+local])*q.rc[used];
            }
            if(q.rank)recycle->sector(s).subtract_coupled_update(w.data()+offsets[s],q.y.data(),used,q.couplings,restart,q.rank);
            for(int i=offsets[s];i<offsets[s+1];++i)x[i]+=w[i];
        }
        if(recycle) {
            const auto before=std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
            for(int s=0;s<12;++s) {
                auto& q=states[s];const int lo=offsets[s],count=offsets[s+1]-lo;
                const Action identity=[&](const Complex* a,Complex* out){std::copy(a,a+count,out);};
                recycle->sector(s).learn_strided(q.basis.data(),count,q.raw_h,restart,q.used,identity,q.couplings,q.rank,refresh_interval,fast_update);
            }
            result.recycle_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
        }
        if(verify) {
            // A loose first pass only needs a defect for iterative refinement.
            // An approximate image may start a correction, but cannot accept a
            // solution, be the final check at the limit, or be used twice.
            if(!early_restart && first_replacement && !tried_replacement && result.strict_checks==0 &&
               first_pass_factor>1 && result.iterations>0 && result.iterations<limit &&
               projected_norm>tol*bn) {
                tried_replacement=true;
                first_replacement(x,w.data());
                for(int i=0;i<n;++i)r[i]=b[i]-w[i];
                const double estimate=norm(r.data(),n)/bn;
                if(std::isfinite(estimate) && estimate>4*tol && estimate<1.) {
                    result.residual=estimate;
                    cycles=0;
                    inner_factor=adaptive_checks?1.7*projected_factor:projected_factor;
                    // The intermediate operator may hit its accuracy floor before the
                    // projected residual reaches tolerance. Switch to a true residual
                    // earlier in this one cycle sequence; check_strict resets the factor.
                    inner_factor=std::max(inner_factor,std::min(post_intermediate_factor,.25*estimate/tol));
                    if(verbose)std::printf("  [sector GMRES] intermediate residual %.6e\n",estimate);
                    continue;
                }
            }
            check_strict();
            if(awaiting_true_restart && result.residual<=true_restart_at) {
                awaiting_true_restart=false;
                if(verbose)std::printf("  [X true restart] iteration=%d projected=%.12e actual=%.12e\n",
                                      result.iterations,projected_norm/bn,result.residual);
            } else if(early_restart) {
                // Starting again at b-Ax is valid even when the projection
                // was optimistic. Use the measured gap to schedule the retry.
                restart_trigger=std::min(.5*restart_trigger,
                    .5*true_restart_at*(projected_norm/bn)/result.residual);
                if(verbose)std::printf("  [X restart probe] iteration=%d projected=%.12e actual=%.12e\n",
                                      result.iterations,projected_norm/bn,result.residual);
            }
        }else ++result.deferred_strict_checks;
    }
    result.recycle_rank=recycle?recycle->rank():0;
    result.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();return result;
}
inline SectorResult sector_gmres(const Action& action,const Action& strict,
        const Complex* b,Complex* x,const std::array<int,13>& offsets,
        int restart,double tol,int limit,bool verbose=true,int strict_interval=4,
        SectorRecycleSpace* recycle=nullptr,double projected_factor=.5,double first_pass_factor=0,
        const Action& first_replacement=Action(), double true_restart_at=0.) {
    // Only the normalized Arnoldi vectors change storage precision. Inner
    // products, solution updates, recycle images and true residuals stay FP64.
    const char* setting=std::getenv("BEM_SECTOR_ARNOLDI_FP32");
    if(setting && std::strcmp(setting,"0") && std::strcmp(setting,"1"))
        throw std::invalid_argument("BEM_SECTOR_ARNOLDI_FP32 must be 0 or 1");
    const auto solve=setting && !std::strcmp(setting,"1")
        ? sector_gmres_storage<std::complex<float>> : sector_gmres_storage<Complex>;
    return solve(action,strict,b,x,offsets,restart,tol,limit,verbose,strict_interval,recycle,
                 projected_factor,first_pass_factor,first_replacement,true_restart_at);
}
}
#endif
