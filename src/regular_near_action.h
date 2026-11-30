#ifndef BEM_REGULAR_NEAR_ACTION_H
#define BEM_REGULAR_NEAR_ACTION_H
#include "external_fft_action.h"
#include "gpu_select.h"
#include "muller_fmm.h"
#include <chrono>
#include <cstdio>

// An experimental full-precision regular near service for the ref7 reference prism.
// Far fields, the mass matrix and the singular correction remain native.
class RegularNearAction {
    using C=std::complex<double>;
    using Clock=std::chrono::steady_clock;
    ExternalFFTAction near_;
    std::vector<C> buffer_;
public:
    const bool complete;
    double audit_error=0,audit_seconds=0;
    RegularNearAction(const std::string& path,int n,int ref,double ka,C ri,double aspect,int duffy,bool full=false)
        :near_(path,n,ref,ka,ri,aspect,7,duffy,full?ExternalFFTAction::Role::FullStrict:ExternalFFTAction::Role::RegularNear),
         buffer_(full?0:n),complete(full){}
    void apply(MullerFmmOperator& op,const C* x,C* y){
        if(complete){near_.apply(x,y);return;}
        const auto start=Clock::now();
        near_.begin(x);
        const auto sent=Clock::now();
        {
            struct Restore {
                bool& a;bool& b;
                ~Restore(){a=true;b=true;}
            };
            Restore restore{op.fmm_exterior.p2p_enabled,op.fmm_interior.p2p_enabled};
            op.fmm_exterior.p2p_enabled=false;op.fmm_interior.p2p_enabled=false;
            op.matvec_strict(x,y);
        }
        const auto far_done=Clock::now();
        near_.finish(buffer_.data());
        for(size_t i=0;i<buffer_.size();++i)y[i]+=buffer_[i];
        if(bem_env_flag_enabled("BEM_TMATRIX_REGULAR_NEAR_PROFILE")){
            const auto done=Clock::now();
            auto sec=[](Clock::duration d){return std::chrono::duration<double>(d).count();};
            std::fprintf(stderr,"[regular near split] send=%.9f far_mass_duffy=%.9f wait_receive_add=%.9f wall=%.9f\n",
                sec(sent-start),sec(far_done-sent),sec(done-far_done),sec(done-start));
        }
    }
    void audit(MullerFmmOperator& op,const std::vector<C>& x,const std::vector<C>& native){
        std::vector<C> actual(x.size());
        const auto start=std::chrono::steady_clock::now();apply(op,x.data(),actual.data());
        audit_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        long double err=0,mag=0;
        for(size_t i=0;i<x.size();++i){err+=std::norm(actual[i]-native[i]);mag+=std::norm(native[i]);}
        audit_error=std::sqrt(double(err/std::max(mag,1.e-300L)));
        if(!std::isfinite(audit_error) || audit_error>1.e-10)
            throw std::runtime_error("external Muller action failed original strict comparison");
    }
};
#endif
