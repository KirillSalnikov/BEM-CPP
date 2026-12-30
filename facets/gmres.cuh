#pragma once
// Restarted global GMRES with two-pass classical Gram-Schmidt. The short
// Hessenberg system and complex Givens rotations are kept in FP64 on host.
// Always evaluate the true residual with a fresh application before exit.
struct Rotation {
    double c;
    Z s;
    void apply(Z& u,Z& v)const {
        const Z a=c*u+s*v;
        v=c*v-std::conj(s)*u;u=a;
    }
    static Rotation make(Z a,Z b) {
        const double x=std::abs(a),y=std::abs(b),r=std::hypot(x,y);
        if(!r)return {1.,0.};
        return {x/r,(x?a/x:Z(1.))*std::conj(b)/r};
    }
};
// One projected system per right-hand side. Reuse this exact arithmetic
// for the ordinary, recycled and paired Arnoldi recurrences.
struct Projection {
    std::vector<float2> host;
    std::vector<Rotation> rot;
    Matrix<Z> h;
    std::vector<Z> b;
    explicit Projection(int steps):host(steps),rot(steps),h(steps+1,steps),b(steps+1) {}
    void reset(double rnorm) {
        std::fill(b.begin(),b.end(),Z{});
        b[0]=rnorm;
    }
    template<class Norm>
    double project(cublasHandle_t handle,int j,int n,DeviceBuffer<float2>& basis,
                   DeviceBuffer<float2>& coef,const Norm& norm) {
        const float2 one{1.f,0.f},minus{-1.f,0.f},zero{};
        float2* w=basis.ptr+size_t(j+1)*n;
        std::fill_n(h.col(j),j+2,Z{});
        for(int rep=0;rep<2;++rep) {
            checked(cublasCgemv(handle,CUBLAS_OP_C,n,j+1,&one,basis.ptr,n,w,1,&zero,coef.ptr,1),
                    "GMRES inner products");
            checked(cublasCgemv(handle,CUBLAS_OP_N,n,j+1,&minus,basis.ptr,n,coef.ptr,1,&one,w,1),
                    "GMRES projection");
            coef.get(host.data(),j+1);
            for(int l=0;l<=j;++l)h(l,j)+=Z(host[l].x,host[l].y);
        }
        const double length=norm(w);
        h(j+1,j)=length;
        for(int l=0;l<j;++l)rot[l].apply(h(l,j),h(l+1,j));
        rot[j]=Rotation::make(h(j,j),h(j+1,j));
        rot[j].apply(h(j,j),h(j+1,j));rot[j].apply(b[j],b[j+1]);
        return length;
    }
    void backsolve(int k,DeviceBuffer<float2>& coef) {
        for(int j=k-1;j>=0;--j) {
            Z y=b[j];
            for(int l=j+1;l<k;++l)y-=h(j,l)*b[l];
            if(!(std::abs(h(j,j))>1.e-25))throw std::runtime_error("GMRES breakdown");
            b[j]=y/h(j,j);host[j]={float(b[j].real()),float(b[j].imag())};
        }
        coef.put(host.data(),k);
    }
    static bool early(const KrylovOptions& opts,KrylovStats& stats,bool direct,bool first,
                      int k,int standard,double estimate,double rnorm) {
        if(opts.tuned_waves && !direct && !stats.ml_rejected && !stats.ml_slower &&
           first && k<standard && stats.ml_gap>0. && estimate<=1.1*stats.ml_gap*rnorm) {
            ++stats.early_checks;
            return true;
        }
        return false;
    }
};
template<class Action,class Preconditioner=void>
inline void solve(Action& op,cublasHandle_t handle,C* data,const KrylovOptions& opts,
                  Preconditioner* pre=nullptr,const C* initial=nullptr) {
    auto& stats=op.stats;
    const int n=8*op.view.nodes,bank=opts.recycle,steps=opts.restart+bank;
    if(bank<0 || bank>opts.restart/2 || opts.check_period<1)
        throw std::invalid_argument("invalid GMRES restart policy");
    // Reserve room for linked correction/image pairs. Each image is
    // r_before-r_after. No new operator call is needed for an augmentation.
    int live=0,slot=0,deferred=0;
    const int first_cycle=stats.cycles;
    DeviceBuffer<float2> updates,images;
    if(bank) {
        updates.reserve(size_t(n)*bank);
        images.reserve(size_t(n)*(bank+1));
    }
    DeviceBuffer<float2> rhs,x,basis,coef;
    DeviceBuffer<float2> transformed,correction;
    if constexpr(!std::is_void_v<Preconditioner>) {
        transformed.reserve(n);
        if(opts.check_period>1)correction.reserve(n);
    }
    rhs.put(reinterpret_cast<float2*>(data),n);
    scale_input<<<(n+127)/128,128>>>(n,op.view.mat.scale,reinterpret_cast<F*>(rhs.ptr));
    checked(cudaGetLastError(),"scale incident fields");
    x.reserve(n);
    checked(cudaMemset(x.ptr,0,n*sizeof(float2)),"initial GMRES guess");
    basis.reserve(size_t(n)*(steps+1));coef.reserve(steps);
    const float2 one{1.f,0.f},minus{-1.f,0.f},zero{};
    auto norm=[&](float2* a) {
        float value;
        checked(cublasScnrm2(handle,n,a,1,&value),"GMRES norm");
        if(!std::isfinite(value))throw std::runtime_error("nonfinite GMRES norm");
        return double(value);
    };
    auto scale=[&](float2* a,double v) {
        if(!(v>0.))throw std::runtime_error("GMRES zero vector");
        const float factor=float(1./v);
        checked(cublasCsscal(handle,n,&factor,a,1),"scale GMRES vector");
    };
    const double bnorm=norm(rhs.ptr);
    if(!(bnorm>0.))throw std::runtime_error("GMRES received empty incident field");
    double rnorm=bnorm;
    if(initial) {
        // Verify any candidate (including a neighboring quadrature)
        // with a fresh direct product before accepting or restarting.
        if constexpr(!std::is_void_v<Preconditioner>)++stats.initial_products;
        x.put(reinterpret_cast<const float2*>(initial),n);
        op.apply(x.ptr,basis.ptr,true);
        checked(cublasCscal(handle,n,&minus,basis.ptr,1),"negative initial product");
        checked(cublasCaxpy(handle,n,&one,rhs.ptr,1,basis.ptr,1),"initial residual");
        rnorm=norm(basis.ptr);
        if(rnorm<=opts.tolerance*bnorm) {
            stats.residual=rnorm/bnorm;
            x.get(reinterpret_cast<float2*>(data),n);
            return;
        }
    }
    if(!initial || rnorm>=bnorm) {
        checked(cublasCcopy(handle,n,rhs.ptr,1,basis.ptr,1),"initial residual");
        if(initial) {
            if constexpr(!std::is_void_v<Preconditioner>)++stats.initial_rejected;
            checked(cudaMemset(x.ptr,0,n*sizeof(float2)),"discard initial guess");
        }
        rnorm=bnorm;
    }
    bool direct=false;
    double verified=rnorm;
    bool reliable=true;
    Projection projected(steps);
    auto& host=projected.host;
    auto& rot=projected.rot;
    auto& b=projected.b;
    while(true) {
        if(stats.iterations>=opts.limit)throw std::runtime_error("GMRES iteration limit reached");
        ++stats.cycles;
        auto copy=[&](const float2* a,float2* z) {
            checked(cublasCcopy(handle,n,a,1,z,1),"save recycled direction");
        };
        if(bank)copy(basis.ptr,images.ptr+size_t(bank)*n);
        scale(basis.ptr,rnorm);
        projected.reset(rnorm);
        int k=0;
        const int standard=std::min(opts.restart,opts.limit-stats.iterations);
        bool ran_full=false;
        for(int j=0;j<standard+live;++j) {
            float2* u=basis.ptr+size_t(j)*n;
            float2* w=u+n;
            if(j>=standard) {
                ++stats.reused;
                copy(images.ptr+size_t(j-standard)*n,w);
            } else {
                ++stats.iterations;
                if constexpr(std::is_void_v<Preconditioner>)op.apply(u,w,direct);
                else {
                    pre->apply(u,transformed.ptr);
                    op.apply(transformed.ptr,w,direct);
                }
            }
            const double length=projected.project(handle,j,n,basis,coef,norm);
            k=j+1;
            if(length<1.e-12 || std::abs(b[k])<=opts.tolerance*bnorm*.8)break;
            // The very first wave product was compared with a direct
            // evaluation. At this scale it can be cheaper to measure the
            // defect and restart than to minimize the projected residual
            // further. This is never an acceptance or a deferred check.
            if(Projection::early(opts,stats,direct,stats.cycles==first_cycle+1,k,standard,
                                 std::abs(b[k]),rnorm))break;
            scale(w,length);
            ran_full=(k==standard+live);
        }
        projected.backsolve(k,coef);
        float2* update=correction.ptr?correction.ptr:basis.ptr+size_t(k)*n;
        if(!bank && std::is_void_v<Preconditioner>) {
            checked(cublasCgemv(handle,CUBLAS_OP_N,n,k,&one,basis.ptr,n,coef.ptr,1,&one,x.ptr,1),
                    "GMRES solution");
        } else {
            checked(cublasCgemv(handle,CUBLAS_OP_N,n,std::min(k,standard),&one,basis.ptr,n,
                    coef.ptr,1,&zero,update,1),"GMRES correction");
            if constexpr(!std::is_void_v<Preconditioner>) {
                pre->apply(update,transformed.ptr);
                update=transformed.ptr;
            }
            if(k>standard)
                checked(cublasCgemv(handle,CUBLAS_OP_N,n,k-standard,&one,updates.ptr,n,
                        coef.ptr+standard,1,&one,update,1),"augmented solution");
            checked(cublasCaxpy(handle,n,&one,update,1,x.ptr,1),"GMRES update");
            if(bank)copy(update,updates.ptr+size_t(slot)*n);
        }
        // Reconstruct Q*(beta e1-Hy) from the inverse Givens rotations.
        // Never defer the first or the last check, nor one near convergence
        // or stagnation. Preserve the final Arnoldi column when applying
        // the right inverse. Recycling always needs a verified image.
        const double estimate=std::abs(b[k]);
        const bool predict=ran_full && !bank && reliable && !direct &&
            stats.cycles>first_cycle+1 && stats.iterations<opts.limit && deferred+1<opts.check_period &&
            estimate<.75*rnorm && estimate>4.*opts.tolerance*bnorm;
        if(predict) {
            std::fill_n(b.begin(),k,Z{});
            for(int j=k-1;j>=0;--j)Rotation{rot[j].c,-rot[j].s}.apply(b[j],b[j+1]);
            for(int j=0;j<k;j++)host[j]={float(b[j+1].real()),float(b[j+1].imag())};
            coef.put(host.data(),k);
            const float2 first{float(b[0].real()),float(b[0].imag())};
            checked(cublasCgemv(handle,CUBLAS_OP_N,n,k,&one,basis.ptr+n,n,coef.ptr,1,&first,
                                basis.ptr,1),"GMRES restart residual");
            rnorm=norm(basis.ptr);
            ++deferred;
            ++stats.estimated;
            std::cerr<<"GMRES "<<stats.iterations<<" projected residual "<<rnorm/bnorm<<"\n";
            continue;
        }
        op.apply(x.ptr,basis.ptr,true);
        checked(cublasCscal(handle,n,&minus,basis.ptr,1),"negative product");
        checked(cublasCaxpy(handle,n,&one,rhs.ptr,1,basis.ptr,1),"GMRES residual");
        const double previous=verified;
        verified=rnorm=norm(basis.ptr);
        // Disable skipped checks if the discrepancy from the projected
        // problem is larger than the expected gain of another cycle.
        if(verified>2.*estimate)reliable=false;
        deferred=0;
        // Keep the solution but fall back to the exact operator on stagnation.
        if(rnorm>=.8*previous)direct=true;
        stats.residual=rnorm/bnorm;
        std::cerr<<"GMRES "<<stats.iterations<<" relative residual "<<stats.residual
                 <<", operator "<<stats.apply<<" s, estimate "<<estimate/bnorm<<"\n";
        if(stats.residual<=opts.tolerance)break;
        if(stats.iterations>=opts.limit)throw std::runtime_error("GMRES iteration limit reached");
        if(bank) {
            float2* v=updates.ptr+size_t(n)*slot;
            float2* av=images.ptr+size_t(n)*slot;
            copy(images.ptr+size_t(n)*bank,av);
            checked(cublasCaxpy(handle,n,&minus,basis.ptr,1,av,1),"GMRES residual difference");
            const double length=norm(av);
            if(length>1.e-12*bnorm) {
                scale(v,length);scale(av,length);
                live=std::min(bank,live+1);
                slot=(slot+1)%bank;
            } else {live=slot=0;}
        }
    }
    x.get(reinterpret_cast<float2*>(data),n);
}
