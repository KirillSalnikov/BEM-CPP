#pragma once
// Stream two incident fields through independent restarted GMRES solves.
// A pair can terminate at different iterations. Shared applications count
// as two products, and only the iteration with both lanes active is fused.
// Kept separate from the recycling and deferred-check extensions.
// Persistent states are separate for each direction. The only shared operations
// are linear matvecs. Arnoldi coefficients, true residuals and restarts are local.
struct RaySolve {
    cublasHandle_t handle;
    const KrylovOptions& opts;
    const int n,steps;
    int j=0,cap=0,iterations=0,cycles=0;
    bool direct=false,done=false;
    const float2 one{1.f,0.f},minus{-1.f,0.f},zero{};
    DeviceBuffer<float2> rhs,x,basis,coef,transformed;
    Projection projected;
    double bnorm=0,rnorm=0;
    float2* u(){return basis.ptr+size_t(j)*n;}
    float2* w(){return u()+n;}
    RaySolve(cublasHandle_t blas,const KrylovOptions& mode,int points) : handle(blas),opts(mode),
        n(8*points),steps(mode.restart),projected(steps) {
        rhs.reserve(n);x.reserve(n);basis.reserve(size_t(n)*(steps+1));
        coef.reserve(steps);transformed.reserve(n);
    }
    double norm(float2* a) {
        float v=0;
        checked(cublasScnrm2(handle,n,a,1,&v),"lane norm");
        if(!std::isfinite(v))throw std::runtime_error("nonfinite GMRES norm");
        return v;
    }
    void scale(float2* u,double length) {
        if(!(length>0.))throw std::runtime_error("GMRES zero vector");
        float s=float(1./length);
        checked(cublasCsscal(handle,n,&s,u,1),"scale GMRES lane");
    }
    double residual() {
        checked(cublasCscal(handle,n,&minus,basis.ptr,1),"negative product");
        checked(cublasCaxpy(handle,n,&one,rhs.ptr,1,basis.ptr,1),"GMRES residual");
        return norm(basis.ptr);
    }
    void cycle(Operator& op) {
        if(iterations>=opts.limit)throw std::runtime_error("GMRES iteration limit reached");
        ++cycles;++op.stats.cycles;
        cap=std::min(steps,opts.limit-iterations);
        j=0;
        projected.reset(rnorm);
        scale(basis.ptr,rnorm);
    }
    void begin(Operator& op,const C* src,const C* initial) {
        rhs.put(reinterpret_cast<const float2*>(src),n);
        scale_input<<<(n+127)/128,128>>>(n,op.view.mat.scale,reinterpret_cast<F*>(rhs.ptr));
        checked(cudaGetLastError(),"scale paired field");
        bnorm=norm(rhs.ptr);
        if(!(bnorm>0.))throw std::runtime_error("empty GMRES lane");
        if(initial){
            x.put(reinterpret_cast<const float2*>(initial),n);
            ++op.stats.initial_products;
            op.apply(x.ptr,basis.ptr,true);
            rnorm=residual();
            if(rnorm<=opts.tolerance*bnorm){done=true;return;}
        }
        if(!initial || rnorm>=bnorm){
            if(initial)++op.stats.initial_rejected;
            checked(cudaMemset(x.ptr,0,n*sizeof(float2)),"initial GMRES lane");
            checked(cublasCcopy(handle,n,rhs.ptr,1,basis.ptr,1),"initial lane residual");
            rnorm=bnorm;
        }
        cycle(op);
    }
    void finish(Operator& op,RightInverse& pre) {
        const int k=j+1;
        projected.backsolve(k,coef);
        checked(cublasCgemv(handle,CUBLAS_OP_N,n,k,&one,basis.ptr,n,coef.ptr,1,
                           &zero,w(),1),"GMRES lane correction");
        pre.apply(w(),transformed.ptr);
        checked(cublasCaxpy(handle,n,&one,transformed.ptr,1,x.ptr,1),"GMRES lane update");
        op.apply(x.ptr,basis.ptr,true);
        const double before=rnorm;
        rnorm=residual();
        if(rnorm>=.8*before)direct=true;
        if(rnorm/bnorm<=opts.tolerance)done=true;
        else cycle(op);
    }
    void advance(Operator& op,RightInverse& pre) {
        ++iterations;
        const double length=projected.project(handle,j,n,basis,coef,[this](float2* v){return norm(v);});
        const int k=j+1;
        const double estimate=std::abs(projected.b[k]);
        if(length<1.e-12 || estimate<=opts.tolerance*bnorm*.8 || k==cap ||
           Projection::early(opts,op.stats,direct,cycles==1,k,cap,estimate,rnorm))finish(op,pre);
        else {scale(w(),length);++j;}
    }
};
struct RayProducts {
    DeviceBuffer<float2> tmp,out;
    DeviceBuffer<float4> currents;
    void invert(LocalBlocks& inv,RaySolve& a,RaySolve& b) {
        const int w=2*inv.b,size=2*w*inv.count;
        auto gather=[&](RaySolve& x,float2* buf){
            local_fields<false><<<(size+255)/256,256>>>(inv.n,inv.b,size,inv.ids.ptr,inv.root,
                reinterpret_cast<F*>(x.u()),reinterpret_cast<F*>(buf));
        };
        auto scatter=[&](RaySolve& x,float2* buf){
            local_fields<true><<<(size+255)/256,256>>>(inv.n,inv.b,size,inv.ids.ptr,inv.half_inverse,
                reinterpret_cast<F*>(buf),reinterpret_cast<F*>(x.transformed.ptr));
        };
        tmp.reserve(inv.rhs.capacity);out.reserve(inv.out.capacity);
        gather(a,inv.rhs.ptr);gather(b,tmp.ptr);
        block_rhs<8,true><<<dim3(w/32,inv.count,2),dim3(32,8)>>>(w,inv.packed.ptr,inv.rhs.ptr,inv.out.ptr,tmp.ptr,out.ptr);
        scatter(a,inv.out.ptr);scatter(b,out.ptr);
        checked(cudaGetLastError(),"paired Schur blocks");
    }
    void product(Operator& op,RaySolve& x,RaySolve& y) {
        const double tic=seconds();
        auto& ml=*op.ml_solver;
        int n=op.view.nodes;
        op.source.reserve(size_t(n)*8);
        op.view.source=op.source.ptr;
        currents.reserve(size_t(n)*8);
        Layout first=op.view,second=op.view;
        second.source=currents.ptr;
        auto a0=reinterpret_cast<F*>(x.transformed.ptr),a1=reinterpret_cast<F*>(y.transformed.ptr);
        auto b0=reinterpret_cast<F*>(x.w()),b1=reinterpret_cast<F*>(y.w());
        expand_currents<<<(n+127)/128,128>>>(first,a0);
        expand_currents<<<(n+127)/128,128>>>(second,a1);
        auto owner=ml.layers[0][0]->owner.ptr;
        auto order=ml.layers[0][0]->a.ids;
        distant_field<true,false,true,int,false,false,true><<<(n+1)/2,dim3(32,2)>>>(
            first,b0,0,ml.offset.ptr,nullptr,ml.local.ptr,owner,order,Correction::radius,second.source,b1);
        // Share the existing angular workspace between sequential wave transfers.
        ml.apply(first,b0);
        ml.apply(second,b1);
        corrected_field<false,true><<<(n+3)/4,dim3(32,4)>>>(first,a0,b0,0,n,nullptr,a1,b1);
        checked(cudaGetLastError(),"paired wave products");
        checked(cudaDeviceSynchronize(),"paired evaluation");
        op.stats.apply+=seconds()-tic;
        op.stats.ml_applications+=2;
        op.stats.applications+=2;
    }
};

inline bool paired_batch(Operator& op,RightInverse& pre,C* field,int count,
        const KrylovRay* ray,const KrylovOptions& opts,cublasHandle_t handle,const Products& g,
        SurfaceSeed* old,SurfaceSeed* next,int& total,double& worst) {
    if(!opts.paired || count<2 || count%2 || !ray || !ray->incident || !pre.local || !pre.local->packed.ptr ||
       pre.coarse || opts.refine || !op.fast || opts.check_period!=1 || opts.recycle ||
       op.stats.host || op.panels.mode || op.rev.ptr || op.bands.size()!=1 || !op.resident ||
       op.bands[0].first!=0 || op.bands[0].end!=op.view.nodes || !op.ml_solver)
        return false;
    auto& inv=*pre.local;
    auto& result=op.stats;
    const size_t n=size_t(op.view.nodes)*8;
    const size_t extra=sizeof(float2)*(n*(opts.restart+4)+opts.restart+inv.rhs.capacity+inv.out.capacity)+n*sizeof(float4);
    if(result.peak+extra>opts.budget)return false;
    size_t available,device;
    checked(cudaMemGetInfo(&available,&device),"ray budget");
    if(available<2*extra+(256ULL<<20))return false;
    result.peak+=extra;
    std::vector<C> data(2*n),initial(old?n:0);
    result.paired_bytes=extra;
    for(int first=0;first<count;first+=2) {
        {
            RaySolve a(handle,opts,op.view.nodes),b(handle,opts,op.view.nodes);
            RayProducts pair;
            RaySolve* lanes[2]={&a,&b};
            for(int l=0;l<2;l++) {
                ray->incident(first+l);
                if(old) {
                    const double tic=seconds();
                    old->interpolate(g,first+l,initial.data());
                    result.interpolate_s+=seconds()-tic;
                }
                lanes[l]->begin(op,field,old?initial.data():nullptr);
            }
            while(!a.done || !b.done) {
                if(!a.done && !b.done)pair.invert(inv,a,b);
                else for(auto m:lanes)if(!m->done)pre.apply(m->u(),m->transformed.ptr);
                if(!a.done && !b.done && !a.direct && !b.direct && result.ml_applications &&
                   !result.ml_slower && !result.ml_rejected){
                    pair.product(op,a,b);++result.paired_products;
                }
                else for(auto m:lanes)if(!m->done)op.apply(m->transformed.ptr,m->w(),m->direct);
                for(auto m:lanes)if(!m->done)m->advance(op,pre);
            }
            for(int l=0;l<2;l++) {
                auto& v=*lanes[l];
                total+=v.iterations;
                worst=std::max(worst,v.rnorm/v.bnorm);
                v.x.get(reinterpret_cast<float2*>(data.data()+n*l),n);
            }
        }
        for(int t=0;t<2;t++) {
            std::copy_n(data.data()+n*t,n,field);
            if(next)next->save(first+t,field);
            size_t projection=ray->observe(first+t);
            result.peak=std::max(result.peak,op.tables+result.block_bytes+n*sizeof(float4)+projection);
            if(result.peak>opts.budget)throw std::runtime_error("paired ray arrays exceed budget");
        }
    }

    return true;
}
