// Orthogonal D6h transform of an entire pair of incident fields. There are
// eight scalar and four 2D real representations. Each carries 2*d RHS.
// A single physical-space pFFT advances all 12 block Arnoldi processes.
#pragma once
struct SectorView {
    int width,capacity;
    const float* elements;
    F* basis;
};
template<bool inverse>
__global__ void orbit_transform(SectorView s,int step,F* physical) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=s.width)return;
    const int k=blockIdx.y%24,p=blockIdx.y/24;
    auto cell=[&](int m) {
        const int d=m<8?1:2;
        const int offset=m<8?m:8+(m-8)/4*4;
        const int row=(m-offset)/d,col=(m-offset)%d;
        return s.basis+i+size_t(s.width)*(2*offset*s.capacity+d*(step*2*d+2*col+p)+row);
    };
    F r{};
    if constexpr(!inverse) {
        for(int g=0;g<24;g++) {
            const float a=signature(g,i%4)*s.elements[24*k+g];
            r=r+physical[(g+24*p)*s.width+i]*a;
        }
        *cell(k)=r;
    } else {
        for(int m=0;m<24;m++)r=r+(*cell(m))*s.elements[24*m+k];
        physical[(k+24*p)*s.width+i]=r*signature(k,i%4);
    }
}

template<int b>
__global__ void normalize_columns(int m,int stride,F* x,const F* r) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=m)return;
    x+=size_t(blockIdx.y)*stride;
    r+=blockIdx.y*b*b;
    F q[b]{};
    #pragma unroll
    for(int k=0;k<b;k++) {
        F y=x[i+k*m];
        #pragma unroll
        for(int l=0;l<k;l++)y=y-q[l]*r[l+k*b];
        q[k]=y*(1.f/r[k+k*b].x);
        x[i+k*m]=q[k];
    }
}
struct RankLoss { std::vector<C> last; };

// QR of a small block Hessenberg matrix, in double on the CPU. The
// subdiagonal block from Arnoldi is upper triangular. Each new column
// therefore requires at most b additional complex Givens rotations.
struct BlockQR {
    int b;
    Matrix<Z> h,rhs;
    std::vector<Rotation> rot;
    BlockQR(int b,int steps):b(b),h((steps+1)*b,steps*b),rhs(h.nr,b),rot(size_t(b)*b*steps){}
    void triangularize(int step) {
        for(int j=step*b;j<(step+1)*b;j++) {
            for(int i=0;i<j;i++)
                for(int l=1;l<=b;l++)rot[i*b+l-1].apply(h(i,j),h(i+l,j));
            for(int l=1;l<=b;l++) {
                auto& g=rot[j*b+l-1];
                g=Rotation::make(h(j,j),h(j+l,j));
                g.apply(h(j,j),h(j+l,j));
                for(int s=0;s<b;s++)g.apply(rhs(j,s),rhs(j+l,s));
            }
        }
    }
    double residual2(int length) {
        double n=0.;
        for(int j=0;j<b;j++)for(int l=0;l<b;l++)n+=std::norm(rhs(length*b+l,j));
        return n;
    }
    // Approximate left singular directions of R for the smallest
    // singular values by subspace iteration on (R R*)^-1. If D has
    // orthonormal columns and H = Q [R;0], then Y = R^-1 D and
    // W = Q [D;0] satisfy H Y = W and W* W = I, without another matvec.
    void slow(int length,int keep,float2* vectors,float2* images) const {
        const int n=b*length,m=b*keep;
        Matrix<Z> d(n+b,m),y(n,m);
        for(int p=0;p<m;p++)d(n-m+p,p)=1.;
        for(int pass=0;pass<3;pass++) {
            for(int p=0;p<m;p++) {
                for(int i=n-1;i>=0;--i) {
                    Z z=d(i,p);
                    for(int j=i+1;j<n;j++)z-=h(i,j)*y(j,p);
                    y(i,p)=z/h(i,i);
                }
            }
            if(pass==2)break;
            for(int p=0;p<m;p++) {
                for(int i=0;i<n;++i) {
                    Z z=y(i,p);
                    for(int j=0;j<i;j++)z-=std::conj(h(j,i))*d(j,p);
                    d(i,p)=z/std::conj(h(i,i));
                }
                for(int k=0;k<2;k++)for(int j=0;j<p;j++) {
                    Z a{};
                    for(int i=0;i<n;i++)a+=std::conj(d(i,j))*d(i,p);
                    for(int i=0;i<n;i++)d(i,p)-=a*d(i,j);
                }
                double s=0.;
                for(int i=0;i<n;i++)s+=std::norm(d(i,p));
                if(!(s>0. && std::isfinite(s)))throw RankLoss{};
                s=1./std::sqrt(s);
                for(int i=0;i<n;i++)d(i,p)*=s;
            }
        }
        for(int i=n-1;i>=0;i--)for(int l=b;l>=1;l--) {
            const auto& g=rot[i*b+l-1];
            for(int p=0;p<m;p++)Rotation{g.c,-g.s}.apply(d(i,p),d(i+l,p));
        }
        auto store=[](const Matrix<Z>& src,float2* dst) {
            for(size_t i=0;i<src.data.size();i++) {
                const auto a=src.data[i];
                dst[i]={float(a.real()),float(a.imag())};
            }
        };
        store(y,vectors);store(d,images);
    }
    void remaining(int length,float2* dst) {
        const int n=b*length;
        for(int p=0;p<b;p++) {
            std::fill_n(rhs.col(p),n,Z{});
            for(int i=n-1;i>=0;i--)for(int l=b;l>=1;l--) {
                const auto& g=rot[i*b+l-1];
                Rotation{g.c,-g.s}.apply(rhs(i,p),rhs(i+l,p));
            }
            for(int i=0;i<n+b;i++)
                dst[(n+b)*p+i]={float(rhs(i,p).real()),float(rhs(i,p).imag())};
        }
    }
    void coefficients(int length,float2* dst) {
        const int n=b*length;
        for(int j=0;j<b;j++)for(int k=n-1;k>=0;k--) {
            Z y=rhs(k,j);
            for(int t=k+1;t<n;t++)y-=h(k,t)*rhs(t,j);
            if(!(std::abs(h(k,k))>1.e-12))throw RankLoss{};
            y/=h(k,k);
            rhs(k,j)=y;
            dst[j*n+k]={float(y.real()),float(y.imag())};
        }
    }
};

// Tall and thin (2 or 4 columns) complex projections. Partition the
// long dot products deterministically. Each partial loads one column of
// the basis and uses it for the full multiplet instead of rereading it.
template<int b>
__global__ void dot_partial(int m,int stride,int n,const F* base,const F* v,F* partial) {
    constexpr int threads=128;
    const int group=blockIdx.z,col=blockIdx.y,t=threadIdx.x;
    const size_t start=size_t(group)*stride;
    base+=start+size_t(col)*m;
    v+=start;
    F acc[b]{};
    for(int i=t+threads*blockIdx.x;i<m;i+=threads*gridDim.x) {
        const F a=base[i];
        #pragma unroll
        for(int j=0;j<b;j++)acc[j]=acc[j]+F{a.x,-a.y}*v[j*m+i];
    }
    __shared__ F tmp[b][threads/32];
    #pragma unroll
    for(int j=0;j<b;j++) {
        const F a=sum(acc[j]);
        if(!(t&31))tmp[j][t/32]=a;
    }
    __syncthreads();
    if(t<b) {
        F x{};
        #pragma unroll
        for(int i=0;i<threads/32;i++)x=x+tmp[t][i];
        partial[((group*b+t)*n+col)*gridDim.x+blockIdx.x]=x;
    }
}
__global__ void dot_finish(int split,const F* partial,F* result) {
    const int k=blockIdx.x,t=threadIdx.x;
    F a{};
    for(int i=t;i<split;i+=32)a=a+partial[split*k+i];
    a=sum(a);
    if(!t)result[k]=a;
}

template<int b>
__global__ void project_out(int m,int stride,int n,const F* base,const F* coef,F* v) {
    const int group=blockIdx.y,t=threadIdx.x;
    const int i=t+blockIdx.x*blockDim.x;
    if(i>=m)return;
    const size_t start=size_t(group)*stride;
    base+=start;
    v+=start;
    coef+=group*b*n;
    F acc[b]{};
    for(int k=0;k<n;k++) {
        const F x=base[i+size_t(k)*m];
        #pragma unroll
        for(int j=0;j<b;j++)acc[j]=acc[j]+x*coef[j*n+k];
    }
    #pragma unroll
    for(int j=0;j<b;j++)v[j*m+i]=v[j*m+i]-acc[j];
}

struct Multiplet {
    cublasHandle_t blas;
    int m,b,count,stride,history;
    int stable_qr=0;
    float2* base;
    DeviceBuffer<float2> temp,partial;
    std::vector<float2> cpu;
    std::vector<BlockQR> qr;
    const float2 one{1.f,0.f},minus{-1.f,0.f},zero{};
    Multiplet(cublasHandle_t handle,const SectorView& view,int d,int n):blas(handle),
        m(view.width*d),b(2*d),count(d==1?8:4),stride(view.capacity*m*b),history(n+1),
        base((float2*)view.basis+(d==1?0:16ULL*view.capacity*view.width)),
        cpu(size_t(count)*view.capacity*b*b) {
        temp.reserve(cpu.size());
        partial.reserve(cpu.size()*32);
        for(int k=0;k<count;k++)qr.emplace_back(b,n);
    }
    float2* v(int j)const{return base+size_t(j)*m*b;}
    // Cholesky of V*V loses accuracy before the columns of V actually
    // lose rank. In that case work directly on just the 2 or 4 columns of
    // the affected representation with two modified Gram-Schmidt passes.
    void orthogonalize(int k,int step,bool first,float2* z) {
        ++stable_qr;
        float2* const x=v(step)+k*stride;
        auto& dst=first?qr[k].rhs:qr[k].h;
        const int offset=first?0:(step-1)*b;
        for(int j=0;j<b;j++) {
            auto* col=x+j*m;
            for(int i=0;i<j;i++)dst(step*b+i,offset+j)=0.;
            for(int pass=0;pass<2;pass++)for(int i=0;i<j;i++) {
                float2 dot;
                checked(cublasCdotc(blas,m,x+i*m,1,col,1,&dot),"sector QR dot");
                dst(step*b+i,offset+j)+=Z(dot.x,dot.y);
                const float2 a{-dot.x,-dot.y};
                checked(cublasCaxpy(blas,m,&a,x+i*m,1,col,1),"sector QR update");
            }
            float norm;
            checked(cublasScnrm2(blas,m,col,1,&norm),"sector QR norm");
            if(!(norm>1.e-18f && std::isfinite(norm)))throw RankLoss{};
            dst(step*b+j,offset+j)=norm;
            const float scale=1.f/norm;
            checked(cublasCsscal(blas,m,&scale,col,1),"sector QR normalization");
        }
        std::fill_n(z,b*b,zero);
        for(int i=0;i<b;i++)z[i*b+i]=one;
    }
    void normalize(int step,bool first=false,bool restart=false) {
        const int block=b*b;
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_C,CUBLAS_OP_N,b,b,m,&one,
                   v(step),m,stride,v(step),m,stride,&zero,temp.ptr,b,block,count),"sector Gram");
        temp.get(cpu.data(),block*count);
        for(int k=0;k<count;k++) {
            float2* z=cpu.data()+k*block;
            Z r[16]{};
            bool retry=false;
            for(int j=0;j<b && !retry;j++)for(int i=0;i<=j;i++) {
                const int idx=j*b+i;
                Z u(z[idx].x,z[idx].y);
                for(int l=0;l<i;l++)u-=std::conj(r[i*b+l])*r[j*b+l];
                if(i==j) {
                    const double cutoff=first && !restart?1.e-7:1.e-4;
                    if(!(u.real()>1.e-19 && u.real()>cutoff*z[idx].x)) {
                        if(first && !restart)throw RankLoss{};
                        retry=true;
                        break;
                    }
                    u=std::sqrt(u.real());
                } else u/=r[i*b+i];
                r[idx]=u;
                if(first)qr[k].rhs(step*b+i,j)=u;
                else qr[k].h(step*b+i,(step-1)*b+j)=u;
                z[idx]={float(u.real()),float(u.imag())};
            }
            if(retry)orthogonalize(k,step,first,z);
        }
        temp.put(cpu.data(),block*count);
        const dim3 grid((m+127)/128,count);
        if(b==2)normalize_columns<2><<<grid,128>>>(m,stride,(F*)v(step),(F*)temp.ptr);
        else normalize_columns<4><<<grid,128>>>(m,stride,(F*)v(step),(F*)temp.ptr);
    }
    template<int cols>
    void project(int n,int step) {
        const int split=std::min(32,(m+255)/256);
        dot_partial<cols><<<dim3(split,n,count),128>>>(m,stride,n,(F*)base,(F*)v(step),(F*)partial.ptr);
        dot_finish<<<n*cols*count,32>>>(split,(F*)partial.ptr,(F*)temp.ptr);
        project_out<cols><<<dim3((m+127)/128,count),128>>>(m,stride,n,(F*)base,(F*)temp.ptr,(F*)v(step));
        checked(cudaGetLastError(),"block orthogonalization");
    }
    double append(int step) {
        const int n=step*b;
        for(int pass=0;pass<2;pass++) {
            if(b==2)project<2>(n,step);
            else project<4>(n,step);
            temp.get(cpu.data(),n*b*count);
            for(int k=0;k<count;k++)for(int j=0;j<b;j++)for(int i=0;i<n;i++) {
                const auto t=cpu[(k*b+j)*n+i];
                Z& a=qr[k].h(i,n-b+j);
                if(!pass)a={};
                a+=Z(t.x,t.y);
            }
        }
        normalize(step);
        double total=0.;
        for(auto& q:qr) {
            q.triangularize(step-1);
            total+=q.residual2(step);
        }
        return total;
    }
    void begin(int live,bool restart) {
        const int n=live*b;
        for(auto& q:qr) {
            std::fill(q.rhs.data.begin(),q.rhs.data.end(),Z{});
            std::fill(q.h.data.begin(),q.h.data.end(),Z{});
            // Columns C = A M^-1 U already have orthonormal images.
            for(int i=0;i<n;++i)q.h(i,i)=1.;
            std::fill_n(q.rot.begin(),n*b,Rotation{1.,{}});
        }
        if(live)for(int pass=0;pass<2;pass++) {
            if(b==2)project<2>(n,live);
            else project<4>(n,live);
            temp.get(cpu.data(),n*b*count);
            for(int k=0;k<count;k++)for(int j=0;j<b;j++)for(int i=0;i<n;i++) {
                const auto t=cpu[(k*b+j)*n+i];
                qr[k].rhs(i,j)+=Z(t.x,t.y);
            }
        }
        normalize(live,true,restart);
    }
    // Basis columns [C,V] represent the images. Trial columns use
    // [U,V] instead. The extra U buffer must survive the restart.
    void combination(int length,int live,int cols,float2* coeff,float2* dst) {
        const int n=length*b,off=live*b;
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,m,cols,n-off,&one,
                v(live),m,stride,coeff+off,n,n*cols,&zero,dst,m,stride,count),"sector correction");
        if(live)
            checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,m,cols,off,&one,
                    v(history),m,stride,coeff,n,n*cols,&one,dst,m,stride,count),"recycled directions");
    }
    void update(int length,int live,int dst) {
        const int n=b*length;
        for(int k=0;k<count;k++)qr[k].coefficients(length,cpu.data()+k*b*n);
        temp.put(cpu.data(),b*n*count);
        combination(length,live,b,temp.ptr,v(dst));
    }
    void residual(int length,int dst) {
        const int n=(length+1)*b;
        for(int k=0;k<count;k++)qr[k].remaining(length,cpu.data()+k*b*n);
        temp.put(cpu.data(),b*n*count);
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,m,b,n,&one,base,m,stride,
                temp.ptr,n,n*b,&zero,v(dst),m,stride,count),"sector projected residual");
    }
    void refresh(int length,int live,int bank) {
        const int n=length*b,cols=bank*b;
        const int z=count*n*cols;
        std::vector<float2> host(z+count*(n+b)*cols);
        std::vector<std::exception_ptr> errors(count);
        // Each representation has an independent, small FP64 triangular
        // system. Keep exceptions on the calling thread of the CUDA solve.
        const int threads=std::min(count,omp_get_max_threads());
        #pragma omp parallel for schedule(static) if(n>=96) num_threads(threads)
        for(int k=0;k<count;k++) {
            try {
                qr[k].slow(length,bank,host.data()+k*n*cols,host.data()+z+k*(n+b)*cols);
            } catch(...) {
                errors[k]=std::current_exception();
            }
        }
        for(const auto& e:errors)if(e)std::rethrow_exception(e);
        DeviceBuffer<float2> coeff;
        coeff.put(host.data(),host.size());
        // Alternate the two U blocks. Once the new U has been formed,
        // the old block can hold the new images until C is overwritten.
        // All operations use the same CUDA stream.
        const int first_bank=qr.front().h.nr/b;
        const int next=history==first_bank?first_bank+bank:first_bank;
        combination(length,live,cols,coeff.ptr,v(next));
        checked(cublasCgemmStridedBatched(blas,CUBLAS_OP_N,CUBLAS_OP_N,m,cols,n+b,&one,
                base,m,stride,coeff.ptr+z,n+b,(n+b)*cols,&zero,v(history),m,stride,count),
                "recycle orthogonal images");
        for(int g=0;g<count;g++) {
            const size_t first=size_t(g)*stride,bytes=size_t(m)*cols*sizeof(float2);
            checked(cudaMemcpyAsync(base+first,v(history)+first,bytes,
                                    cudaMemcpyDeviceToDevice),"keep C");
        }
        history=next;
    }
};

static void sectors(NativeColumn& op,cublasHandle_t handle,C* data,const KrylovOptions& opts) {
    auto& stats=op.stats;
    const int n=8*op.view.nodes,steps=opts.restart,bank=opts.recycle;
    const bool preserve=bank || opts.check_period>1;
    const int capacity=steps+1+3*bank+int(preserve);
    DeviceBuffer<float2> rhs,x,basis,vector,output,transformed;
    DeviceBuffer<float> map;
    GroupTransform group;
    for(int k=0;k<24;k++)for(int g=0;g<24;g++)group.forward[k*24+g]*=std::sqrt((k<8?1.f:2.f)/24.f);
    map.put(group.forward,24*24);
    rhs.put(reinterpret_cast<float2*>(data),n);
    scale_input<<<(n+127)/128,128>>>(n,op.view.mat.scale,(F*)rhs.ptr);
    x.reserve(n);vector.reserve(n);output.reserve(n);
    if(op.pre)transformed.reserve(n);
    checked(cudaMemset(x.ptr,0,n*sizeof(float2)),"initial sector solution");
    basis.reserve(size_t(n)*capacity);
    const auto bytes=size_t(n)*sizeof(float2);
    checked(cudaMemcpy(output.ptr,rhs.ptr,bytes,cudaMemcpyDeviceToDevice),"sector initial RHS");
    SectorView view{n/48,capacity,map.ptr,(F*)basis.ptr};
    Multiplet scalar(handle,view,1,steps+bank),pair(handle,view,2,steps+bank);
    auto norm=[&](float2* a) {
        float v;
        checked(cublasScnrm2(handle,n,a,1,&v),"sector norm");
        if(!std::isfinite(v))throw RankLoss{};
        return double(v);
    };
    const double bnorm=norm(rhs.ptr);
    if(!(bnorm>0.))throw RankLoss{};
    const float2 one{1.f,0.f},minus{-1.f,0.f};
    const dim3 grid((view.width+127)/128,48);
    auto unpack=[&](int step){
        orbit_transform<true><<<grid,128>>>(view,step,(F*)vector.ptr);
        if(!op.pre)return vector.ptr;
        op.pre->apply(vector.ptr,transformed.ptr);
        return transformed.ptr;
    };
    double previous=1.;
    bool direct=false;
    int live=0,deferred=0,stalls=0;
    bool reliable=true;
    try {
        while(true) {
            ++stats.cycles;stats.reused+=live;
            orbit_transform<false><<<grid,128>>>(view,live,(F*)output.ptr);
            scalar.begin(live,stats.cycles>1);pair.begin(live,stats.cycles>1);
            int k=0;
            double estimate=0.;
            for(int j=live;j<steps+live && stats.iterations<opts.limit;j++) {
                ++stats.iterations;
                op.apply(unpack(j),output.ptr,direct);
                k=j+1;
                orbit_transform<false><<<grid,128>>>(view,k,(F*)output.ptr);
                const double r=scalar.append(k);
                estimate=std::sqrt(r+pair.append(k))/bnorm;
                // A modest margin avoids a final extra direct product when
                // the approximate Krylov operator slightly understates the norm.
                if(estimate<=(op.use_fft && !direct?.6:.8)*opts.tolerance)break;
            }
            const int dst=preserve?capacity-1:k;
            scalar.update(k,live,dst);pair.update(k,live,dst);
            auto* change=unpack(dst);
            checked(cublasCaxpy(handle,n,&one,change,1,x.ptr,1),"sector update");
            // The global norm of the rotated tail is only a prediction.
            // Confirm the first restart directly, and disable deferral when
            // its true residual reveals a significant interpolation gap.
            if(!direct && reliable && stats.cycles>1 && k==steps+live &&
               stats.iterations<opts.limit && deferred+1<opts.check_period &&
               estimate>4.*opts.tolerance && estimate<.75*previous) {
                scalar.residual(k,dst);pair.residual(k,dst);
                orbit_transform<true><<<grid,128>>>(view,dst,(F*)output.ptr);
                ++deferred;
                ++stats.estimated;
                std::cerr<<"sector GMRES "<<stats.iterations<<" projected residual "<<estimate<<"\n";
                if(bank) {
                    scalar.refresh(k,live,bank);pair.refresh(k,live,bank);
                    live=bank;
                }
                continue;
            }
            auto measure=[&](bool intermediate) {
                op.apply(x.ptr,output.ptr,true,intermediate);
                checked(cublasCscal(handle,n,&minus,output.ptr,1),"sector negative product");
                checked(cublasCaxpy(handle,n,&one,rhs.ptr,1,output.ptr,1),"sector residual");
                return norm(output.ptr)/bnorm;
            };
            // Orbit GEMM uses a different summation order. Near the requested
            // accuracy (or on the last cycle) always use the physical warp sum.
            const int before=op.orbit_checks;
            stats.residual=measure(!direct && estimate>std::max(8.*opts.tolerance,2.e-5) &&
                                   stats.iterations<opts.limit);
            if(op.orbit_checks!=before && stats.residual<=2.*opts.tolerance)
                stats.residual=measure(false);
            std::cerr<<"sector GMRES "<<stats.iterations<<" relative residual "<<stats.residual
                     <<", operator "<<stats.apply<<" s, estimate "<<estimate<<"\n";
            if(stats.residual<=opts.tolerance)break;
            if(stats.iterations>=opts.limit)throw std::runtime_error("sector GMRES iteration limit reached");
            if(stats.residual>1.8*estimate)reliable=false;
            if(!direct && op.use_fft && stats.residual>=.8*previous) {
                // A projected step can overshoot in the physical norm.
                // Discard the suspect subspace and borrow its first vector
                // for w=A*change. Minimise ||r - alpha*w|| before restarting.
                // Do not accept convergence from a subtracted residual.
                reliable=false;live=0;
                if(!deferred) {
                    float2* w=basis.ptr;
                    op.apply(change,w,true,true);
                    const double d=norm(w);
                    if(d>0.) {
                        float2 dot;
                        checked(cublasCdotc(handle,n,w,1,output.ptr,1,&dot),"restart step length");
                        const float2 a{float(dot.x/(d*d)),float(dot.y/(d*d))},neg{-a.x,-a.y};
                        ++op.step_changes;
                        checked(cublasCaxpy(handle,n,&a,change,1,x.ptr,1),"restart damped update");
                        checked(cublasCaxpy(handle,n,&neg,w,1,output.ptr,1),"restart damped residual");
                        stats.residual=norm(output.ptr)/bnorm;
                        if(stats.residual<4.*opts.tolerance)stats.residual=measure(false);
                        std::cerr<<"adjusted restart residual "<<stats.residual<<"\n";
                        if(stats.residual<=opts.tolerance)break;
                    }
                }
                if(++stalls>=2)direct=true;
            } else if(op.solving_defect && !direct && op.use_fft && stats.residual>2.5*estimate &&
                      stats.residual>.25*previous) {
                // A defect can be rich in poorly interpolated modes. Give
                // it a fresh basis if the projected tail is misleading.
                // Ordinary plane waves still benefit from these vectors.
                live=0;stalls=0;
            } else if(bank && k>=bank && k>=2) {
                stalls=0;
                scalar.refresh(k,live,bank);
                pair.refresh(k,live,bank);
                live=bank;
            } else stalls=0;
            deferred=0;
            previous=stats.residual;
        }
    } catch(RankLoss& loss) {
        op.stable_qr=scalar.stable_qr+pair.stable_qr;
        if(stats.residual>0. && stats.residual<1.) {
            loss.last.resize(n);
            x.get(reinterpret_cast<float2*>(loss.last.data()),n);
        }
        throw;
    }
    op.stable_qr=scalar.stable_qr+pair.stable_qr;
    x.get(reinterpret_cast<float2*>(data),n);
}
