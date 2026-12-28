// Two-level right preconditioning of the four normalized surface equations.
// No spatial symmetry: each aggregate is contained in one triangle, so the
// four current coefficients have the same tangent frame at all its nodes.
#pragma once
struct Member {int id;float weight;};
static_assert(sizeof(Member)==8);
struct Groups {const Member* cells;int count,span,n;};

// Return just the three complex 2x2 submatrices of a pair. Always reference
// the actual corrected weights for the near field. Evaluate distant terms
// directly even if the fine solve uses a grid or a plane-wave hierarchy.
__device__ inline void coarse_pair(Layout g,int i,int j,float factor,F* sum) {
    const auto t=g.sites[i];
    for(int k=t.start;k<t.end;++k) {
        const auto s=g.intervals[k];
        if(j<s.begin)break;
        if(j>=s.end)continue;
        const bool flat=s.slot<0;
        const size_t off=flat?-1-s.slot+(j-s.begin):size_t(s.slot)+3*(j-s.begin);
        const F* h=g.saved+4*off;
        #pragma unroll
        for(int p=0;p<4;++p) {
            if(!flat) {
                sum[p]=sum[p]+h[p]*factor;
                sum[p+4]=sum[p+4]+h[p+4]*factor;
            }
            sum[p+8]=sum[p+8]+h[p+(flat?0:8)]*factor;
        }
        return;
    }
    const auto s=g.sites[j];
    const double x=t.x-s.x,y=t.y-s.y,z=t.z-s.z;
    const double r2=x*x+y*y+z*z;
    const float inv=rsqrtf(float(r2));
    const double phase_r=r2*inv*(1.5-.5*r2*double(inv)*inv);
    const float r=float(phase_r),w=factor*s.area*inv*inv*inv;
    const F u=phase(phase_r);
    F v=phase(g.mat.real*phase_r);
    if(g.mat.m.y!=0.f)v=v*__expf(-g.mat.m.y*r);
    const F c0=F{-1.f,r}*u,cm=F{-1.f-r*g.mat.m.y,r*g.mat.m.x}*v;
    const F c=(c0-cm)*w,cc=(c0-g.mat.eps*cm)*w;
    const F a=(u-g.mat.eps*v)*(float(r2)*w)+c,b=(a+c*2.f)*(-inv*inv);
    const auto test=g.plane[i],src=g.plane[j];
    const float d[]={float(x),float(y),float(z)};
    #pragma unroll
    for(int p=0;p<2;++p) {
        const float* e=p?test.a:test.b;
        const float sign=p?1.f:-1.f;
        const float t0=sign*(e[0]*d[0]+e[1]*d[1]+e[2]*d[2]);
        #pragma unroll
        for(int q=0;q<2;++q) {
            const float* f=q?src.b:src.a;
            const int k=2*p+q;
            const float curl=sign*(e[0]*(d[1]*f[2]-d[2]*f[1])+e[1]*(d[2]*f[0]-d[0]*f[2])
                                   +e[2]*(d[0]*f[1]-d[1]*f[0]));
            const float dot=sign*(e[0]*f[0]+e[1]*f[1]+e[2]*f[2]);
            const float radial=t0*(f[0]*d[0]+f[1]*d[1]+f[2]*d[2]);
            sum[k]=sum[k]+c*curl;sum[k+4]=sum[k+4]+cc*curl;
            sum[k+8]=sum[k+8]+a*dot+b*radial;
        }
    }
}

// One warp owns a block of R A P. A band can split an aggregate. Add the
// unit jump once, then accumulate each band's disjoint target contribution.
__global__ void assemble_coarse(Groups gr,Layout g,int first,int end,int base,F* a) {
    const int row=base+blockIdx.x,col=blockIdx.y,lane=threadIdx.x;
    const auto t=gr.cells+row*gr.span,s=gr.cells+col*gr.span;
    F vals[12]{};
    for(int h=lane;h<gr.span*gr.span;h+=32) {
        const auto i=t[h/gr.span],j=s[h%gr.span];
        if(i.id>=first && i.id<end && j.id>=0)coarse_pair(g,i.id,j.id,i.weight,vals);
    }
    const int w=gr.count*4;
    #pragma unroll
    for(int k=0;k<4;++k) {
        const F c=sum(vals[k]),cc=sum(vals[k+4]),v=sum(vals[k+8]).times_i();
        if(lane==0) {
            F* dst=a+4*row+k/2+w*(4*col+k%2);
            dst[0]=dst[0]-c;
            dst[2+2*w]=dst[2+2*w]-g.mat.scale*cc;
            dst[2*w]=dst[2*w]-v;
            dst[2]=dst[2]+g.mat.scale*v;
        }
    }
}
__global__ void identity_coarse(float2* a,int w) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<w*w)a[i]={float(i%w==i/w),0.f};
}

__global__ void restrict_coarse(Groups g,const F* fine,const F* local,F* rhs,F* initial) {
    const int group=blockIdx.x,p=blockIdx.y,k=p%4;
    F a{},b{};
    for(int j=threadIdx.x;j<g.span;j+=32) {
        const auto v=g.cells[group*g.span+j];
        if(v.id<0)continue;
        const int i=4*(v.id+p/4*g.n)+k;
        a=a+fine[i]*v.weight;
        b=b+local[i]*v.weight;
    }
    a=sum(a);b=sum(b);
    if(!threadIdx.x) {
        const int i=4*(group+p/4*g.count)+k;
        rhs[i]=a;initial[i]=b;
    }
}
__global__ void prolong_coarse(Groups g,F* x,const F* y,const F* initial) {
    const int h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=g.count*g.span)return;
    const int j=g.cells[h].id;
    if(j<0)return;
    const int p=blockIdx.y;
    for(int k=0;k<4;++k) {
        const int i=4*(j+g.n*p)+k,c=4*(h/g.span+g.count*p)+k;
        x[i]=g.span==1?y[c]:x[i]+(y[c]-initial[c]);
    }
}

struct Coarse {
    DeviceBuffer<Member> members;
    Groups groups{};
    DeviceBuffer<float2> inverse,rhs,initial,x;
    cublasHandle_t blas;
    Coarse(Operator& op,const Products& g,int span,cublasHandle_t handle,cusolverDnHandle_t solver)
        :blas(handle) {
        const double tic=seconds();
        const int count=int(op.stats.coarse_sites),w=count*4;
        const size_t matrix=size_t(w)*w;
        std::vector<Member> cells(size_t(count)*span,{-1,0.f});
        std::vector<int> starts,offsets;
        int pos=0;
        for(const auto& tri:g.triangles) {
            starts.push_back(tri.first);offsets.push_back(pos/span);
            std::vector<int> ids(tri.count);
            for(int j=0;j<tri.count;++j)ids[j]=tri.first+j;
            LocalBlocks::split(g,ids,0,tri.count,span);
            for(int k=0;k<tri.count;k+=span,pos+=span) {
                const int end=std::min(tri.count,k+span);
                double area=0.;
                for(int j=k;j<end;++j)area+=g.points[ids[j]].area;
                if(!(area>0. && std::isfinite(area)))throw std::runtime_error("invalid aggregate area");
                for(int j=k;j<end;++j)cells[pos+j-k]={ids[j],float(g.points[ids[j]].area/area)};
            }
        }
        if(pos!=count*span)throw std::logic_error("inconsistent GMRES aggregates");
        offsets.push_back(count);
        members.put(cells.data(),cells.size());groups={members.ptr,count,span,op.view.nodes};
        DeviceBuffer<float2> lu,workspace;
        DeviceBuffer<int> info,piv;
        piv.reserve(w);info.reserve(1);
        inverse.reserve(matrix);lu.reserve(matrix);
        const int nb=int((matrix+255)/256);
        identity_coarse<<<nb,256>>>(lu.ptr,w);
        for(const auto& band:op.bands) {
            auto local=op.view;
            if(band.offset>=op.resident) {
                auto* dst=op.saved.ptr+4*op.resident;
                auto* src=op.host.get()+4*(band.offset-op.resident);
                checked(cudaMemcpy(dst,src,band.items*4*sizeof(float2),cudaMemcpyHostToDevice),
                        "upload coarse GMRES coefficients");
                local.saved=reinterpret_cast<F*>(dst);
            }
            int base=offsets[std::upper_bound(starts.begin(),starts.end(),band.first)-starts.begin()-1];
            const int stop=offsets[std::lower_bound(starts.begin(),starts.end(),band.end)-starts.begin()];
            // Keep each launch bounded on display GPUs.
            const int chunk=std::max(1,int((1ULL<<27)/(size_t(count)*span*span)));
            for(;base<stop;base+=chunk) {
                assemble_coarse<<<dim3(std::min(stop-base,chunk),count),32>>>
                    (groups,local,band.first,band.end,base,reinterpret_cast<F*>(lu.ptr));
                checked(cudaGetLastError(),"form coarse R A P");
            }
        }
        int work=0;
        checked(cusolverDnCgetrf_bufferSize(solver,w,w,lu.ptr,w,&work),"coarse workspace");
        if(size_t(work)>matrix)throw std::runtime_error("unexpected coarse LU workspace");
        workspace.reserve(work);
        checked(cusolverDnCgetrf(solver,w,w,lu.ptr,w,workspace.ptr,piv.ptr,info.ptr),"coarse factorization");
        int code=0;info.get(&code,1);
        if(code)throw std::runtime_error("singular coarse GMRES operator");
        identity_coarse<<<nb,256>>>(inverse.ptr,w);
        checked(cusolverDnCgetrs(solver,CUBLAS_OP_N,w,w,lu.ptr,w,piv.ptr,inverse.ptr,w,info.ptr),
                "coarse inverse");
        info.get(&code,1);
        if(code)throw std::runtime_error("invalid coarse GMRES inverse");
        rhs.reserve(w*2);initial.reserve(w*2);x.reserve(w*2);
        op.stats.coarse_setup=seconds()-tic;
    }
    void apply(const float2* a,float2* z) {
        const int w=groups.count*4;
        restrict_coarse<<<dim3(groups.count,8),32>>>(groups,(const F*)a,(const F*)z,(F*)rhs.ptr,(F*)initial.ptr);
        const float2 one{1.f,0.f},zero{};
        checked(cublasCgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,w,2,w,&one,inverse.ptr,w,rhs.ptr,w,
                            &zero,x.ptr,w),"coarse GMRES multiply");
        prolong_coarse<<<dim3((groups.count*groups.span+127)/128,2),128>>>
            (groups,(F*)z,(const F*)x.ptr,(const F*)initial.ptr);
        checked(cudaGetLastError(),"interpolate coarse correction");
    }
};
struct RightInverse {
    std::unique_ptr<LocalBlocks> local;
    std::unique_ptr<Coarse> coarse;
    void apply(const float2* a,float2* z) {
        if(local)local->apply(a,z);
        else checked(cudaMemcpyAsync(z,a,size_t(coarse->groups.n)*8*sizeof(float2),cudaMemcpyDeviceToDevice),
                     "copy diagonal GMRES preconditioner");
        if(coarse)coarse->apply(a,z);
    }
};
