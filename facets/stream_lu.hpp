// General-boundary row streaming. Included after the CUDA wave and
// residual helpers. Only normalized upper blocks and Y reside on host.
#pragma once

namespace prism::facets {
struct StreamTimes {
    double assembly=0.,waves=0.,projection=0.,updates=0.;
    size_t upper=0,uploaded=0,downloaded=0;
};

// A_ij <- A_ij - A_ik X_kj. The last row block can have fewer
// rows than the right factor. Both leading dimensions are explicit.
inline void stream_update(FacetSolver<C>& g,int m,int n,int k,
                          const C* left,const C* right,C* dest,bool tensor_update) {
    auto l=reinterpret_cast<const cuComplex*>(left);
    auto r=reinterpret_cast<const cuComplex*>(right);
    auto d=reinterpret_cast<cuComplex*>(dest);
    if(tensor_update) {
        const int block=tensor::width(k);
        if(g.workspace.capacity*sizeof(cuComplex)<tensor::bytes(std::max(m,n),block))
            throw std::runtime_error("insufficient block update scratch");
        for(int p=0;p<k;p+=block)
            compensated_update(g.ctx.blas,m,n,std::min(block,k-p),l+size_t(p)*m,
                               r+p,m,d,g.workspace.ptr,g.info.ptr,k);
    } else {
        const cuComplex minus{-1.f,0.f};
        checked(cublasCgemm(g.ctx.blas,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&minus,l,m,r,k,
                            &tensor::one,d,m),"row Schur complement");
    }
}

inline StreamTimes stream_project(const Job& job,const Products& mesh,FacetSolver<C>& g,
        int q,Matrix<C>& b,Matrix<C>& t,Matrix<Z>& right,Matrix<Z>& compressed,
        QuadratureStats& stats) {
    const int n=b.nr,w=job.stream;
    if(w<4 || w%4 || w>=n || w>65532 || n!=int(mesh.points.size())*4 || job.tile ||
       !job.order || (job.check<0 && b.nc!=q))
        throw std::invalid_argument("invalid streamed LU block dimensions");
    const int count=(n+w-1)/w;
    StreamTimes time;
    std::vector<Matrix<C>> host;
    host.reserve(count);
    if(job.check>0) {
        right=Matrix<Z>(n,2);
        compressed=Matrix<Z>(n,2);
    }
    auto capture=[&](Matrix<Z>& dst,const C* src,int first,int m) {
        const auto z=reduce_device(g,m,q,0,src);
        for(int k=0;k<2;++k)std::copy_n(z.data.data()+size_t(k)*m,m,dst.col(k)+first);
    };
    DeviceBuffer<C> stripe;
    auto peak=[&](size_t transient=0) {
        const auto words=stripe.capacity+g.a.capacity+g.b.capacity+g.obs.capacity+
                         g.t.capacity+g.workspace.capacity;
        g.peak=std::max(g.peak,sizeof(C)*words+sizeof(int)*(g.info.capacity+g.piv.capacity)+
                       g.geometry_bytes()+transient);
    };
    auto upload=[&](DeviceBuffer<C>& to,const C* data,size_t items) {
        to.reserve(items);
        g.window.send(to.ptr,data,items);
    };
    auto save=[&](C* dst,size_t items) {
        g.window.get(dst,g.b.ptr,items);
    };
    const size_t square=size_t(w)*w;
    stripe.reserve(size_t(w)*(n+q));
    g.a.reserve(square);
    g.b.reserve(square);
    for(int i=0;i<count;++i) {
        const int start=i*w,m=std::min(n-start,w),end=start+m;
        // One contiguous w-by-(n+q) row stripe. The operator is generated
        // once, including near corrections across all block boundaries.
        auto before=seconds();
        const auto s=build_device_rows(mesh,stripe.ptr,start/4,m/4);
        stats.batches+=s.batches;stats.pairs+=s.pairs;stats.strips+=s.strips;stats.samples+=s.samples;
        stats.far+=s.far;stats.prepare+=s.prepare;stats.integrate+=s.integrate;
        stats.temporary_bytes=std::max(stats.temporary_bytes,s.temporary_bytes);
        peak(s.temporary_bytes);
        time.assembly+=seconds()-before;
        before=seconds();
        prepare_modes(job,mesh,g,q,0,start/4,m/4);
        C* rhs=stripe.ptr+size_t(m)*n;
        dense_waves(g.waves,q,g.modes.ptr,rhs,nullptr,false);
        if(job.check>0)capture(right,rhs,start,m);
        time.waves+=seconds()-before;
        before=seconds();
        if(g.fast) {
            g.info.reserve(1);
            checked(cudaMemset(g.info.ptr,0,sizeof(int)),"reset block update flag");
            g.workspace.reserve(tensor::bytes(w,tensor::width(w))/sizeof(C));
        }
        // Eliminate previous block columns from left to right. Each update
        // includes all remaining columns and the incident vectors.
        for(int k=0;k<i;++k) {
            const auto& row=host[k];
            const int pos=(k+1)*w;
            const C* left=stripe.ptr+size_t(k*w)*m;
            for(int j=0;j<row.nc;j+=w) {
                const int z=std::min(w,row.nc-j);
                upload(g.b,row.data.data()+size_t(j)*w,size_t(z)*w);
                stream_update(g,m,z,w,left,g.b.ptr,stripe.ptr+size_t(pos+j)*m,g.fast);
            }
        }
        if(g.fast) {
            int flag=0;
            g.info.get(&flag,1);
            if(flag)throw TensorRetry("out of range streamed Schur correction");
        }
        checked(cudaMemcpy(g.a.ptr,stripe.ptr+size_t(m)*start,sizeof(C)*size_t(m)*m,
                           cudaMemcpyDeviceToDevice),"copy diagonal block");
        time.updates+=seconds()-before;
        g.decompose(m);
        peak();
        // Normalize the upper part, including Y_i = D_i^-1 B'_i.
        // No lower block or intermediate T file survives this step.
        host.emplace_back(m,n-end+q);
        auto& current=host.back();
        time.upper+=current.data.size()*sizeof(C);
        for(int j=0;j<current.nc;j+=m) {
            const int z=std::min(m,current.nc-j);
            checked(cudaMemcpy(g.b.ptr,stripe.ptr+size_t(end+j)*m,sizeof(C)*size_t(m)*z,
                               cudaMemcpyDeviceToDevice),"copy block columns");
            g.substitute(m,z);
            save(current.col(j),size_t(m)*z);
        }
    }
    peak();
    stripe.release();g.release_arrays();
    g.t.reserve(size_t(q)*q);
    checked(cudaMemset(g.t.ptr,0,sizeof(C)*size_t(q)*q),"zero projected sum");
    // Restore incident solutions back to front and accumulate P_i X_i.
    // Once a solution is known it replaces the stored Y_i in host memory.
    for(int i=count-1;i>=0;--i) {
        auto& row=host[i];
        const int start=i*w,m=row.nr;
        C* y=row.col(row.nc-q);
        auto before=seconds();
        upload(g.b,y,size_t(m)*q);
        for(int j=i+1;j<count;++j) {
            auto& past=host[j];
            const int k=past.nr,offset=j*w-(start+m);
            upload(g.a,row.col(offset),size_t(m)*k);
            upload(g.obs,past.col(past.nc-q),size_t(k)*q);
            stream_update(g,m,q,k,g.a.ptr,g.obs.ptr,g.b.ptr,false);
        }
        if(i || job.check<0)save(y,size_t(m)*q);
        if(job.check<0) {
            for(int j=0;j<q;++j)std::copy_n(y+size_t(j)*m,m,b.col(j)+start);
        } else capture(compressed,g.b.ptr,start,m);
        time.updates+=seconds()-before;
        before=seconds();
        prepare_modes(job,mesh,g,q,q,start/4,m/4);
        dense_waves(g.waves,q,g.modes.ptr,nullptr,g.obs.ptr,false);
        time.waves+=seconds()-before;
        before=seconds();
        checked(cublasCgemm(g.ctx.blas,CUBLAS_OP_C,CUBLAS_OP_N,q,q,m,&tensor::one,
                           g.raw(g.obs),m,g.raw(g.b),m,&tensor::one,g.raw(g.t),q),
                "sum block projections");
        checked(cudaDeviceSynchronize(),"block projection");
        time.projection+=seconds()-before;
        peak();
    }
    time.uploaded=g.window.sent;time.downloaded=g.window.received;
    host.clear();
    const double before=seconds();
    t=Matrix<C>(q,q);
    g.t.get(t.raw(),t.data.size());
    time.projection+=seconds()-before;
    g.release_arrays();
    return time;
}
} // namespace prism::facets
