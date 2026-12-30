#pragma once
// Host-side initial guesses for the next sampled surface in a batch.
// Included in prism::facets::mfree. Only the interpolation axes and the
// physical (right-preconditioned) solution are kept. No T or operator data.
struct SurfaceSeed {
    struct Patch {
        int first,width;
        Axis outer;
        std::vector<Row> rows;
        explicit Patch(const Product& s):first(s.first),width(s.width),outer(s.outer),rows(s.rows) {}
    };
    int nodes=0;
    std::vector<Patch> patches;
    std::vector<C> values;

    SurfaceSeed(const Products& g,int rays):nodes(int(g.points.size())) {
        patches.reserve(g.triangles.size());
        for(const auto& t:g.triangles)patches.emplace_back(t);
        values.resize(8ULL*nodes*rays);
    }
    void save(int ray,const C* data) {
        std::copy_n(data,8ULL*nodes,values.data()+8ULL*nodes*ray);
    }
    // Corner and incidence bytes have been checked by the batch reader.
    // Thus tangent frames match. Interpolate each shortened row in its
    // own mapped coordinate before interpolating along the long axis.
    void interpolate(const Products& g,int ray,C* dst) const {
        const int nt=int(g.points.size());
        const C* all=values.data()+8ULL*nodes*ray;
        #pragma omp parallel for schedule(dynamic)
        for(int p=0;p<int(patches.size());++p) {
            const Product& t=g.triangles[p];
            const Patch& s=patches[p];
            std::vector<double> wy(s.outer.n),wx(s.width);
            for(int j=0;j<t.outer.n;++j) {
                s.outer.interpolate(t.outer.x[j],wy.data());
                const auto& row=t.rows[j];
                for(int l=0;l<row.x.n;++l) {
                    double sums[16]={};
                    for(int u=0;u<s.outer.n;++u){
                        if(wy[u]==0.)continue;
                        const auto& pre=s.rows[u];
                        pre.x.interpolate(row.x.x[l],wx.data());
                        for(int h=0;h<2;++h) {
                            const auto* src=reinterpret_cast<const float*>(all+4ULL*(h*nodes+s.first+pre.offset));
                            for(int k=0;k<pre.x.n;++k){
                                const double c=wy[u]*wx[k];
                                for(int e=0;e<8;++e)sums[h*8+e]+=src[8*k+e]*c;
                            }
                        }
                    }
                    for(int h=0;h<2;++h)for(int e=0;e<4;++e) {
                        const int u=8*h+2*e;
                        dst[4ULL*(h*nt+t.first+row.offset+l)+e]=C(sums[u],sums[u+1]);
                    }
                }
            }
        }
    }
};
