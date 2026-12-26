#pragma once
// Experimental exact reuse of near integration on D6h-aligned product patches.
// The geometry, GMRES vectors and pFFT grid remain expanded. No incident
// symmetry is assumed. Called inside prism::facets::mfree.
struct NearOrbit {
    using Jobs=std::vector<std::vector<mapped::JobPair>>;
    static constexpr int count=24;
    static constexpr unsigned flip=0x80000000u;
    std::vector<unsigned> reverse;
    std::vector<unsigned char> owner;
    std::vector<int> source_image,target_row;
    static int sy(int q) {return (q&2)?-1:1;}
    static int parity(int q) {return (q&1)?-sy(q):sy(q);}
    static V image(V r,int q) {
        if(q&2)r.y=-r.y;
        if(q&1)r.z=-r.z;
        return rotate(r,q/4);
    }
    static int product(int q,int h) {
        return 4*((6+q/4+sy(q)*(h/4))%6)+((q^h)&3);
    }
    static bool equal(V a,V b) {return (a-b).norm2()<1.e-19;}
    static void require(bool test) {
        if(!test)throw std::runtime_error("D6h near compression requires equivalent patches, frames and complete node orbits");
    }
    // A mirror maps (a,b) to (-Q a,Q b) on each oriented patch.
    // Symmetric Gauss abscissae are then read backwards along the row.
    size_t build(const Products& g,const std::vector<int>& parents,Jobs& near,size_t full,bool compress_lists) {
        const int nt=int(g.triangles.size()),np=int(g.points.size());
        require(nt>0 && nt%count==0 && np%count==0 && full%count==0);
        const size_t terms=full/count;
        require(terms<=2147483647ULL);
        reverse.resize(np);owner.assign(np,0);
        std::vector<int> maps(size_t(nt)*count,-1),reps;
        auto map=[&](int p,int q)->int& {return maps[size_t(p)*count+q];};
        for(int p=0;p<nt;++p) {
            if(map(p,0)>=0)continue;
            reps.push_back(p);
            const auto& t=g.triangles[p];
            int members[count]{};
            for(int q=0;q<count;++q) {
                const int d=parity(q);
                const V a=image(d>0?t.a:t.b,q),b=image(d>0?t.b:t.a,q),c=image(t.c,q);
                int found=-1;
                for(int l=0;l<nt;++l) {
                    const auto& s=g.triangles[l];
                    if(equal(a,s.a)&&equal(b,s.b)&&equal(c,s.c)) {
                        require(found<0);found=l;
                    }
                }
                require(found>=0 && map(found,0)<0);
                const auto& s=g.triangles[found];
                require(equal(image(t.f.a,q)*d,s.f.a) && equal(image(t.f.b,q),s.f.b)
                        && equal(image(t.f.n,q),s.f.n) && t.rows.size()==s.rows.size() && t.count==s.count);
                for(size_t h=0;h<s.rows.size();++h) {
                    const auto& row=s.rows[h];const int n=row.x.n;
                    require(n==t.rows[h].x.n && row.offset==t.rows[h].offset);
                    for(int e=0;e<n;++e) {
                        const int u=s.first+row.offset+e,r=s.first+row.offset+n-1-e;
                        reverse[u]=unsigned(r)|(d<0?flip:0u);
                        const int i=t.first+row.offset+(d<0?n-1-e:e);
                        require(equal(image(g.points[i].r,q),g.points[u].r));
                        const double ratio=g.points[i].area/g.points[u].area;
                        require(std::abs(1.-ratio)<1.e-8);
                    }
                }
                for(int h=0;h<q;++h)require(members[h]!=found);
                members[q]=found;
            }
            require(members[0]==p);
            for(int h=0;h<count;++h)
                for(int q=0;q<count;++q)map(members[h],q)=members[product(q,h)];
        }
        require(reps.size()*count==size_t(nt));
        if(compress_lists) {
            // For each target store the representative and the action that
            // maps it to the target. For every source store its 24 images.
            target_row.resize(np);
            source_image.resize(size_t(count)*np);
            for(int p=0;p<nt;++p) {
                const auto& t=g.triangles[p];
                for(int q=0;q<count;++q) {
                    const int start=g.triangles[map(p,q)].first;
                    for(int j=0;j<t.count;++j) {
                        const int index=start+j;
                        source_image[size_t(q)*np+t.first+j]=parity(q)>0?index:int(reverse[index]&~flip);
                    }
                }
            }
        }
        size_t used=0;
        for(int p:reps) {
            const auto& t=g.triangles[p];
            for(int j=0;j<t.count;++j) {
                const int i=t.first+j;
                owner[i]=1;
                if(compress_lists)target_row[i]=i;
                for(auto& k:near[i]) {
                    const auto& s=g.triangles[k.patch];
                    const bool flat=parents[p]==parents[k.patch];
                    require(used<terms);
                    k.slot=flat?-1-int(used):int(used);
                    used+=(flat?1:3)*s.count;
                }
                for(int q=1;q<count;++q) {
                    const int u=map(p,q);
                    int dst=g.triangles[u].first+j;
                    if(parity(q)<0)dst=int(reverse[dst]&~flip);
                    if(compress_lists)target_row[dst]=q*np+i;
                    auto& row=near[dst];
                    require(row.size()==near[i].size());
                    for(const auto& k:near[i]) {
                        const int src=map(k.patch,q);
                        auto z=std::lower_bound(row.begin(),row.end(),src,
                             [](const mapped::JobPair& x,int v){return x.patch<v;});
                        require(z!=row.end() && z->patch==src && z->self==k.self
                                && (parents[u]==parents[src])==(k.slot<0));
                        z->slot=k.slot;
                    }
                }
            }
        }
        require(used==terms);
        return used;
    }
};
