#pragma once
#include "operator.hpp"

// Variable-order tensor interpolation. Each input triangle remains planar
// and keeps its vertices. The long direction runs from the short base to
// the apex. A row is shortened and resampled as it approaches the apex.
namespace prism::facets {
struct Product {
    V a,b,c;
    Frame f;
    double base, height, shift, longest;
    int first, count=0, width=0;
    Axis outer;
    std::vector<Row> rows;
    std::vector<std::vector<double>> transfer;
    static Axis axis(int n,double edge) {
        if(n<1||n>2048)throw std::invalid_argument("invalid mapped axis count");
        Axis t(n,edge);
        double total=0.;
        for(double w:t.w)total+=w;
        for(auto& w:t.w)w*=2./total;
        return t;
    }
    Product(const V* corner,int order,std::istream& sizes,double edge,std::vector<Point>& points) :
        a(corner[0]),b(corner[1]),c(corner[2]),first(int(points.size())),outer(axis(order,edge)) {
        const V v=b-a,w=c-a;
        f.n=unit(v.cross(w)); f.a=unit(v); f.b=f.n.cross(f.a);
        base=length(v);height=f.b.dot(w);shift=f.a.dot(w);
        longest=std::max(length(w),length(c-b));
        if(!(base>0. && height>0. && std::isfinite(height)))
            throw std::invalid_argument("invalid mapped triangle");
        for(int j=0;j<outer.n;++j) {
            const double t=.5*(1.+outer.x[j]), y=height*t, half=.5*base*(1.-t);
            int n; sizes>>n;
            rows.push_back({y, .5*height*outer.w[j], half, axis(n,edge), count});
            const Row& row=rows.back();
            for(int i=0;i<n;++i) {
                const double x=shift*t+half*(1.+row.x.x[i]);
                const double area=row.w*half*row.x.w[i];
                points.push_back({a+f.point(x,y,0.),area,f});
            }
            width=std::max(width,n);
            count+=n;
        }
        // The transpose of the resampling map accumulates product weights
        // directly into the actual unknowns of each shortened row.
        if(width!=rows.front().x.n)throw std::invalid_argument("inconsistent row orders");
        for(const auto& row:rows) {
            int n=row.x.n;
            transfer.emplace_back();
            if(n!=width) {
                auto& map=transfer.back();
                map.resize(n*width);
                for(int i=0;i<width;++i)row.x.interpolate(rows.front().x.x[i],map.data()+i*n);
            }
        }
    }

    V closest(V x) const {
        const double t=x.y/height;
        if(t>=0. && t<=1. && x.x>=shift*t && x.x<=shift*t+base*(1.-t))
            return {x.x,x.y,0.};
        const V p[3]={{0.,0.,0.},{base,0.,0.},{shift,height,0.}};
        V foot=p[0]; double dist=x.norm2();
        for(int k=0;k<3;++k) {
            V u=p[k],v=p[(k+1)%3]-u;
            const double s=clamp((x-u).dot(v)/v.norm2(),0.,1.);
            const V trial=u+v*s;
            double d=(trial-x).norm2();
            if(d<dist) { dist=d; foot=trial; }
        }
        return foot;
    }

    template<bool real_only,bool planar>
    void near_weights(V x,V foot,const Orientation& axes,const Material& mat,int margin,
                      Kernels<Z>* work) const {
        constexpr int nf=real_only?(planar?3:12):24;
        const int stride=nf*width;
        std::vector<double> matrix(outer.n*stride),temporary(stride),ly(outer.n),lx(width);
        const double k=mat.scale;
        const double slope=longest/height;
        const double distance=planar?0.:length(x-foot)/slope;
        const double cy=planar?x.y:foot.y;
        const auto pieces=split(outer,0.,height/2,cy,distance,k*slope,margin,true);
        const Axis& inner=rows.front().x;
        visit(pieces,[&](double y,double wy) {
            const double eta=y/height,half=.5*base*(1.-eta),lo=shift*eta;
            if(half<base*1.e-14)return;
            outer.interpolate(2*eta-1.,ly.data());
            std::fill(temporary.begin(),temporary.end(),0.);
            const double dy=x.y-y;
            const double r=std::hypot(dy,x.z);
            const auto strips=split(inner,lo,half,x.x,r,k,margin,false);
            visit(strips,[&](double u,double wx) {
                const V d{x.x-u,dy,x.z};
                double v[nf];
                if constexpr(real_only) {
                    kernel<false,planar>(v,mat.m.real(),axes,d,wx*wy);
                } else {
                    if(d.norm2()<1.e-29)return;
                    Z values[12];
                    mat.kernel(values,axes,d,wx*wy,planar);
                    for(int h=0;h<12;++h) {
                        v[2*h]=values[h].real();
                        v[2*h+1]=values[h].imag();
                    }
                }
                inner.interpolate((u-lo-half)/half,lx.data());
                for(int h=0;h<nf;++h) {
                    double* target=temporary.data()+h*width;
                    const double coef=v[h];
                    #pragma omp simd
                    for(int i=0;i<width;++i)target[i]+=coef*lx[i];
                }
            });
            for(int j=0;j<outer.n;++j) {
                double* target=matrix.data()+j*stride;
                const double c=ly[j];
                #pragma omp simd
                for(int i=0;i<stride;++i)target[i]+=c*temporary[i];
            }
        });
        for(int j=0;j<outer.n;++j) {
            const Row& row=rows[j];
            const int n=row.x.n;
            const double* z=matrix.data()+j*stride;
            if(n!=width) {
                std::fill_n(temporary.data(),n*nf,0.);
                for(int h=0;h<nf;++h) for(int i=0;i<width;++i) {
                    const double c=z[h*width+i];
                    const double* map=transfer[j].data()+i*n;
                    double* target=temporary.data()+h*n;
                    #pragma omp simd
                    for(int k=0;k<n;++k)target[k]+=c*map[k];
                }
                z=temporary.data();
            }
            for(int i=0;i<n;++i) {
                auto& out=work[row.offset+i];
                if constexpr(!real_only) {
                    for(int h=0;h<12;++h)out[h]=Z(z[(2*h)*n+i],z[(2*h+1)*n+i]);
                } else if constexpr(planar) {
                    for(int h=0;h<2;++h) {
                        out[8+2*h]=axes.a[h]*z[i]+axes.b[h]*z[n+i];
                        out[9+2*h]=axes.a[h]*z[n+i]+axes.b[h]*z[2*n+i];
                    }
                } else {
                    for(int h=0;h<12;++h)out[h]=z[h*n+i];
                }
            }
        }
    }
};

struct Products {
    std::vector<Product> triangles;
    std::vector<Point> points;
    Material material;
    int margin;
    double reach;
    bool split_smooth=false;
    Products(const std::vector<V>& vertices,const std::string& path,Z index,int q,double near):
        material(index),margin(q),reach(near) {
        std::ifstream sizes(path);
        sizes.exceptions(std::ios::badbit|std::ios::failbit);
        int expected; double edge;
        sizes>>expected>>edge>>split_smooth;
        if(split_smooth && index.imag()!=0.)
            throw std::invalid_argument("separate smooth quadrature needs a real material");
        if(!(edge>=1. && edge<=32.&&expected>=1))throw std::invalid_argument("invalid edge parameter");
        points.reserve(expected);
        for(size_t j=0;j<vertices.size();j+=3) {
            int order; sizes>>order;
            triangles.emplace_back(vertices.data()+j,order,sizes,edge,points);
        }
        if(int(points.size())!=expected)throw std::runtime_error("inconsistent point count");
    }
    template<class T> void rows(int j,Matrix<T>& matrix,int begin,int count,int ns=0,int ncheck=0) const {
        const Product& s=triangles[j];
        const bool real_index=split_smooth;
        std::vector<Kernels<Z>> work(s.count);
        for(int ii=begin;ii<begin+count;++ii) {
            const int target=ncheck?int((static_cast<long long>(ii)*ns+ns/2)/ncheck):ii;
            const Point& node=points[target];
            const bool self=target>=s.first && target<s.first+s.count;
            const Orientation axes(node.f,s.f);
            V x=s.f.local(node.r-s.a);
            if(self)x.z=0.;
            const V foot=self?x:s.closest(x);
            const bool corrected=self || (x-foot).norm2()<sq(reach);
            if(corrected) {
                std::fill(work.begin(),work.end(),Kernels<Z>{});
                if(real_index) {
                    if(self)s.near_weights<true,true>(x,foot,axes,material,margin,work.data());
                    else s.near_weights<true,false>(x,foot,axes,material,margin,work.data());
                } else {
                    if(self)s.near_weights<false,true>(x,foot,axes,material,margin,work.data());
                    else s.near_weights<false,false>(x,foot,axes,material,margin,work.data());
                }
            }
            for(int l=0;l<s.count;++l) {
                const Point& pt=points[s.first+l];
                const V d=s.f.local(node.r-pt.r);
                auto& out=work[l];
                if(!corrected)material.kernel(out.data(),axes,d,pt.area,false);
                else if(real_index) {
                    double smooth[12];
                    kernel<true>(smooth,material.m.real(),axes,d,pt.area);
                    for(int h=0;h<12;++h)out[h].imag(smooth[h]);
                }
                put(matrix,4*(ii-begin),4*(s.first+l),out,target==s.first+l,material.eps);
            }
        }
    }
    template<class T> Matrix<T> build(int first,int count) const {
        Matrix<T> matrix(4*count,4*int(points.size()));
        #pragma omp parallel for schedule(dynamic)
        for(int j=0;j<int(triangles.size());++j)rows(j,matrix,first,count);
        return matrix;
    }
};
} // namespace prism::facets
