#pragma once
#include "../surface/solver.hpp"

// High-order Nyström discretization on a closed triangulated boundary.
// Local coordinates are scaled by the exterior wave number. The same
// four current components and Müller jump terms are used by both engines.
namespace prism::facets {
struct Point {
    V r;
    double area;
    Frame f;
};
inline double length(V v) { return std::sqrt(v.norm2()); }
inline V unit(V v) { return v*(1./length(v)); }

struct Triangle {
    V p[3];
    Frame frame;
    double jac, diameter;
    int first, degree, count;
    // Inverse of the quadratic Bernstein matrix evaluated at the nodes.
    double coeff[6][6]{};
    Triangle(const V* corner,int degree,std::vector<Point>& points) :
        p{corner[0],corner[1],corner[2]},first(int(points.size())),degree(degree) {
        const V v=p[1]-p[0],w=p[2]-p[0],normal=v.cross(w);
        jac=length(normal);
        diameter=std::max({length(v),length(w),length(p[2]-p[1])});
        if(!(jac>0.) || !std::isfinite(jac)) throw std::invalid_argument("degenerate triangle");
        frame.n=unit(normal);
        frame.a=unit(v);
        frame.b=frame.n.cross(frame.a);
        auto add=[&](V s,double wt) {
            points.push_back({p[0]*s.x+p[1]*s.y+p[2]*s.z,wt*.5*jac,frame});
        };
        auto orbit=[&](double s,double wt) {
            for(int i=0;i<3;++i) {
                double q[3]={s,s,s};
                q[i]=1.-2*s;
                add({q[0],q[1],q[2]},wt);
            }
        };
        if(degree==0) add({1./3,1./3,1./3},1.);
        else if(degree==1) orbit(1./6,1./3);
        else if(degree==2) {
            orbit(.09157621350977074346,.10995174365532186764);
            orbit(.44594849091596488632,.22338158967801146570);
            // Interpolate the six values exactly. Invert once per triangle.
            double m[6][12]{};
            for(int i=0;i<6;++i) {
                double s=i<3?.09157621350977074346:.44594849091596488632;
                double u[3]={s,s,s}; u[i%3]=1.-2*s;
                for(int j=0;j<3;++j) {
                    m[i][j]=u[j]*u[j]; m[i][3+j]=u[(j+1)%3]*u[(j+2)%3];
                }
                m[i][i+6]=1.;
            }
            for(int i=0;i<6;++i) {
                int pivot=i;
                for(int j=i+1;j<6;++j) if(std::abs(m[j][i])>std::abs(m[pivot][i]))pivot=j;
                if(i!=pivot) for(int j=0;j<12;++j) std::swap(m[i][j],m[pivot][j]);
                const double r=1./m[i][i];
                for(int j=i;j<12;++j)m[i][j]*=r;
                for(int k=0;k<6;++k) if(k!=i) {
                    const double f=m[k][i];
                    for(int j=i;j<12;++j)m[k][j]-=f*m[i][j];
                }
            }
            for(int i=0;i<6;++i) for(int j=0;j<6;++j)coeff[i][j]=m[i][j+6];
        } else throw std::invalid_argument("supported triangle degrees are 0, 1, 2");
        count=int(points.size())-first;
    }
    PRISM_HD void cardinal(const double *s,double* c) const {
        if(degree==0) { c[0]=1.;return; }
        if(degree==1) {
            for(int i=0;i<3;++i)c[i]=2.*s[i]-1./3.;
            return;
        }
        for(int i=0;i<6;++i)c[i]=0.;
        for(int j=0;j<3;++j) {
            const double a=s[j]*s[j],b=s[(j+1)%3]*s[(j+2)%3];
            for(int i=0;i<6;++i)c[i]+=a*coeff[j][i]+b*coeff[j+3][i];
        }
    }
    // Orthogonal projection inside the face, otherwise closest edge point.
    V closest(V r,double *s) const {
        V u=p[1]-p[0],v=p[2]-p[0],d=r-p[0];
        s[1]=d.cross(v).dot(frame.n)/jac;
        s[2]=u.cross(d).dot(frame.n)/jac;
        s[0]=1.-s[1]-s[2];
        if(std::min({s[0],s[1],s[2]})>=0.) return p[0]+u*s[1]+v*s[2];
        double best=1.e300;
        V pick=p[0];
        for(int i=0;i<3;++i) {
            const int j=(i+1)%3;
            V e=p[j]-p[i];
            const double z=clamp((r-p[i]).dot(e)/e.norm2(),0.,1.);
            const V x=p[i]+e*z;
            if((x-r).norm2()<best) {
                best=(x-r).norm2();
                pick=x;
                s[i]=1.-z;s[j]=z;s[(i+2)%3]=0.;
            }
        }
        return pick;
    }
};

// For z = w r, the curl numerator is (i z - 1) exp(i z).
// The constant Hessian terms cancel before any division by r^3.
struct Material {
    Z m,eps;
    double scale;
    explicit Material(Z m):m(m),eps(m*m),scale(std::max(1.,std::abs(m))) {}
    inline void kernel(Z* dst,const Orientation& axes,V d,double area,bool self)const {
        const double r2=d.norm2(),r=std::sqrt(r2);
        if(!(r>0.)) throw std::domain_error("singular target in quadrature");
        Z a,c,cc;
        if(scale*r<.16) {
            Z t(1.),v(1.);
            c=0.;a=0.;cc=eps-Z(1.);
            for(int k=1;k<=13;++k) {
                t*=Z(0.,r/k);
                v*=m;
                if(k==1)continue;
                const Z f=double(k-1)*t;
                const Z h=f*(Z(1.)-v);
                c+=h;
                a-=double(k-1)*h;
                cc+=f*(Z(1.)-eps*v);
            }
        } else {
            const Z u{std::cos(r),std::sin(r)};
            double s=r*m.real(),atten=std::exp(-r*m.imag());
            const Z v=atten*Z(std::cos(s),std::sin(s));
            const Z c0=Z(-1.,r)*u,cm=(Z(-1.)+I*r*m)*v;
            c=c0-cm;
            cc=c0-eps*cm;
            a=r2*(u-eps*v)+c;
        }
        const Z b=-a-2.*c;
        const double w=area/(4*pi*r2*r);
        axes.project(dst,self?Z(0.):w*c,self?Z(0.):w*cc,w*a,(w/r2)*b,d.x,d.y,d.z);
    }
};

// Fan from the closest point on the source. When source=target face,
// the radial Jacobian t cancels the 1/r singularity. For adjacent faces,
// sinh coordinates resolve both the closest radial and edge distances.
inline void corrected(const Triangle& s,V target,const Orientation& axes,
                      V foot,const double* weight,const Material& mat,bool self,
                      const Rule& q,Kernels<Z>* sum) {
    const V delta=target-foot;
    const double gap=self?0.:length(delta);
    for(int i=0;i<3;++i) {
        const int j=(i+1)%3,k=(i+2)%3;
        const double jac=s.jac*weight[k];
        if(!(jac>s.jac*1.e-14))continue;
        V a=s.p[i]-foot,e=s.p[j]-s.p[i];
        const double inv=1./e.norm2();
        const double center=-e.dot(a)*inv;
        const double span=std::sqrt((sq(gap)+(a+e*center).norm2())*inv);
        const double lower=std::asinh(-center/span);
        const double upper=std::asinh((1.-center)/span);
        const double half=.5*(upper-lower);
        for(int l=0;l<q.n;++l) {
            const double arg=lower+half*(1.+q.x[l]);
            const double u=center+span*std::sinh(arg);
            const double w=.5*jac*q.w[l]*half*span*std::cosh(arg);
            const V v=a+e*u;
            const double h=length(v);
            const bool graded=!self && h>2*gap && gap>0.;
            const double scale=graded?gap/h:1.;
            const double rate=graded?std::asinh(h/gap):1.;
            for(int t=0;t<q.n;++t) {
                const double r=.5*(1.+q.x[t])*rate;
                const double z=graded?scale*std::sinh(r):r;
                const double area=w*q.w[t]*z*(graded?scale*rate*std::cosh(r):1.);
                const V d=s.frame.local(delta-v*z);
                Z vals[12];
                mat.kernel(vals,axes,d,area,self);
                double bc[3],card[6];
                for(int m=0;m<3;++m)bc[m]=(1.-z)*weight[m];
                bc[i]+=z*(1.-u);bc[j]+=z*u;
                s.cardinal(bc,card);
                for(int m=0;m<s.count;++m)
                    for(int a=0;a<12;++a)sum[m][a]+=card[m]*vals[a];
            }
        }
    }
}

template<class T> inline void put(Matrix<T>& a,int r,int c,const Kernels<Z>& g,
                                  bool diagonal,Z eps) {
    for(int u=0;u<2;++u) for(int v=0;v<2;++v) {
        const int k=2*u+v;
        const Z d=diagonal && u==v ? 1. : 0.;
        a(r+u,  c+v  )=T(d-g[k]);
        a(r+u+2,c+v+2)=T(.5*(Z(1.)+eps)*d-g[4+k]);
        a(r+u,  c+v+2)=T(-I*g[8+k]);
        a(r+u+2,c+v  )=T( I*g[8+k]);
    }
}

struct Geometry {
    std::vector<Point> points;
    std::vector<Triangle> triangles;
    Material material;
    int quadrature;
    double reach;
    Geometry(const std::vector<V>& vertices,int p,Z index,int q,double near):
        material(index),quadrature(q),reach(near) {
        for(size_t i=0;i<vertices.size();i+=3)
            triangles.emplace_back(vertices.data()+i,p,points);
    }
    template<class T> void rows(int j,Matrix<T>& a,int first,int count,int ns=0,int ncheck=0) const {
        const Triangle& s=triangles[j];
        const Rule& q=gauss(quadrature);
        for(int ii=first;ii<first+count;++ii) {
            const int i=ncheck?int((static_cast<long long>(ii)*ns+ns/2)/ncheck):ii;
            const Point& node=points[i];
            const bool self=i>=s.first && i<s.first+s.count;
            const Orientation axes(node.f,s.frame);
            double bc[3];
            const V origin=s.closest(node.r,bc);
            Kernels<Z> work[6]{};
            if(self || (origin-node.r).norm2()<sq(s.diameter*reach)) {
                corrected(s,node.r,axes,origin,bc,material,self,q,work);
            } else {
                for(int l=0;l<s.count;++l) {
                    const Point& pt=points[s.first+l];
                    material.kernel(work[l].data(),axes,s.frame.local(node.r-pt.r),pt.area,false);
                }
            }
            for(int l=0;l<s.count;++l) {
                put(a,4*(ii-first),4*(s.first+l),work[l],i==s.first+l,material.eps);
            }
        }
    }
    template<class T> Matrix<T> build(int first,int count) const {
        Matrix<T> a(4*count,4*int(points.size()));
        #pragma omp parallel for schedule(dynamic)
        for(int j=0;j<int(triangles.size());++j)rows(j,a,first,count);
        return a;
    }
};
} // namespace prism::facets
