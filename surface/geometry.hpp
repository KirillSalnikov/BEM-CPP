#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define PRISM_HD __host__ __device__
#else
#define PRISM_HD
#endif

namespace prism {
using Z = std::complex<double>;
using C = std::complex<float>;
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double sqrt3 = 1.7320508075688772935;
constexpr Z I = {0, 1};
constexpr int parity(int i) { return (i & 1) ? -1 : 1; }
PRISM_HD inline double sq(double x) { return x*x; }
inline double clamp(double x, double lower, double upper) {
    return std::min(upper, std::max(lower, x));
}

struct V {
    double x, y, z;
    PRISM_HD V operator+(V v) const { return {x+v.x, y+v.y, z+v.z}; }
    PRISM_HD V operator-(V v) const { return {x-v.x, y-v.y, z-v.z}; }
    PRISM_HD V operator*(double a) const { return {x*a, y*a, z*a}; }
    PRISM_HD double dot(V v) const { return x*v.x+y*v.y+z*v.z; }
    PRISM_HD double norm2() const { return dot(*this); }
    PRISM_HD V cross(V b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
};
constexpr V ex{1,0,0}, ey{0,1,0}, ez{0,0,1};
inline V rotate(V p, int step) {
    static constexpr double c[6] = {1, .5, -.5, -1, -.5, .5};
    static constexpr double s[6] = {0, sqrt3/2, sqrt3/2, 0, -sqrt3/2, -sqrt3/2};
    return {p.x*c[step]-p.y*s[step], p.x*s[step]+p.y*c[step], p.z};
}

// Coordinates are in units of 1/k0. Each patch has a right-handed frame.
struct Frame {
    V a,b,n;
    V point(double u, double v, double dist) const { return a*u+b*v+n*dist; }
    PRISM_HD V local(V p) const { return {a.dot(p), b.dot(p), n.dot(p)}; }
};
inline Frame frame(bool cap, int rot = 0, int sign = 1) {
    if (cap) return {rotate(ex,rot), rotate(ey,rot)*sign, ez*sign};
    return {rotate(ex,rot), ez, rotate(ey,rot)*(-1)};
}

struct Rule {
    int n = 0;
    std::vector<double> x,w;
    explicit Rule(int count = 0): n(count), x(n), w(n) {
        for (int i=0; i<(n+1)/2; ++i) {
            double t = std::cos(pi*(i+.75)/(n+.5));
            for (int k=0; k<=25; ++k) {
                double a=1., b=0.;
                for (int j=1; j<=n; ++j) {
                    // gauss() caches one rule per thread. The calling host
                    // code can come from either a C++ or a CUDA translation
                    // unit with different contraction flags. Use the same
                    // rounding in both, even for the first visit by a worker.
                    const double v=std::fma((2*j-1)*t,a,-(j-1)*b)/j;
                    b=a; a=v;
                }
                const double slope = n*std::fma(-t,a,b)/std::fma(-t,t,1.);
                if (std::abs(a/slope)<4.e-16) {
                    if (i==n-1-i) t=0.;
                    x[i]=-t; x[n-1-i]=t;
                    w[i]=w[n-1-i]=2/(std::fma(-t,t,1.)*slope*slope);
                    break;
                }
                t -= a/slope;
                if (k==25) throw std::runtime_error("Gauss root did not converge");
            }
        }
    }
};
inline const Rule& gauss(int n) {
    static thread_local std::map<int, Rule> cache;
    return cache.try_emplace(n, n).first->second;
}

// Gauss-Legendre on s followed by x=asin(beta*s)/asin(beta).
// This approaches a constant spacing away from edges as the degree grows.
struct Axis {
    int n;
    double beta, angle, width;
    std::vector<double> x, w, bary;
    explicit Axis(int count, double edge) : n(count), beta(1/std::cosh(edge/n)),
        angle(std::asin(beta)), width(0.), x(n), w(n), bary(n) {
        const auto &r=gauss(n);
        for(int i=0; i<n; ++i) {
            x[i]=std::asin(beta*r.x[i])/angle;
            w[i]=r.w[i]*beta/(angle*std::sqrt(1-sq(beta*r.x[i])));
            bary[i]=parity(i)*std::sqrt((1-sq(r.x[i]))*r.w[i]);
            if (i>0) width=std::max(width,(x[i]-x[i-1])/2);
        }
    }
    double param(double u) const { return std::sin(u*angle)/beta; }
    void interpolate(double u, double* out) const {
        const auto &g=gauss(n);
        const double t=param(u);
        double norm=0.;
        for(int i=0; i<n; ++i) {
            const double d=t-g.x[i];
            if (std::abs(d)<2e-15) {
                std::fill_n(out,n,0.);
                out[i]=1.;
                return;
            }
            out[i]=bary[i]/d;
            norm+=out[i];
        }
        const double scale=1/norm;
        for(int i=0; i<n; ++i) out[i]*=scale;
    }
    static int choose(double length, double step, double edge, int base) {
        int n=(base+1)/2*2;
        while (Axis(n,edge).width * length > step) {
            n+=2;
            if (n>1500) throw std::runtime_error("increase the grid spacing");
        }
        return n;
    }
};

struct Site {
    V r;                 // point on the top or representative vertical patch
    double weight;
    int row, col, id;
    bool cap;
    double v;            // signed in-plane coordinate, different from global y on a pit
    Frame axes;          // outward right-handed frame of the representative site
};
struct Row {
    double y, w, half;
    Axis x;
    int offset;
};
struct Patch {
    bool cap;
    double length, height, normal, mid, half;
    double depth, slant_edge;
    Axis v;
    std::vector<Row> rows;
    int count=0, full=0, max_u=0;
    double width(double y) const {
        if(!cap) return length/2;
        return depth==0 ? -y/sqrt3 : -y*length/(4*half);
    }
    // Maximum stretch of a line from the apex to a point on the base.
    double vertical_scale() const {
        return !cap ? 1. : depth==0 ? 2/sqrt3 : slant_edge/(2*half);
    }
    // The lower source is the z-reflection of both upper tangents. Use
    // their cross product as the local coordinate normal. The axial-vector
    // sign under reflection is applied by Pair::place / matrix_tile.
    Frame source_frame(int rot=0,int sign=1) const {
        if(depth==0) return frame(cap,rot);
        const double c=length*sqrt3/(4*half), s=sign*depth/(2*half);
        return {rotate(ex,rot),rotate({0,c,-s},rot),rotate({0,s,c},rot)};
    }
    Patch(bool cap, double radius, double h, double step, double edge, int base,
          double cap_scale,double cavity_mu=0.) : cap(cap),length(radius),height(h),
        normal(cap ? (1-cavity_mu)*h/2 : radius*sqrt3/2),
        mid(cap ? -std::hypot(radius*sqrt3/4,cavity_mu*h/4) : 0),
        half(cap ? -mid : h/2),depth(cap ? cavity_mu*h/2 : 0.),
        slant_edge(std::hypot(radius,depth)),
        v(Axis::choose(cap ? slant_edge : h,cap ? cap_scale*step : step,edge,base),edge) {
        for (int j=0; j<v.n; ++j) {
            double y=mid+half*v.x[j], a=width(y);
            const int nu=Axis::choose(2*a,cap ? cap_scale*step : step,edge,base);
            rows.push_back({y,half*v.w[j],a,Axis(nu,edge),full});
            full+=nu;
            if (cap || y>0) count+=nu/2;
            max_u=std::max(max_u,nu);
        }
    }
    // Squared Euclidean distance to the finite polygon in the local frame.
    double dist2(V p) const {
        const double x=std::abs(p.x), y=p.y;
        if(!cap) return sq(std::max(0.,x-length/2))+sq(std::max(0.,std::abs(y)-half))
                      +sq(p.z-normal);
        if (y>=-2*half && y<=0 && x<=width(y)) return sq(p.z-normal);
        const double u=clamp((.5*length*x-2*half*y)/sq(slant_edge),0.,1.);
        const double diag=sq(x-.5*length*u)+sq(y+2*half*u);
        const double base=sq(y+2*half)+sq(std::max(x-length/2,0.));
        return std::min(diag,base)+sq(p.z-normal);
    }
};
// ka always refers to the volume of material. Two pyramids of
// depth mu*H/2 leave the fraction 1-mu/3 of the original prism.
inline double column_width(double x,double aspect,double cavity_mu) {
    if(!(cavity_mu>=0 && cavity_mu<1))
        throw std::invalid_argument("cavity-mu must be in [0,1)");
    return x*std::cbrt(8*pi/(3*sqrt3*aspect*(1-cavity_mu/3)));
}
struct Mesh {
    double ka,aspect,width,radius,h;
    std::array<Patch,2> patches;
    std::vector<Site> points; // x>0, z>0 within representative patches
    int n;
    double area=0.;
    Mesh(double x,double aspect,double step,double edge,int base,double cap_scale=1.,double cavity_mu=0.)
        : ka(x),aspect(aspect),width(column_width(x,aspect,cavity_mu)),
          radius(width/sqrt3),h(width*aspect),
          patches{Patch(false,radius,h,step,edge,base,cap_scale),
                  Patch(true,radius,h,step,edge,base,cap_scale,cavity_mu)} {
        for(const Patch &p:patches) {
            const Frame axes=p.source_frame();
            const V origin=p.cap ? ez*p.normal : axes.n*p.normal;
            for(int j=p.cap ? 0 : p.v.n/2; j<p.v.n; ++j) {
                const auto &r=p.rows[j];
                for(int i=r.x.n/2; i<r.x.n; ++i) {
                    const V xyz=origin+axes.point(r.half*r.x.x[i],r.y,0.);
                    const double weight=r.half*r.x.w[i]*r.w;
                    points.push_back({xyz,weight,j,i,r.offset+i,p.cap,r.y,axes});
                    area+=24*weight;
                }
            }
        }
        n=int(points.size());
    }
    double exact_area() const { return 6*radius*(h+2*patches[1].half); }
    int source_id(int i, int sx, int sz) const {
        const auto &s=points[i];
        const Patch &p=patches[s.cap];
        const int row=(sz>0 || s.cap) ? s.row : p.v.n-1-s.row;
        const auto &r=p.rows[row];
        return r.offset+(sx>0 ? s.col : r.x.n-1-s.col);
    }
};
} // namespace prism
