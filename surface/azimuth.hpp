#pragma once
#include "probes.hpp"
#include "polar.hpp"
#include "../facets/directions.hpp"

namespace prism {
// Padded sampling of the incident field on one D6h azimuth sector.
// The same linear combination applies to the two solved surface currents.
// Grid weights, roll directions and nonlinear Mueller products are untouched.
struct AzimuthPlan {
    struct Ring {
        int first,count;           // requested detectors
        int start,inputs;          // right hand sides, in pairs
        int check;                 // one additional direct solution, or -1
    };
    PolarStencil polar;
    std::vector<Ring> rings;
    std::vector<directions::Incidence> solved;
    std::vector<double> phi;
    int max_inputs=0,max_output=0,compressed=0;
    static constexpr double limit=1.e-8;

    // Jacobi-Anger: |J_m(t)| <= exp(t sinh(u)-m u), u>0. The incident
    // polarization vectors shift the Fourier order by at most one. Bound
    // both tails and their aliases by a geometric series starting at 6q-1.
    static int samples(double t) {
        if(!(t>=0. && t<=1.e6)) throw std::invalid_argument("invalid transverse radius");
        if(t==0.) return 1;
        for(int q=int(t/6)+1;q<=200000;++q) {
            const double m=6*q-1;
            if(m<=t) continue;
            const double u=std::acosh(m/t);
            if(8*std::exp(std::sqrt((m-t)*(m+t))-m*u)<=limit*(-std::expm1(-u))) return q;
        }
        throw std::runtime_error("azimuth sampling limit");
    }
    static directions::Incidence ray(double z,double r,double angle) {
        const double x=std::cos(angle),y=std::sin(angle);
        return {{r*x,r*y,z},{z*x,z*y,-r},{-y,x,0},0.};
    }
    AzimuthPlan(const directions::Grid& grid,const Mesh& mesh,bool meridian=false) {
        const auto& rays=grid.rays;
        // Bound reconstruction scratch on oversampled or unusually large meshes.
        const size_t words=size_t(mesh.n)*192;
        const int cap=int(std::max<size_t>(1,std::min<size_t>(512,(1536ULL<<20)/(words*sizeof(C)))));
        for(int first=0;first<int(rays.size());) {
            const auto& d=rays[first].d;
            const double r=std::hypot(d.x,d.y);
            int count=0;
            while(first+count<int(rays.size()) && count<cap) {
                const auto& b=rays[first+count];
                const double a=std::atan2(-b.b.x,b.b.y);
                const auto expected=ray(d.z,r,a);
                if((expected.d-b.d).norm2()>1.e-25) break;
                if((expected.a-b.a).norm2()+(expected.b-b.b).norm2()>1.e-25)
                    throw std::invalid_argument("azimuth compression requires unrolled incident frames");
                phi.push_back(a);
                ++count;
            }
            if(!count) throw std::invalid_argument("invalid azimuth ring");
            const int start=int(solved.size()),q=samples(mesh.radius*r);
            int check=-1;
            if(meridian || q+1<count) {
                // Midpoints give 12q distinct samples under D6h. Select a
                // validation frame as far as possible from the sampled phases.
                // On an interpolated meridian the only direct input is
                // the held-out check. Anchor rings span all azimuths.
                if(!meridian || rings.size()%2==0)
                    for(int j=0;j<q;j++) solved.push_back(ray(d.z,r,pi*(j+.5)/(6*q)));
                double best=-1;
                for(int j=0;j<count;j++) {
                    const double v=std::abs(std::remainder(6*q*phi[first+j]/pi-.5,1.));
                    if(v>best) {best=v;check=j;}
                }
                solved.push_back(rays[first+check]);
                ++compressed;
                max_output=std::max(max_output,count);
            } else {
                solved.insert(solved.end(),rays.begin()+first,rays.begin()+first+count);
            }
            const int inputs=int(solved.size())-start;
            rings.push_back({first,count,start,inputs,check});
            max_inputs=std::max(max_inputs,inputs);
            first+=count;
        }
        if(meridian) {
            const int n=int(rings.size())-1;
            polar=PolarStencil(n,std::hypot(mesh.radius,.5*mesh.h));
            for(int i=0;i<=n;++i) {
                const auto& d=rays[rings[i].first].d;
                if(std::abs(std::atan2(std::hypot(d.x,d.y),d.z)-i*(pi/(2*n)))>1.e-12)
                    throw std::invalid_argument("polar compression needs full equally spaced beta rings in one batch");
            }
            if(solved.size()>=rays.size())
                throw std::invalid_argument("polar compression gives no savings on this grid");
        }
    }

    // Trigonometric cardinal function for an even periodic rule. Split the
    // Nyquist coefficient evenly between positive and negative frequencies.
    static double kernel(double x,int n) {
        const double u=.5*std::remainder(x,2*pi);
        return std::abs(u)<1.e-14?1.:std::sin(n*u)/(n*std::tan(u));
    }
    // A(phi+g*pi/3)=exp(-isg*pi/3) A(phi), B transforms with the opposite
    // phase. Reflection phi -> pi-phi swaps A and B, and changes the sign
    // of incident polarization b. For s=0,3 use the mirror eigenvalue.
    std::vector<C> weights(const Ring& w,int s,int mirror) const {
        if(w.check<0) throw std::logic_error("uncompressed ring");
        const int q=w.inputs-1,ld=(mirror?2:4)*w.inputs;
        std::vector<C> result(size_t(ld)*(mirror?2:4)*w.count);
        Z phase[6];
        for(int g=0;g<6;g++) {
            V v=rotate(ex,g*s%6);
            phase[g]=Z(v.x,-v.y);
        }
        for(int j=0;j<w.count;j++) for(int i=0;i<q;i++) {
            const double angle=pi*(i+.5)/(6*q),p=phi[w.first+j];
            Z u{},v{};
            for(int g=0;g<6;g++) {
                const double t=p-g*(pi/3);
                u+=phase[g]*kernel(t-angle,12*q);
                v+=phase[g]*kernel(t-(pi-angle),12*q);
            }
            for(int pol=0;pol<2;pol++) {
                const int ix=2*i+pol,jx=2*j+pol;
                const Z other=pol?-v:v;
                if(mirror) result[size_t(jx)*ld+ix]=C(u+double(mirror)*other);
                else {
                    auto* a=result.data()+size_t(jx)*ld;
                    auto* b=a+size_t(2*w.count)*ld;
                    a[ix]=C(u); a[ix+2*w.inputs]=C(other);
                    b[ix]=C(std::conj(other)); b[ix+2*w.inputs]=C(std::conj(u));
                }
            }
        }
        // The extra check columns have zero weight in every reconstructed beam.
        return result;
    }
};
} // namespace prism
