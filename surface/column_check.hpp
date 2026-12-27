#pragma once
#include "probes.hpp"
#include "residual.hpp"

namespace prism {
// Direct double-precision reference rows at all 24 images of each sampled
// site. No pFFT, cached device weights or projected right-hand sides enter
// this test. Symmetry can annihilate all incident power in one Fourier
// component, so normalize by the physical RHS of each polarization.
template<class Scalar>
inline double check_column(const Probes& probe,const Matrix<Scalar>& x,const Mesh& mesh,
                           double m,double reach,int margin,int checks,const std::string& path,
                           Matrix<Z>* defect=nullptr) {
    if(!checks)return 0.;
    const int n=mesh.n;
    if(checks<0 || checks>n || x.nr!=96*n || x.nc!=2 ||
       (defect && (defect->nr!=x.nr || defect->nc!=x.nc || checks!=n)))
        throw std::invalid_argument("invalid physical residual layout");
    auto sign=[](int q,int a) {
        const bool flip=(a==1||a==2)?q>=12:q%2;
        return flip?-1.:1.;
    };
    // Rotate the six source images by a direct, double-precision DFT.
    // The orbit index within each half is 2*k+e (rotation mode k, x
    // reflection e). The two halves are the even and odd z components.
    // No incident component is omitted, including for on-axis incidence.
    using OrbitRow=std::array<std::array<std::array<Z,4>,2>,24>;
    std::vector<OrbitRow> source(n);
    std::vector<std::array<Residual::Norm,2>> norms(checks);
    Z phase6[6][6];
    for(int k=0;k<6;k++)for(int r=0;r<6;r++) {
        const auto d=rotate(ex,k*r%6);
        phase6[k][r]={d.x,d.y};
    }
    #pragma omp parallel for schedule(static)
    for(int j=0;j<n;j++)
        for(int e=0;e<2;e++)for(int h=0;h<2;h++)for(int a=0;a<4;a++)
            for(int r=0;r<6;r++) {
                const int g=2*r+e;
                const Z u=sign(g,a)*Z(x(4*(j+n*g)+a,h));
                const Z v=sign(g+12,a)*Z(x(4*(j+n*(g+12))+a,h));
                for(int k=0;k<6;k++) {
                    const Z t=std::conj(phase6[k][r])/12.;
                    source[j][2*k+e][h][a]+=t*(u+v);
                    source[j][2*k+e+12][h][a]+=t*(u-v);
                }
            }

    #pragma omp parallel for schedule(dynamic)
    for(int test=0;test<checks;++test) {
        const int i=residual_site(test,n,checks);
        const auto& target=mesh.points[i];
        std::vector<Image> images;
        images.reserve(18);
        for(int r=0;r<6;r++) {
            images.emplace_back(target,mesh.patches[0],r,1);
            for(int z:{1,-1})images.emplace_back(target,mesh.patches[1],r,z);
        }
        for(auto& image:images)image.correct(mesh.patches[image.kind],m,reach,margin);
        OrbitRow y{},modes{};
        for(int j=0;j<n;j++)for(int f=0;f<2;f++) {
            const auto& p=mesh.points[j];
            const int sx=f?-1:1;
            Z w[2][6][12];
            for(int z=0;z<2;z++) {
                const int sz=z?-1:1;
                Samples v;
                v.evaluate(images,p,mesh.source_id(j,sx,sz),sx,sz,m);
                v.transform<0>(w[z][0],nullptr);
                v.transform<1>(w[z][1],w[z][5]);
                v.transform<2>(w[z][2],w[z][4]);
                v.transform<3>(w[z][3],nullptr);
            }
            // In q*g a preceding reflection reverses the source rotation.
            // Thus both signs of k are required even for real materials.
            for(int k=0;k<6;k++)for(int parity=0;parity<2;parity++) {
                const double eta=parity?-1.:1.;
                for(int u=0;u<2;u++)for(int b=0;b<2;b++) {
                    const int t=2*u+b;
                    const double sj=sign(f,b),sk=sign(f,b+2);
                    const double d=b && !p.cap?-eta:eta;
                    const Z jj=-sj*(w[0][k][t]+d*w[1][k][t]);
                    const Z kk=-sk*(w[0][k][4+t]-d*w[1][k][4+t]);
                    const Z jk=Z(0.,-sk)*(w[0][k][8+t]-d*w[1][k][8+t]);
                    const Z kj=Z(0.,sj)*(w[0][k][8+t]+d*w[1][k][8+t]);
                    for(int e=0;e<2;e++) {
                        const int q=2*(e?(6-k)%6:k)+e+12*parity;
                        for(int h=0;h<2;h++) {
                            const auto& a=source[j][q^f][h];
                            modes[q][h][u]+=jj*a[b]+jk*a[b+2];
                            modes[q][h][u+2]+=kj*a[b]+kk*a[b+2];
                        }
                    }
                }
            }
        }
        // The inverse transform is performed before forming the norm.
        // This checks the actual fields at all 24 sites of the orbit.
        for(int g=0;g<12;g++)for(int h=0;h<2;h++)for(int a=0;a<4;a++)
            for(int k=0;k<6;k++) {
                const int q=2*k+g%2;
                const Z t=phase6[k][g/2];
                y[g][h][a]+=t*(modes[q][h][a]+modes[q+12][h][a]);
                y[g+12][h][a]+=t*(modes[q][h][a]-modes[q+12][h][a]);
            }
        for(int q=0;q<24;q++)for(int h=0;h<2;h++) {
            const auto& p=probe.cloud[i+n*q];
            const auto& ray=probe.rays[h];
            const auto magnetic=ray.d.cross(ray.e);
            const auto tangent=p.b*(q>=12?-1.:1.);
            const double b[4]={-tangent.dot(magnetic),p.a.dot(magnetic),
                               tangent.dot(ray.e),-p.a.dot(ray.e)};
            const Z phase=std::polar(1.,ray.d.dot(p.r));
            auto& norm=norms[test][h];
            for(int a=0;a<4;a++) {
                const double jump=a<2?1.:.5*(1.+m*m);
                const Z rhs=phase*b[a];
                const Z row=sign(q,a)*y[q][h][a]+jump*Z(x(4*(i+n*q)+a,h));
                if(defect)(*defect)(4*(i+n*q)+a,h)=rhs-row;
                norm.error+=std::norm(row-rhs);
                norm.rhs+=std::norm(rhs);
            }
        }
    }
    double rel[2];
    for(int h=0;h<2;h++) {
        Residual::Norm sum;
        for(const auto& item:norms) {sum.rhs+=item[h].rhs;sum.error+=item[h].error;}
        if(!(sum.rhs>0 && std::isfinite(sum.error) && std::isfinite(sum.rhs)))
            throw std::runtime_error("invalid physical reference rows");
        rel[h]=std::sqrt(sum.error/sum.rhs);
    }
    const double peak=std::max(rel[0],rel[1]);
    if(path.empty())return peak;
    std::ofstream out(path+"/residual.json");
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out<<std::setprecision(16)<<"{\n  \"sites\": "<<checks<<", \"total_sites\": "<<n
       <<", \"physical_sites\": "<<checks*24<<", \"codes\": 2,\n"
       <<"  \"systems\": [{\"basis\": \"physical\", \"plane_columns\": 2, \"relative\": ["
       <<rel[0]<<", "<<rel[1]<<"]}],\n  \"max_relative\": "<<peak<<"\n}\n";
    return peak;
}
} // namespace prism
