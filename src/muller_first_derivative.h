#pragma once
#include "muller_nodal.h"
#include <stdexcept>

// Experimental source integration by parts on a closed, planar BDM1 mesh.
// The surface-divergence trace is elementwise constant; conormal edge terms
// cancel only after the globally conforming source current is assembled.
// No claim of equality between two finite quadrature rules is implied.
inline std::array<double,6> muller_bdm_element_divergence(const MullerP2Mesh& mesh,size_t e) {
    if(mesh.basis_kind!=MullerBasisKind::HDivBdm1)
        throw std::invalid_argument("first derivative action requires BDM1");
    std::array<double,6> result;
        const auto f0=evaluate_muller_frame(mesh,e,0,0);
        const auto f1=evaluate_muller_frame(mesh,e,1,0);
        const auto f2=evaluate_muller_frame(mesh,e,0,1);
        const auto b0=evaluate_muller_basis(mesh,e,f0);
        const auto b1=evaluate_muller_basis(mesh,e,f1);
        const auto b2=evaluate_muller_basis(mesh,e,f2);
        const Vec3 a=f1.position-f0.position,b=f2.position-f0.position;
        const double jac=a.cross(b).norm();
        const Vec3 gxi=b.cross(f0.normal)*(1/jac),geta=f0.normal.cross(a)*(1/jac);
        const auto middle=evaluate_muller_frame(mesh,e,1./3,1./3);
        if((middle.normal-f0.normal).norm()>1e-12 || std::abs(middle.jacobian/jac-1)>1e-12)
            throw std::invalid_argument("first derivative action requires flat triangles");
        for(int j=0;j<6;++j) {
            if(b0.dofs[j]!=b1.dofs[j] || b0.dofs[j]!=b2.dofs[j])
                throw std::runtime_error("BDM local ordering changed");
            result[j]=(b1.values[j]-b0.values[j]).dot(gxi)
                         +(b2.values[j]-b0.values[j]).dot(geta);
        }
    return result;
}

inline std::vector<std::array<double,6>> muller_bdm_divergences(const MullerP2Mesh& mesh) {
    std::vector<std::array<double,6>> result(mesh.elements.size());
    for(size_t e=0;e<mesh.elements.size();++e)result[e]=muller_bdm_element_divergence(mesh,e);
    return result;
}

struct MullerFirstDerivativeKernel {
    using C=std::complex<double>;
    C weighted_potential;
    std::array<C,3> gradient_difference;
    MullerFirstDerivativeKernel(C ke,C ki,const Vec3& r) {
        const double d=r.norm();
        if(d<=0)throw std::invalid_argument("singular first derivative sample");
        const C i(0,1);
        weighted_potential=(ke*ke*std::exp(i*ke*d)-ki*ki*std::exp(i*ki*d))/(4*std::acos(-1.)*d);
        gradient_difference=muller_composite_gradient(1.,1.,ke,ki,r);
    }
    C apply(const Vec3& rotated_test,const Vec3& source,double source_divergence)const {
        return weighted_potential*rotated_test.dot(source)
            +source_divergence*(rotated_test.x*gradient_difference[0]
                +rotated_test.y*gradient_difference[1]+rotated_test.z*gradient_difference[2]);
    }
};
