// Exercise a complete Arnoldi restart at the target dimension with a deterministic diagonal spectrum.
#include "streaming_sector_gmres.h"
#include <fstream>
#include <iomanip>
#include <iostream>
using bem_streaming::Complex;
int main(){
    const int n=4552704,restart=64;
    std::array<int,13> offsets;
    for(int s=0;s<=12;++s)offsets[s]=int(int64_t(s)*n/12);
    std::vector<Complex> rhs(n),x(n);
    std::vector<double> diagonal(n);
    for(int i=0;i<n;++i){rhs[i]=Complex(1.,.25);diagonal[i]=.001+(i%997)/997.;}
    const bem_streaming::Action mixed=[&](const Complex* a,Complex* y){
        for(int i=0;i<n;++i)y[i]=diagonal[i]*a[i];
    };
    size_t anon_kib=0;
    const bem_streaming::Action check=[&](const Complex* a,Complex* y){
        std::ifstream memory("/proc/self/smaps_rollup");
        std::string line;
        while(std::getline(memory,line)) if(line.compare(0,9,"Pss_Anon:")==0)
            anon_kib=std::stoull(line.substr(9));
        mixed(a,y);
    };
    auto result=bem_streaming::sector_gmres(mixed,check,rhs.data(),x.data(),offsets,restart,1e-13,restart,false,1);
    if(!anon_kib || result.iterations!=restart || result.strict_checks!=1)return 2;
    std::cout<<std::setprecision(17)<<"{\"equations\":"<<n<<",\"iterations\":"<<result.iterations
             <<",\"strict_checks\":"<<result.strict_checks<<",\"strict_anon_kib\":"<<anon_kib
             <<",\"peak_basis_bytes\":"<<result.basis_peak_bytes<<",\"residual\":"<<result.residual<<"}\n";
}
