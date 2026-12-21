#include "streaming_recycle_space.h"
#include <random>
#include <iostream>
using namespace bem_streaming;
int main() {
 std::mt19937 rng(160407);std::normal_distribution<double> gauss;
 const int n=8191;
 for(int k: {2,17,31,32,33,63,64}) {
  std::vector<Complex> v(k*n),x(n);
  auto at=[&](int j){return v.data()+j*n;};
  for(int j=0;j<k;j++){
   for(int i=0;i<n;++i)at(j)[i]={gauss(rng),gauss(rng)};
   std::vector<Complex> b(k);
   double len=orthogonalize_sector_columns(at,at(j),n,j,1,b.data());
   for(int i=0;i<n;++i)at(j)[i]/=len;
  }
  for(double eps: {1.,1e-4,1e-8}){
   for(int i=0;i<n;++i)x[i]=Complex(gauss(rng),gauss(rng))*eps+at(0)[i]+at(k-1)[i]*Complex(.45,-.5);
   auto y=x;std::vector<Complex> a(2*k,0);
   auto length=orthogonalize_sector_columns(at,y.data(),n,k,2,a.data());
   double worst=0;
   for(int j=0;j<k;j++){
    Complex c=0;
    for(int i=0;i<n;++i){c+=std::conj(at(j)[i])*y[i];x[i]-=a[2*j]*at(j)[i];}
    worst=std::max(worst,std::abs(c)/length);
   }
   double rec=0;
   for(int i=0;i<n;++i)rec+=std::norm(y[i]-x[i]);
   if(!(worst<5.e-13 && rec<1.e-24))return 2;
   std::cout<<k<<" "<<eps<<" "<<worst<<" "<<sqrt(rec)<<"\n";
  }
 }
}
