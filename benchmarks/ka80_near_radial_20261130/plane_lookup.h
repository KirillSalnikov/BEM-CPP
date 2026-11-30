// The tensor is tabulated in an orthonormal frame of a single planar face.
inline void planar_remainder(const std::array<std::vector<double>,8>& source,const int* codes,
    const double* table,size_t rows,int base,const Run* first,const Run* end,
    const Vec3* axes,std::array<std::complex<double>,12>& result){
    using namespace bem_cpu::avx512;
    Complex sums[4];
    for(auto run=first;run!=end;++run){
        int limit=run->first+std::abs(run->signed_count);
        auto sign=constant(run->signed_count>0?1.:-1.);
        for(int s=run->first;s<limit;s+=8){
            auto tail=__mmask8((1u<<std::min(8,limit-s))-1);
            auto offsets=_mm256_add_epi32(_mm256_set1_epi32(base),_mm256_maskz_loadu_epi32(tail,codes+s));
            auto h=[&](int i){
                return _mm512_mul_pd(sign,_mm512_mask_i32gather_pd(constant(0),tail,offsets,table+i*rows,8));
            };
            const Complex uu(h(0),h(1)),uv(h(2),h(3)),vv(h(4),h(5));
            auto q=[&](int j){return _mm512_maskz_loadu_pd(tail,source[j].data()+s);};
            for(int j=0;j<2;++j){
                Complex u(q(4*j),q(4*j+1)),v(q(4*j+2),q(4*j+3));
                sums[2*j]+=uu*u+uv*v;sums[2*j+1]+=uv*u+vv*v;
            }
        }
    }
    using C=std::complex<double>;
    for(int j=0;j<2;++j){
        C u(_mm512_reduce_add_pd(sums[2*j].re),_mm512_reduce_add_pd(sums[2*j].im));
        C v(_mm512_reduce_add_pd(sums[2*j+1].re),_mm512_reduce_add_pd(sums[2*j+1].im));
        result[6*j+3]+=axes[0].x*u+axes[1].x*v;
        result[6*j+4]+=axes[0].y*u+axes[1].y*v;
        result[6*j+5]+=axes[0].z*u+axes[1].z*v;
    }
}
