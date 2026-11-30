// For the real ka=80 target, both media use the same equally spaced radius anchors.
// Evaluating sin/cos of the short displacement avoids four full range reductions.
struct WaveAnchors {
    static constexpr int size=512;
    static constexpr double density=2048.;
    alignas(64) double sn[2][size],cs[2][size];
    WaveAnchors(){
        for(int medium=0;medium<2;++medium)for(int j=0;j<size;++j){
            const double k=medium?80.*1.3116:80.;
            const double a=(j/density)*k;
            sn[medium][j]=std::sin(a);cs[medium][j]=std::cos(a);
        }
    }
};
inline void short_sincos(const WaveAnchors& t,int medium,__m256i index,__m512d a,__m512d& s,__m512d& c){
    const auto scalar=[](double x){return _mm512_set1_pd(x);};
    const __m512d square=_mm512_mul_pd(a,a);
    const __m512d sv=_mm512_fmadd_pd(square,_mm512_fmadd_pd(square,scalar(-1./5040),scalar(1./120)),scalar(-1./6));
    const __m512d cv=_mm512_fmadd_pd(square,_mm512_fmadd_pd(square,scalar(1./40320),scalar(-1./720)),scalar(1./24));
    const __m512d sd=_mm512_fmadd_pd(_mm512_mul_pd(a,square),sv,a);
    const __m512d cd=_mm512_fmadd_pd(square,_mm512_fmadd_pd(square,cv,scalar(-.5)),scalar(1.));
    const __m512d si=_mm512_i32gather_pd(index,t.sn[medium],8),ci=_mm512_i32gather_pd(index,t.cs[medium],8);
    s=_mm512_fmadd_pd(si,cd,_mm512_mul_pd(ci,sd));
    c=_mm512_fmsub_pd(ci,cd,_mm512_mul_pd(si,sd));
}
