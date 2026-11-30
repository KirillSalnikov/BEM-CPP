"""Compile the native AVX512 two-medium kernel with contiguous signed source runs."""
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
src=here.parents[1]/'src'
text=(src/'muller_fmm_cpu_avx512.h').read_text()
body=text[text.index('inline void near_field_two_media('):text.index('} // namespace avx512')]
def change(old,new):
    global body
    if body.count(old)!=1:raise RuntimeError(old)
    body=body.replace(old,new)
change('near_field_two_media(', 'range_two_media(')
change('const std::vector<int>& ids,','const Run* first,const Run* end,')
change('for(size_t s=0;s<ids.size();s+=8) {','''for(auto run=first;run!=end;++run){
        const size_t begin=run->first,limit=begin+std::abs(run->signed_count);
        const __m512d sign=constant(run->signed_count>0?1.:-1.);
        for(size_t s=begin;s<limit;s+=8){''')
change('ids.size()-s','limit-s')
change('const __m256i indices=_mm256_maskz_loadu_epi32(tail,ids.data()+s);','')
change('_mm512_mask_i32gather_pd(zero,tail,indices,source[c].data(),8)','_mm512_maskz_loadu_pd(tail,source[c].data()+s)')
change('constant(INV4PI),ir','_mm512_mul_pd(constant(INV4PI),sign),ir')
change('    for(int c=0;c<12;++c)result[c]', '    }\n    for(int c=0;c<12;++c)result[c]')
if '--anchor' in sys.argv:
    change('    Complex sums[12];', '    static const WaveAnchors anchors;\n    Complex sums[12];')
    change('        Complex gradients[2],aa[2],bb[2];', """        const __m512d masked_radius=_mm512_maskz_mov_pd(active,r);
        const __m512d rounded=_mm512_roundscale_pd(_mm512_mul_pd(masked_radius,constant(WaveAnchors::density)),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        const __mmask8 valid=_mm512_cmp_pd_mask(rounded,constant(WaveAnchors::size),_CMP_LT_OQ);
        const __m256i anchor_index=_mm512_cvtpd_epi32(_mm512_maskz_mov_pd(valid,rounded));
        const __m512d delta=_mm512_sub_pd(masked_radius,_mm512_mul_pd(rounded,constant(1./WaveAnchors::density)));
        Complex gradients[2],aa[2],bb[2];""")
    change('const Complex green(_mm512_mul_pd(scale,_ZGVeN8v_cos(arg)),_mm512_mul_pd(scale,_ZGVeN8v_sin(arg)));',
           """__m512d sn,cs;
            if(valid==255 && ke==std::complex<double>(80.) && ki==std::complex<double>(80.*1.3116))
                short_sincos(anchors,medium,anchor_index,_mm512_mul_pd(kr,delta),sn,cs);
            else {sn=_ZGVeN8v_sin(arg);cs=_ZGVeN8v_cos(arg);}
            const Complex green(_mm512_mul_pd(scale,cs),_mm512_mul_pd(scale,sn));""")
    body='#include "radial_sincos.h"\n'+body
with tempfile.TemporaryDirectory() as temp:
    path=Path(temp)/'range_kernel.h'
    path.write_text('namespace bem_cpu { namespace avx512 {\n'+body+'}\n}\n')
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-fopenmp','-I'+str(src),'-I'+str(here),'-I'+temp,
                    here/'range_cpu.cpp','-lmvec','-o',sys.argv[1]],check=True)
