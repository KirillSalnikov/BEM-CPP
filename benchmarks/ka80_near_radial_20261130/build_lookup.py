"""Compile the native cross-face direct kernel and the same-face tensor lookup together."""
from pathlib import Path
import subprocess,tempfile,sys
here=Path(__file__).resolve().parent
old=here.parent/'ka80_planar_near_20261130';src=here.parents[1]/'src'
s=(old/'range_cpu.cpp').read_text().replace('#include "range_kernel.h"','#include "range_kernel.h"\n#include "plane_lookup.h"')
a=s.index('    const auto ptr=');b=s.index('    using C=',a)
s=s[:a]+'''    const char* selected=std::getenv("BEM_RADIAL_ASSETS");
    if(!selected)throw std::runtime_error("set BEM_RADIAL_ASSETS to the prepared stencil directory");
    std::string tables=selected;
    const auto ptr=read<int64_t>(tables+"/cross_ptr"),sp=read<int64_t>(tables+"/same_ptr");
    const auto runs=read<Run>(tables+"/cross_ranges"),sr=read<Run>(tables+"/same_ranges");
    const auto code=read<int>(tables+"/source_code"),target_code=read<int>(tables+"/target_code");
    const auto face=read<uint8_t>(tables+"/source_face");const auto axes=read<Vec3>(tables+"/axes");
    const auto sizes=read<std::array<int,3>>(tables+"/plane_sizes");
    std::array<std::vector<double>,8> hess;
    for(int i=0;i<8;++i){
        hess[i]=read<double>(tables+"/plane"+std::to_string(i));
        auto k=sizes.at(i);if(hess[i].size()!=size_t(6)*k[0]*k[0]*(2*k[1]+1)*(2*k[2]+1))throw std::runtime_error("invalid tensor shape");
    }
'''+s[b:]
s=s.replace('    std::vector<int> group(np);','    std::array<std::vector<double>,8> plane;for(auto& v:plane)v.resize(np);\n    std::vector<int> group(np);')
s=s.replace('        for(int c=0;c<6;++c){source','''        for(int j=0;j<2;++j)for(int a=0;a<2;++a){
            const auto v=axes[2*face[p]+a];C coeff=v.x*sums[3*j]+v.y*sums[3*j+1]+v.z*sums[3*j+2];
            plane[4*j+2*a][p]=coeff.real();plane[4*j+2*a+1][p]=coeff.imag();
        }
        for(int c=0;c<6;++c){source''')
s=s.replace('1.,1.,1.,ri*ri,fields[i]);','''1.,1.,1.,ri*ri,fields[i]);
        int f=face[tg[g]];
        planar_remainder(plane,code.data(),hess[f].data(),hess[f].size()/6,target_code[target],
            sr.data()+sp[g],sr.data()+sp[g+1],axes.data()+2*f,fields[i]);''')
s=s[:s.index('template<class T>std::vector<T> read(')]+'#include "read_map.h"\n'+s[s.index('int main('):]
s=s.replace('read<','mapped<').replace('std::array<std::vector<double>,8> hess','std::array<ReadMap<double>,8> hess')
generator=(old/'build_cpu.py').read_text()
generator=generator[:generator.index('with tempfile.TemporaryDirectory()')]
sys.argv.append('--anchor');ns=dict(__file__=str(old/'build_cpu.py'));exec(generator,ns)
with tempfile.TemporaryDirectory() as tmp:
    t=Path(tmp)
    (t/'range_kernel.h').write_text('namespace bem_cpu { namespace avx512 {\n'+ns['body']+'}\n}\n')
    (t/'lookup.cpp').write_text(s)
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-fopenmp','-I'+str(src),'-I'+str(old),'-I'+str(here),'-I'+tmp,
                    t/'lookup.cpp','-lmvec','-o',sys.argv[1]],check=True)
