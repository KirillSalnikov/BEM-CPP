"""Build CPU translations from the production octree, angular grids and native radial functions."""
import argparse,os,subprocess
from pathlib import Path

here=Path(__file__).resolve().parent
repo=here.parents[1]

def main(out,leaves):
    out.mkdir(parents=True,exist_ok=True)
    source=(repo/'src/fmm.cu').read_text()
    start=source.index('using cldouble =')
    end=source.index('// ============================================================',start)
    radial=source[start:end]
    if 'static cldouble spherical_hankel1_extended' not in radial:raise RuntimeError('native radial function unavailable')
    (out/'native_hankel.inc').write_text(radial)
    flags=['g++','-std=c++17','-march=native','-O3','-fopenmp']
    subprocess.run(flags+['-I',repo/'src','-I',out,here/'tree.cpp','-o',out/'export'],check=True)
    subprocess.run(flags+['-fcx-limited-range','-shared','-fPIC',here/'transfer.cpp','-o',out/'transfer.so'],check=True)
    subprocess.run([out/'export',here.parent/'ref7_memory_20261109/geometry_ref7/points.bin',leaves/'grid',out],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('leaves',type=Path)
    a=p.parse_args();main(a.out.resolve(),a.leaves.resolve())
