"""Prepare the two reusable datasets for the native compact strict checker."""
import argparse,os,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;bench=here.parent;radial=bench/'ka80_near_radial_20261130'
def main(a):
    for path in [a.tensors,a.dictionary]:path.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',BEM_RADIAL_ASSETS=str(a.tensors),
             BEM_PLANAR_WORK=str(a.planar),BEM_PHASE_WORK=str(a.phase))
    def run(*args):subprocess.run(args,env=env,check=True)
    flags=['g++','-O3','-std=c++17','-march=native']
    run(sys.executable,radial/'tensors.py')
    run(*flags,radial/'split.cpp','-o',a.tensors/'split')
    run(a.tensors/'split',a.phase,a.planar/'triangle_cells',a.tensors)
    run(sys.executable,radial/'build_lookup.py',a.tensors/'lookup_mapped')
    run(*flags,here/'dictionary.cpp','-o',a.dictionary/'pack')
    run(a.dictionary/'pack',bench/'muller_ka80_week_20261116/native_ka80/near_values.bin',a.dictionary/'correction')
    run(*flags,'-fcx-limited-range','-fopenmp','-shared','-fPIC',here/'compact.cpp','-o',a.dictionary/'compact.so')
    run(sys.executable,here/'check.py',a.dictionary,a.far)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for f in ('tensors','dictionary','planar','phase','far'):p.add_argument(f,type=lambda s:Path(s).resolve())
    main(p.parse_args())
