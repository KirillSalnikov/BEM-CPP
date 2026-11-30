"""Reproduce the selected guard stencil from the prepared ref7 planar geometry and native symmetry maps."""
import os,subprocess,sys
from pathlib import Path
from edge import assets,here,prev
from surface import work
tree=Path(sys.argv[1]).resolve();binary=Path(sys.argv[2]).resolve()
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='16',OMP_PROC_BIND='spread',OMP_PLACES='cores')
assets.mkdir(parents=True,exist_ok=True)
def run(*cmd,stdout=None):subprocess.run(cmd,env=env,stdout=stdout,check=True)
def py(file,*args):run(sys.executable,here/file,*args)
for filename,output in ((here/'cross_counts.cpp','cross_counts'),(prev/'schedule.cpp','schedule')):
    run('g++','-O3','-std=c++17','-march=native','-fopenmp',filename,'-o',assets/output)
py('edge.py',tree,'40','48','geometry')
run(assets/'cross_counts',tree,work,assets/'w40d48','40','48')
py('select_mask.py')
py('guard.py','24','22')
py('edge.py',tree,'24','22','guard')
dest=assets/'w24d22guard'
with (dest/'schedule.json').open('w') as f:run(assets/'schedule',tree,work,'7',dest,'22','24',stdout=f)
py('verify.py','w24d22guard',binary,'both')
py('combined.py',tree,binary,'24','22','guard')
