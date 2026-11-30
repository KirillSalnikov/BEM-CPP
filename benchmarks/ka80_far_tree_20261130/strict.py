"""Elapsed time and full-vector validation of a persistent all-CPU Muller checker."""
import argparse,ctypes as ct,json,os,time
import numpy as np
from pathlib import Path
from action import Far,layouts,vector,here,geo,native,sparse
import sys
sys.path.insert(0,str(here.parent/'ka80_target_phase_20261130'))
from combined_phase import PhaseNear
from threadpoolctl import threadpool_limits


class Strict:
    def __init__(self,tree,leaf_tree,binary):
        self.binary=binary
        self.near=PhaseNear(leaf_tree)
        _,_,_,layouts_=layouts(leaf_tree)
        self.far=[Far(tree,layouts_,m,64) for m in ('ext','int')]
        self.lib=self.far[0].tree.lib
        self.lib.charges.argtypes=[ct.c_int]*2+[ct.c_void_p]*4
        self.lib.project_medium.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
        self.lib.charges.restype=self.lib.project_medium.restype=None
        def mmap(p,dtype):return np.memmap(p,dtype,'r')
        self.dofs=mmap(geo/'dofs.bin',np.int32).reshape(-1,6);self.n=int(self.dofs.max())+1
        self.basis=mmap(geo/'basis.bin',float);self.normals=mmap(geo/'normals.bin',float)
        self.ptr=mmap(native/'near_rows.bin',np.int32);self.col=mmap(native/'near_cols.bin',np.int32)
        self.compact=None
        if os.environ.get('BEM_STRICT_CORRECTION_DICT'):
            base=Path(os.environ['BEM_STRICT_CORRECTION_DICT'])
            self.compact=ct.CDLL(str(base/'compact.so')).compressed_correction
            self.compact.argtypes=[ct.c_int]+[ct.c_void_p]*6
            self.compact.restype=None
            self.ids=mmap(base/'correction.ids',np.uint16);self.coeff=mmap(base/'correction.values',complex)
            if len(self.ids)!=len(self.col) or len(self.coeff)%3 or int(self.ids.max())>=len(self.coeff)//3:
                raise ValueError('incompatible correction dictionary')
        else:self.coeff=mmap(native/'near_values.bin',complex)
        row=mmap(geo/'mass_rows.bin',np.int32);col=mmap(geo/'mass_cols.bin',np.int32)
        self.mass=sparse.coo_matrix((mmap(geo/'mass_values.bin',float),(row,col)),shape=(self.n,self.n)).tocsr()

    def apply(self,path):
        start=time.monotonic();x=np.memmap(path,complex,'r')
        if x.size!=2*self.n:raise ValueError('current dimensions')
        record={}
        with threadpool_limits(limits=1,user_api="blas"):
            y,record['near']=self.near.apply(self.binary,path)
        t=time.monotonic()
        q=np.empty((len(self.dofs)*7,6),complex)
        self.lib.charges(len(self.dofs),self.n,*map(vector,(self.dofs,self.basis,x,q)))
        record['charges_s']=time.monotonic()-t
        for i,op in enumerate(self.far):
            t=time.monotonic();field,stages=op.apply(q)
            stages['far_wall']=time.monotonic()-t;t=time.monotonic()
            self.lib.project_medium(len(self.dofs),self.n,i,*map(vector,(self.dofs,self.basis,self.normals,field,y)))
            stages['projection']=time.monotonic()-t;record[('ext','int')[i]]=stages;del field
        t=time.monotonic()
        local=np.empty_like(y)
        if self.compact:
            self.compact(self.n,*map(vector,(self.ptr,self.col,self.ids,self.coeff,x,local)))
        else:self.lib.correction(self.n,1.3116,*map(vector,(self.ptr,self.col,self.coeff,x,local)))
        local[:self.n]+=.5*(1+1.3116**2)*(self.mass@x[self.n:])
        local[self.n:]+=self.mass@x[:self.n]
        y+=local
        record.update(mass_and_correction_s=time.monotonic()-t,wall_s=time.monotonic()-start)
        return y,record


def main(args):
    start=time.monotonic()
    op=Strict(args.tree,args.native_tree,args.binary)
    report=dict(setup_s=time.monotonic()-start,omp=os.getenv('OMP_NUM_THREADS'),blas=os.getenv('OPENBLAS_NUM_THREADS'),runs=[])
    for name in args.currents:
        y,row=op.apply(native/(name+'.bin'))
        ref=np.memmap(native/('current_depth6_'+name+'.bin'),complex,'r')
        err=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
        row.update(current=name,equations=len(y),relative=err)
        print(name,row,flush=True);report['runs'].append(row)
        (here/(args.report+'.json')).write_text(json.dumps(report,indent=2)+'\n')
        if not err<1e-10:raise ArithmeticError(err)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('tree','native_tree','binary'):p.add_argument(name,type=Path)
    p.add_argument('--report',default='strict');p.add_argument('--currents',nargs='+',choices=['smooth','random'],default=['random','smooth'])
    main(p.parse_args())
