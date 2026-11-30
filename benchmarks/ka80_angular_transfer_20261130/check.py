"""Matched full-size native tree level transfers, with random directional spectra."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from native import NativeTransfer,here
from hierarchy import Tree

def norm_error(actual,expected):
    sq=total=0.
    for start in range(0,len(actual),64):
        block=slice(start,start+64)
        a=actual[block]-expected[block]
        sq+=float(np.vdot(a,a).real)
        v=expected[block]
        total+=float(np.vdot(v,v).real)
    return float(np.sqrt(sq/total))

def run(args):
    rows=[]
    for medium in ('ext','int'):
        tree=Tree(args.tree,medium)
        if not tree.fast_link:raise RuntimeError('baseline requires half-grid transfer')
        fast=NativeTransfer(tree,args.library,args.threads)
        for dep in (6,5,4):
            fine=tree.levels[dep];large=tree.levels[dep-1]
            for down in (False,True):
                initial,dest=(large,fine) if down else (fine,large)
                rng=np.random.default_rng(430+dep)
                def shape(level):return (len(level[3]),6,len(level[1]))
                values=np.empty(shape(initial),np.complex128)
                for s in range(0,len(values),64):
                    block=values[s:s+64].view(float)
                    rng.standard_normal(block.shape,out=block)
                times={'original':[],'candidate':[]};ref=None;error=0
                for step in ('original','candidate','candidate','original'):
                    result=np.zeros(shape(dest),np.complex128)
                    child,parent=(result,values) if down else (values,result)
                    fn=tree.transfer if step=='original' else fast
                    start=time.monotonic();fn(dep,child,parent,down);times[step].append(time.monotonic()-start)
                    if ref is None:ref=result
                    elif step=='candidate':
                        error=max(error,norm_error(result,ref))
                        if not error<1.e-12:raise ArithmeticError((medium,dep,down,error))
                    del child,parent,result
                row=dict(medium=medium,level=dep,down=down,times=times,error=error)
                print(row,flush=True);rows.append(row)
                args.output.write_text(json.dumps(rows,indent=2)+'\n')
                del ref,values
                gc.collect()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tree',type=Path);p.add_argument('library',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--threads',type=int,default=16)
    run(p.parse_args())
