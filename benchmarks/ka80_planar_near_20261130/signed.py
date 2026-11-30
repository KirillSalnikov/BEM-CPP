"""Choose the signed stencil minimizing the number of direct pairs for each planar offset."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy import sparse
from surface import geometry,bench,work,here

def main(executable,tree):
    g=geometry()
    pts=g.points.reshape(-1,3)
    w=np.ptp(pts,axis=0).max()*1.001/64
    for i in range(8):
        a,_,c=g.axes(i,i)
        axes=np.stack((a,c))
        span=abs(axes).sum(axis=0)
        # If two Gauss nodes are in neighboring native leaves (radius 3),
        # their coordinate separation is strictly below four box widths.
        limit=int(np.ceil(np.linalg.norm(4*w+span)/np.linalg.svd(axes,compute_uv=False).min()))+1
        shifts=np.stack(np.meshgrid(np.arange(-limit,limit+1),np.arange(-limit,limit+1),
                                    indexing='ij'),axis=-1)
        shifts=shifts[(abs(shifts@axes)<=4*w+span+1.e-11).all(axis=-1)]
        shifts.astype(np.int32).tofile(work/f'possible{i}')
    subprocess.run([executable,tree,work],check=True)
    counts=np.loadtxt(work/'offset_counts.csv',skiprows=1,dtype=np.int64,delimiter=',')
    total=json.loads((here/'surface.json').read_text())['all_near_pairs']
    stationary=[]; accepted=0; negative=0; same=0
    limits=[]
    for i,tri in enumerate(g.faces):
        sub=counts[counts[:,0]==i]
        _,du,dv,all_pairs,near=sub.T
        include=(2*near>all_pairs)
        stationary.append(np.sum(near))
        # Remove identical point pairs, zero by definition.
        n=7*len(tri)
        same+=int(near.sum())-n
        accepted+=int(near[include].sum())-n
        negative+=int((all_pairs-near)[include].sum())
        limit=int(np.max(abs(sub[include,1:3])))
        limits.append(limit)
        mask=np.zeros((2*limit+1,2*limit+1),np.uint8)
        mask[du[include]+limit,dv[include]+limit]=1
        if not np.array_equal(mask,mask[::-1,::-1]):raise ValueError('asymmetric')
        mask.tofile(work/f'signed_mask{i}')
    np.asarray(limits,np.int32).tofile(work/'signed_limits')
    # Independent count without 2D shifts, starting from actual native leaves.
    p,c,o=[np.fromfile(tree/name,np.int32) for name in ('ptr','col','leaf')]
    native_adj=sparse.csr_matrix((np.ones(len(c),np.int64),c,p),shape=(len(p)-1,len(p)-1))
    for i,tri in enumerate(g.faces):
        pop=np.bincount(o.reshape(-1,7)[tri].ravel(),minlength=len(p)-1)
        if int(pop@(native_adj@pop))!=stationary[i]:raise ArithmeticError('missed a native offset')
    report=dict(total_native_pairs=total,same_face_native_pairs=same,
                covered_native_pairs=accepted,negative_correction_pairs=negative,
                positive_correction_pairs=total-accepted,
                total_direct_remaining=total-accepted+negative,
                net_fraction_of_direct_pairs_saved=(accepted-negative)/total,
                same_face_fraction=same/total)
    print(report)
    (here/'signed.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
