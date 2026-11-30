"""Whole-vector agreement and same-kernel CPU timing against every native near pair."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from surface import geo,work,native,here

def project(path,order):
    dofs=np.memmap(geo/'dofs.bin',np.int32,'r').reshape(-1,6)
    nt=len(dofs)
    normals=np.memmap(geo/'normals.bin',float,'r').reshape(nt,3)
    basis=np.memmap(geo/'basis.bin',float,'r').reshape(nt,7,6,3)
    fields=np.memmap(path,complex,'r').reshape(-1,2,6)
    inverse=np.empty_like(order);inverse[order]=np.arange(len(order),dtype=np.int32)
    y=np.zeros((2,int(dofs.max())+1),complex)
    for j in range(0,nt,4096):
        ix=slice(j,min(j+4096,nt))
        f=fields[inverse.reshape(-1,7)[ix]]
        v=basis[ix];h=normals[ix,None,None,:]
        a=np.cross(v,h)
        curl=np.stack([v[:,:,:,u]*h[:,:,:,z]-h[:,:,:,u]*v[:,:,:,z] for u,z in ((0,1),(0,2),(1,2))],axis=-1)
        def product(test,source):return np.einsum('sqba,sqa->sb',test,source,optimize=False)
        np.add.at(y[0],dofs[ix],1j/80*product(a,f[:,:,0,3:])+product(curl,f[:,:,1,:3]))
        np.add.at(y[1],dofs[ix],product(curl,f[:,:,0,:3])-1j/80*product(a,f[:,:,1,3:]))
    return y.ravel()

def main(binary,tree,kind="smooth",candidate_binary=None):
    if kind not in ("random","smooth"):raise ValueError(kind)
    candidate_binary=candidate_binary or binary
    dest=work/'baseline';dest.mkdir(exist_ok=True)
    order=np.fromfile(work/'range_order',np.int32)
    leaf=np.fromfile(tree/'leaf',np.int32)[order]
    if np.any(np.diff(leaf)<0):raise ValueError('unexpected source order')
    tgt=np.r_[0,np.flatnonzero(np.diff(leaf))+1,len(leaf)].astype(np.int32)
    tgt.tofile(dest/'range_targets');order.tofile(dest/'range_order')
    ptr=np.fromfile(tree/'ptr',np.int32);col=np.fromfile(tree/'col',np.int32)
    runs=[];off=[0];pairs=0
    for row,(lo,hi) in enumerate(zip(ptr,ptr[1:])):
        start=-1;stop=-1;count=0
        for src in np.sort(col[lo:hi]):
            a,b=tgt[src:src+2];count+=int(b-a)
            if a!=stop:
                if stop>=0:runs.append((start,stop-start))
                start=a
            stop=b
        runs.append((start,stop-start));off.append(len(runs))
        pairs+=count*int(tgt[row+1]-tgt[row])
    np.array(runs,np.int32).tofile(dest/'ranges')
    np.array(off,np.int64).tofile(dest/'range_ptr')
    expected=json.loads((here/'signed.json').read_text())
    if pairs-len(order)!=expected['total_native_pairs']:raise ArithmeticError(pairs)
    def run(exe,folder,fields):
        return float(subprocess.check_output([exe,geo,folder,native/(kind+'.bin'),
                  work/'range_order',fields,'cpu'],text=True))
    begin=time.monotonic()
    ref_path=dest/('all.fields' if kind=='smooth' else kind+'.fields')
    sec=run(binary,dest,ref_path)
    wall=time.monotonic()-begin
    t=time.monotonic();truth=project(ref_path,order);original_project=time.monotonic()-t
    # Explicitly recompute the candidate using the same vector and binary.
    t=time.monotonic();s=run(candidate_binary,work,work/'comparison.fields');swall=time.monotonic()-t
    t=time.monotonic()
    candidate=project(work/'comparison.fields',order)+np.memmap(work/('signed_'+kind+'.planar'),complex,'r')
    projection=time.monotonic()-t
    fft=json.loads((here/'signed_surface.json').read_text())['cpu_application_s'][int(kind=='smooth')]
    rel=float(np.linalg.norm(candidate-truth)/np.linalg.norm(truth))
    peak=float(np.max(abs(candidate-truth))/np.sqrt(np.mean(abs(truth)**2)))
    rec=dict(ka=80,ref=7,current=kind,direct_binary=binary.name,candidate_binary=candidate_binary.name,equations=len(truth),near_relative_l2=rel,
             max_abs_over_full_rms=peak,native_direct_s=sec,native_projection_s=original_project,
             native_process_s=wall,split_direct_s=s,split_process_s=swall,split_projection_s=projection,
             split_planar_fft_s=fft,serial_native_s=sec+original_project,
             serial_candidate_s=s+projection+fft,measured_cpu_near_speedup=(sec+original_project)/(s+projection+fft))
    if not np.isfinite(rel) or rel>1e-11:raise ArithmeticError(rec)
    print(rec,flush=True);(here/('whole_comparison.json' if kind=='smooth' else 'whole_'+kind+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),*([sys.argv[3],Path(sys.argv[4])] if len(sys.argv)>3 else []))
