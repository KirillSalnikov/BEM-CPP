"""Exact planar part of the native ref7 regular near field, using a finite FFT."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.fft import fftn, ifftn, next_fast_len
from scipy.signal import fftconvolve

here = Path(__file__).resolve().parent
bench = here.parent
sys.path.insert(0,str(bench.parent/'scripts'))
from closed_galerkin_fft import Geometry
from galerkin_cross_fft import derivatives

geo = bench/'ref7_memory_20261109/geometry_ref7'
native = bench/'muller_ka80_week_20261116/native_ka80'
work = Path(os.environ.get('BEM_PLANAR_WORK','/tmp/bem80-planar-1130'))
ka, ri = 80., 1.3116


def geometry():
    fixture = json.loads((bench/'galerkin_cross_fft_20261108/fixture.json').read_text())
    return Geometry(geo,fixture)


def mask_for(face,w):
    axes = np.stack((face.transverse,face.common))
    # Any two points in these translated unit cells are separated by at
    # most abs(cell displacement) + sum(abs(cell axes)) on each Cartesian axis.
    span = np.sum(abs(axes),axis=0)
    limit = int(np.ceil(3*w*np.sqrt(3)/np.linalg.svd(axes,compute_uv=False).min()))+1
    shifts = np.stack(np.meshgrid(np.arange(-limit,limit+1),np.arange(-limit,limit+1),
                                  indexing='ij'),axis=-1)
    allowed = (abs(shifts@axes)+span < 3*w - 1.e-11).all(axis=-1)
    offsets = shifts[allowed]
    return offsets,limit,allowed


def kernel(geometry,face,offsets):
    # For tangential currents and tests on a common plane both projected
    # gradient/curl blocks vanish. The Hessian block supplies both diagonals.
    axes = np.stack((face.transverse,face.common))
    q=[]; trial=[]; test=[]
    for p in face.patterns:
        data = geometry.fixture['patterns'][p]
        q.append(np.asarray(data['points'])@axes)
        basis = np.asarray(data['weighted_basis'])@axes
        trial.append(basis.transpose(0,2,1).reshape(21,6))
        test.append(np.cross(basis,face.normal).transpose(0,2,1).reshape(21,6))
    ch=len(q)*6
    blocks=np.empty((len(offsets),ch,ch),complex)
    for start in range(0,len(offsets),64):
        sl=slice(start,start+64)
        disp=(offsets[sl]@axes)[:,None,None,:]
        for i in range(len(q)):
            for j in range(len(q)):
                r=disp+q[i][:,None]-q[j][None,:]
                g,_,h=derivatives(r,ka)
                gi,_,hi=derivatives(r,ka*ri)
                value=h-hi+(ka**2*g-(ka*ri)**2*gi)[...,None,None]*np.eye(3)
                value=value.transpose(0,1,3,2,4).reshape(len(r),21,21)
                blocks[sl,6*i:6*i+6,6*j:6*j+6]=1j/ka*(test[i].T@value@trial[j])
    return blocks


def symbol(face,offsets,blocks):
    pad=np.max(abs(offsets),axis=0)
    shape=tuple(next_fast_len(int(a+b)) for a,b in zip((face.nx,face.ny),pad))
    # Build in output-channel strips to bound peak preparation memory.
    ch=blocks.shape[1]
    out=np.empty((*shape,ch,ch),complex)
    for j in range(ch):
        a=np.zeros((*shape,ch),complex)
        a[offsets[:,0]%shape[0],offsets[:,1]%shape[1]]=blocks[:,j,:]
        out[:,:,j]=fftn(a,axes=(0,1),workers=2)
    return out


def action(spectrum,layout,x,y,orientation=1):
    f=layout['face']
    ch=6*len(f.patterns)
    inp=np.zeros(np.prod(layout['shape']),complex)
    inp[layout['local']]=layout['signs']*x[layout['global_']]
    inp=inp.reshape(2,f.nx,ch,f.ny).transpose(1,3,2,0)
    data=fftn(inp,axes=(0,1),s=spectrum.shape[:2],workers=4)
    data=np.einsum('xyoi,xyic->xyoc',spectrum,data,optimize=False)
    result=ifftn(data,axes=(0,1),workers=4)[:f.nx,:f.ny]
    result[:,:,:,1]*=-1
    values=result.transpose(3,0,2,1).reshape(-1)[layout['local']]*layout['signs']
    np.add.at(y,layout['global_'],values if orientation==1 else -values)


def count_pairs(occupancy, offsets):
    shape=occupancy.shape
    corr=fftconvolve(occupancy,occupancy[::-1,::-1],mode='full')
    counts=corr[offsets[:,0]+shape[0]-1,offsets[:,1]+shape[1]-1]
    if np.max(abs(counts-np.rint(counts)))>1.e-5:
        raise ArithmeticError('nonintegral population correlation')
    return int(np.sum(np.rint(counts))*49-7*occupancy.sum())


def main(signed=False):
    prefix="signed_" if signed else ""
    start=time.monotonic()
    work.mkdir(exist_ok=True)
    g=geometry()
    pts=g.points.reshape(-1,3)
    w=float(np.ptp(pts,axis=0).max()*1.001/64)
    vectors=[np.memmap(native/(p+'.bin'),complex,'r') for p in ('random','smooth')]
    outputs=[np.zeros(g.N,complex) for x in vectors]
    tri_meta=np.full((len(g.vertices),3),-1,np.int32)
    records=[]
    for i,indices in enumerate(g.faces):
        u,_,c=g.axes(i,i)
        layout=g.layout(i,u,c); face=layout['face']; pat=len(face.patterns)
        offsets,limit,mask=mask_for(face,w)
        if signed:
            limit=int(np.fromfile(work/'signed_limits',np.int32)[i])
            mask=np.fromfile(work/f'signed_mask{i}',np.uint8).reshape((2*limit+1,)*2)
            offsets=np.argwhere(mask)-limit
        local=layout['local'].reshape(-1,2,6)[:,0,0]
        cells=np.column_stack((local//(face.ny*pat*6),local%face.ny))
        tri_meta[indices]=np.column_stack((np.full(len(indices),i),cells))
        occupancy=np.zeros((face.nx,face.ny),np.int32)
        np.add.at(occupancy,tuple(cells.T),1)
        if not signed:mask.astype(np.uint8).tofile(work/f'mask{i}')
        pairs=count_pairs(occupancy,offsets)
        begin=time.monotonic()
        spectrum=symbol(face,offsets,kernel(g,face,offsets))
        prep=time.monotonic()-begin
        elapsed=[]
        for x,y in zip(vectors,outputs):
            t=time.monotonic();action(spectrum,layout,x,y);elapsed.append(time.monotonic()-t)
        rec=dict(face=i,nx=face.nx,ny=face.ny,channels=6*pat,near_pairs=pairs,
                 offsets=len(offsets),limit=limit,preparation_s=prep,application_s=elapsed,
                 symbol_bytes=spectrum.nbytes)
        print(rec,flush=True);records.append(rec)
        del spectrum
    if tri_meta.min()<0:raise ArithmeticError('triangle missed')
    tri_meta.tofile(work/'triangle_cells')
    if not signed:np.array([r['limit'] for r in records],np.int32).tofile(work/'limits')
    for p,y in zip(('random','smooth'),outputs):y.tofile(work/(prefix+p+'.planar'))
    total=json.loads((bench/'ka80_two_transforms_20261130/core.json').read_text())['native_near_pairs']
    pairs=sum(r['near_pairs'] for r in records)
    result=dict(ka=ka,ref=7,box_width=w,faces=records,planar_near_pairs=pairs,
                all_near_pairs=total,stencil_pairs_over_native=pairs/total,
                symbols_total_bytes=sum(r['symbol_bytes'] for r in records),
                cpu_application_s=np.sum([r['application_s'] for r in records],axis=0).tolist(),
                all_experiment_wall_s=time.monotonic()-start)
    (here/(prefix+'surface.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main('--signed' in sys.argv)
