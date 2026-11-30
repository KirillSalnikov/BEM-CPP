"""Tabulate the tangent-plane Hessian on every translated target/source point displacement."""
from pathlib import Path
import json,os
import numpy as np
from scipy.spatial import cKDTree
from radii import dest,here,geometry,work

def main():
    g=geometry();meta=np.fromfile(work/'triangle_cells',np.int32).reshape(-1,3)
    tags=np.zeros(g.points.shape[:2],np.uint8);sizes=[];axes_all=[];report=[]
    counts=np.loadtxt(Path(os.environ.get('BEM_PHASE_WORK','/tmp/bem80-phase-1130'))/'phase_counts.csv',skiprows=1,delimiter=',',dtype=np.int64)
    for face,tris in enumerate(g.faces):
        u,_,v=g.axes(face,face);lat=np.stack((u,v))
        f=g.layout(face,u,v)['face'];coords=g.points[tris].reshape(-1,3)
        pattern=np.vstack([np.asarray(g.fixture['patterns'][p]['points'])@lat for p in f.patterns])
        cells=np.repeat(meta[tris,1:],7,axis=0)
        dist,tag=cKDTree(pattern).query(coords-f.origin-cells@lat)
        if dist.max()>1.e-10:raise ArithmeticError('unmatched local Gauss point')
        tags[tris]=tag.reshape(-1,7)
        base=np.array([np.median(coords[tag==j]-cells[tag==j]@lat,axis=0) for j in range(len(pattern))])
        # Refine rounded fixture axes with two distant examples of each coordinate.
        # Center by tag means to fit axes independently of the quadrature offsets.
        uc=cells.astype(float);pc=coords.copy()
        for j in range(len(pattern)):
            ix=tag==j;uc[ix]-=uc[ix].mean(0);pc[ix]-=pc[ix].mean(0)
        lat=np.linalg.lstsq(uc,pc,rcond=None)[0]
        base=np.array([np.median(coords[tag==j]-cells[tag==j]@lat,axis=0) for j in range(len(pattern))])
        err=np.linalg.norm(coords-(cells@lat+base[tag]),axis=1).max()
        if err>1.e-13:raise ArithmeticError(err)
        norm=f.normal;uu=lat[0]/np.linalg.norm(lat[0]);vv=np.cross(norm,uu);ax=np.stack((uu,vv));axes_all.append(ax)
        sub=counts[(counts[:,0]==face)&(counts[:,5]>0)]
        ku,kv=abs(sub[:,1:3]).max(0);nu,nv=2*ku+1,2*kv+1;p=len(pattern)
        sizes.append([p,ku,kv]);shape=(6,p,nu,nv,p)
        h=np.memmap(dest/f'plane{face}',float,'w+',shape=shape)
        grid=np.stack(np.meshgrid(np.arange(-ku,ku+1),np.arange(-kv,kv+1),indexing='ij'),axis=-1)@lat
        for t in range(p):
            delta=grid[:,:,None,:]+(base[t]-base)[None,None,:,:]
            r=np.linalg.norm(delta,axis=-1);active=r>1.e-12;ir=1/np.where(active,r,1)
            z=delta@ax.T
            aa=0.;bb=0.
            for k,sgn in [(80.,1.),(80.*1.3116,-1.)]:
                green=sgn*np.exp(1j*k*r)*ir/(4*np.pi)
                aa+=green*((3*ir*ir-k*k)-3j*k*ir)*ir*ir
                bb+=green*((k*k-ir*ir)+1j*k*ir)
            mat=(bb+aa*z[:,:,:,0]**2,aa*z[:,:,:,0]*z[:,:,:,1],bb+aa*z[:,:,:,1]**2)
            for j,y in enumerate(mat):
                h[2*j,t]=np.where(active,y.real,0);h[2*j+1,t]=np.where(active,y.imag,0)
        h.flush()
        record=dict(face=face,slots=p,ku=int(ku),kv=int(kv),bytes=h.nbytes,position_error=float(err))
        report.append(record);print(record,flush=True)
    np.array(sizes,np.int32).tofile(dest/'plane_sizes');tags.tofile(dest/'tags');np.array(axes_all).tofile(dest/'axes')
    (here/'tensors.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
