"""CPU measurement of translated low-rank P2M/L2P leaf phases on the complete physical grid."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import svd
from layout import layouts,directions,here
from surface import geo,native


def charge_vector(name):
    coef=np.memmap(native/(name+'.bin'),np.complex128,'r')
    dof=np.memmap(geo/'dofs.bin',np.int32,'r').reshape(-1,6)
    basis=np.memmap(geo/'basis.bin',float,'r').reshape(-1,7,6,3)
    q=np.empty((len(dof),7,3),complex)
    for i in range(0,len(dof),4096):
        ix=slice(i,i+4096)
        q[ix]=np.einsum('ij,iqjc->iqc',coef[dof[ix]],basis[ix])
    return q.reshape(-1,3)


def factor(f,k,d):
    r=f['relative']
    r0=(r.min(axis=0)+r.max(axis=0))*.5
    raw=np.exp(-1j*k*(d@(r-r0).T))
    u,s,v=svd(raw,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    rank=int(np.count_nonzero(s>s[0]*1.e-14))
    a=np.ascontiguousarray(u[:,:rank]*s[:rank])
    b=np.ascontiguousarray(v[:rank])
    error=float(abs(a@b-raw).max())
    shift=np.exp(-1j*k*(d@(f['shifts']+r0).T))
    bound=error+k*f['max_coordinate_error']
    if bound>5.e-12:raise ArithmeticError((bound,k,f['face']))
    return a,b,shift,dict(face=f['face'],rank=rank,slots=len(r),absolute_phase_bound=bound)


def apply(f,factors,charges,spectra,up,down):
    a,b,shift=factors
    s=f['slots'];o=f['owner'];idx=f['indices'];leaves=f['leaves']
    point_data=np.zeros((b.shape[1],len(leaves),3),complex)
    start=time.monotonic()
    point_data[s,o]=charges[idx]
    out=(a@(b@point_data.reshape(b.shape[1],-1))).reshape(len(a),len(leaves),3)
    up[leaves]+=out.transpose(1,0,2)*shift.T[:,:,None]
    up_time=time.monotonic()-start
    start=time.monotonic()
    incoming=spectra[leaves].transpose(1,0,2)*shift.conj()[:,:,None]
    field=(b.conj().T@(a.conj().T@incoming.reshape(len(a),-1))).reshape(b.shape[1],len(leaves),6)
    down[idx]=field[s,o]
    return up_time,time.monotonic()-start


def validate(xyz,leaf,centers,k,d,charges,incoming,up,down):
    # Sum all current contributions on each chosen leaf, including its multiple faces.
    occupied=np.unique(leaf)
    take=occupied[np.unique(np.linspace(0,len(occupied)-1,48).astype(int))]
    errors=[[],[]];norms=[[],[]];start=time.monotonic()
    for l in take:
        idx=np.flatnonzero(leaf==l)
        phases=np.exp(-1j*k*(d@(xyz[idx]-centers[l]).T))
        refs=(phases@charges[idx],phases.conj().T@incoming[l])
        for j,(y,ref) in enumerate(zip((up[l],down[idx]),refs)):
            norms[j].append(np.linalg.norm(ref))
            errors[j].append(np.linalg.norm(y-ref))
    return dict(leaves=len(take),direct_test_seconds=time.monotonic()-start,
                p2m_relative=float(np.linalg.norm(errors[0])/np.linalg.norm(norms[0])),
                l2p_relative=float(np.linalg.norm(errors[1])/np.linalg.norm(norms[1])))


def main(args):
    xyz,leaf,centers,faces=layouts(args.tree)
    q=charge_vector(args.current)
    rows=[]
    for p,k in [(16,80.),(19,80.*1.3116)]:
        d=directions(p)
        rng=np.random.default_rng(8123+p)
        incoming=np.empty((len(centers),len(d),6),complex)
        for start in range(0,len(centers),64):
            block=incoming[start:start+64];block.real=rng.standard_normal(block.shape);block.imag=rng.standard_normal(block.shape)
        t=time.monotonic();factors=[];details=[]
        for f in faces:
            a,b,shift,row=factor(f,k,d);factors.append((a,b,shift));details.append(row)
        setup=time.monotonic()-t
        up=np.zeros((len(centers),len(d),3),complex);down=np.empty((len(xyz),6),complex)
        runs=[]
        for _ in range(args.repeats):
            up.fill(0)
            t=time.monotonic()
            times=[apply(f,fac,q,incoming,up,down) for f,fac in zip(faces,factors)]
            elapsed=time.monotonic()-t
            runs.append(dict(p2m_s=sum(t[0] for t in times),l2p_s=sum(t[1] for t in times),both_wall_s=elapsed))
        check=validate(xyz,leaf,centers,k,d,q,incoming,up,down)
        if max(check['p2m_relative'],check['l2p_relative'])>1.e-11:raise ArithmeticError(check)
        row=dict(k=k,directions=len(d),points=len(q),setup_s=setup,faces=details,
                 persistent_bytes=sum(x.nbytes for group in factors for x in group),runs=runs,validation=check)
        rows.append(row)
        print(k,runs,check,flush=True)
        (here/('timing_'+args.current+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
        del incoming,up,down,factors
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tree',type=Path);p.add_argument('--repeats',type=int,default=2);p.add_argument('--current',choices=['smooth','random'],default='random')
    main(p.parse_args())
