"""Condition the canonical planar stencil on the position of its test cell in the native octree."""
import json,os,sys,subprocess
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
bench=here.parent
sys.path.insert(0,str(bench/'ka80_cross_near_20261130'))
from edge import assets
from surface import geometry,work,geo,native
dest=Path(os.getenv('BEM_PHASE_WORK','/tmp/bem80-phase-1130'))

def generate():
    dest.mkdir(exist_ok=True,parents=True)
    g=geometry()
    p=g.points.reshape(-1,3)
    lo=p.min(axis=0);hi=p.max(axis=0)
    box=(hi-lo).max()*1.001
    origin=(hi+lo-box)/2;w=box/64
    meta=np.fromfile(work/'triangle_cells',np.int32).reshape(-1,3)
    phases=np.zeros(len(meta),np.uint8)
    for face,tri in enumerate(g.faces):
        u,_,v=g.axes(face,face)
        f=g.layout(face,u,v)['face']
        coord=f.origin+(meta[tri,1:]+.5)@np.stack((u,v))
        residual=(coord-origin)/w;residual-=np.floor(residual)
        if face<6:
            k=np.argmax(abs(u));p0=(residual[:,k]>.5)^(u[k]<0)
            p1=residual[:,2]>.5
        else:p0=residual[:,0]>.5;p1=residual[:,1]>.5
        phases[tri]=p0.astype(np.uint8)+2*p1.astype(np.uint8)
    phases.tofile(dest/'phases')
    print('triangles in four target classes',np.bincount(phases),flush=True)

def select():
    all_rows=np.loadtxt(dest/'phase_counts.csv',skiprows=1,delimiter=',',dtype=np.int64)
    previous=json.loads((bench/'ka80_planar_near_20261130/signed.json').read_text())
    classes=np.fromfile(dest/'phases',np.uint8)
    a=0;negative=0;original=0;limits=[];records=[]
    planes=np.fromfile(work/'triangle_cells',np.int32).reshape(-1,3)[:,0]
    for face in range(8):
        rows=all_rows[all_rows[:,0]==face]
        included=(rows[:,5]*2>rows[:,4]);n=7*int(np.count_nonzero(planes==face))
        limit=int(abs(rows[included,1:3]).max())
        masks=np.zeros((4,2*limit+1,2*limit+1),np.uint8)
        for phase in range(4):
            use=included & (rows[:,3]==phase)
            masks[phase,rows[use,1]+limit,rows[use,2]+limit]=1
        masks.tofile(dest/f'phase_mask{face}')
        accepted=int(rows[included,5].sum())-n
        neg=int((rows[included,4]-rows[included,5]).sum())
        original+=int(rows[:,5].sum())-n;a+=accepted;negative+=neg;limits.append(limit)
        records.append(dict(face=face,covered_native=accepted,extra=neg))
    np.array(limits,np.int32).tofile(dest/'phase_limits')
    if original!=previous['same_face_native_pairs']:raise ArithmeticError('incomplete spatial support')
    old=previous['total_direct_remaining']-22110564064
    new=original-a+negative
    other=json.loads((assets/'w24d22guard/schedule.json').read_text())
    direct=other['positive']+other['negative']-old+new
    report=dict(original_same_face_correction_pairs=old,new_same_face_correction_pairs=new,
        native_covered_same_face=a,extra_same_face=negative,expected_total_direct=direct,records=records)
    print(report,flush=True);(here/'phase_counts.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    generate()
    subprocess.run([sys.argv[1],sys.argv[2],work,dest],check=True)
    select()
