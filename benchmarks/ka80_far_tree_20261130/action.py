"""Both physical currents, both media, all tree translations and projection on the native BDM equations."""
import argparse,ctypes as ct,json,time,os
from pathlib import Path
import numpy as np
from scipy import sparse
from hierarchy import Tree,vector,here
from layout import layouts,quadrature
from translation import factor
from surface import geo,native,work
from baseline import project


def charges(name):
    dof=np.memmap(geo/'dofs.bin',np.int32,'r').reshape(-1,6)
    coeff=np.memmap(native/(name+'.bin'),complex,'r').reshape(2,-1)
    basis=np.memmap(geo/'basis.bin',float,'r').reshape(-1,7,6,3)
    x=np.empty((len(dof),7,2,3),complex)
    for j in range(0,len(dof),4096):
        ix=slice(j,j+4096)
        x[ix]=np.einsum('cij,iqjd->iqcd',coeff[:,dof[ix]],basis[ix])
    return x.reshape(-1,6)


def derivatives(x,d,w,k):
    # Native curl-component storage is xy,xz,yz for each electric or magnetic current.
    v=x.transpose(0,2,1).reshape(len(x),len(d),2,3)*w[None,:,None,None]
    y=np.empty((len(x),len(d),2,6),complex)
    dx,dy,dz=(a[:,None] for a in d.T)
    y[:,:,:,0]=dy*v[:,:,:,0]-dx*v[:,:,:,1]
    y[:,:,:,1]=dz*v[:,:,:,0]-dx*v[:,:,:,2]
    y[:,:,:,2]=dz*v[:,:,:,1]-dy*v[:,:,:,2]
    y[:,:,:,3:]=d[None,:,None,:]*np.sum(d[None,:,None,:]*v,axis=-1)[:,:,:,None]-np.sum(d*d,axis=1)[None,:,None,None]*v
    pref=1j*k/(16*np.pi*np.pi)
    y[:,:,:,:3]*=pref*1j*k;y[:,:,:,3:]*=-pref*k*k
    return y.reshape(len(x),len(d),12)


class Far:
    def __init__(self,tree,geom,medium,tile):
        self.tree=Tree(tree,medium,tile)
        self.d,self.w,self.center=self.tree.levels[6][1:4]
        self.factors=[]
        self.fast_deriv=os.getenv("BEM_FAR_PACK_DERIVATIVES","0")=="1"
        self.tree.lib.leaf_derivatives.argtypes=[ct.c_int]*3+[ct.c_double]+[ct.c_void_p]*6
        self.tree.lib.leaf_derivatives.restype=None
        t=time.monotonic()
        for f in geom:
            a,b,shift,_=factor(f,self.tree.k,self.d)
            owner=f['owner'];permutation=np.argsort(owner,kind='stable')
            chunks=[]
            for j in range(0,len(f['leaves']),128):
                first,end=np.searchsorted(owner[permutation],[j,j+128])
                pts=permutation[first:end];sel=slice(j,j+128)
                chunks.append((f['leaves'][sel],shift[:,sel,None],f['slots'][pts],owner[pts]-j,f['indices'][pts]))
            self.factors.append((a,b,chunks))
        self.prepare=time.monotonic()-t

    def apply(self,q):
        t=time.monotonic();d=self.d
        multipoles=np.zeros((len(self.center),6,len(d)),complex)
        for a,b,chunks in self.factors:
            for leaf,shift,slot,owner,point in chunks:
                n=len(leaf)
                x=np.zeros((b.shape[1],n,6),complex);x[slot,owner]=q[point]
                z=(a@(b@x.reshape(len(x),-1))).reshape(len(d),n,6)
                multipoles[leaf]+=(shift*z).transpose(1,2,0)
        up=time.monotonic()-t
        local,spans=self.tree.apply(multipoles);del multipoles
        t=time.monotonic();fields=np.empty((len(q),12),complex)
        for a,b,chunks in self.factors:
            for leaf,shift,slot,owner,point in chunks:
                n=len(leaf)
                if self.fast_deriv:
                    z=np.empty((len(d),n,12),complex)
                    # shift is a view of (directions, all face leaves).
                    self.tree.lib.leaf_derivatives(n,len(d),shift.strides[0]//16,self.tree.k,
                        vector(leaf),vector(d),vector(self.w),ct.c_void_p(shift.ctypes.data),vector(local),vector(z))
                else:z=derivatives(local[leaf],d,self.w,self.tree.k).transpose(1,0,2)*shift.conj()
                out=(b.conj().T@(a.conj().T@z.reshape(len(d),-1))).reshape(b.shape[1],n,12)
                fields[point]=out[slot,owner]
        spans.update(leaf_up_s=up,leaf_down_s=time.monotonic()-t)
        return fields.reshape(-1,2,6),spans


def local_action(lib,name):
    x=np.memmap(native/(name+'.bin'),complex,'r');n=len(x)//2
    mm=lambda file,dtype:np.memmap(native/file,dtype,'r')
    y=np.empty_like(x,subok=False)
    lib.correction(n,1.3116,*map(vector,(mm('near_rows.bin',np.int32),mm('near_cols.bin',np.int32),mm('near_values.bin',complex),x,y)))
    row=np.fromfile(geo/'mass_rows.bin',np.int32);col=np.fromfile(geo/'mass_cols.bin',np.int32);v=np.fromfile(geo/'mass_values.bin',float)
    M=sparse.coo_matrix((v,(row,col)),shape=(n,n)).tocsr()
    y[:n]+=.5*(1+1.3116**2)*(M@x[n:]);y[n:]+=M@x[:n]
    return y


def main(args):
    _,_,_,geom=layouts(args.native_tree);q=charges(args.current)
    report={};far=None
    for medium in ('ext','int'):
        op=Far(args.tree,geom,medium,args.tile)
        t=time.monotonic();z,stages=op.apply(q);wall=time.monotonic()-t
        report[medium]=dict(setup_s=op.prepare,stages=stages,both_currents_wall=wall)
        print(medium,report[medium],flush=True)
        if far is None:far=z
        else:
            z[:,1,:3]*=1.3116**2
            far-=z;del z
    order=np.fromfile(work/'range_order',np.int32)
    path=args.tree/('far_'+args.current+'.bin')
    t=time.monotonic();far[order].tofile(path);del far
    fs=project(path,order);fs.tofile(args.tree/('projected_far_'+args.current))
    report['project_including_disk_s']=time.monotonic()-t
    near=project(work/'baseline'/('random.fields' if args.current=='random' else 'all.fields'),order)
    lc=local_action(op.tree.lib,args.current)
    ref=np.memmap(native/('current_depth6_'+args.current+'.bin'),complex,'r')
    residual=fs+near+lc-ref
    report.update(full_equations=len(ref),full_relative=float(np.linalg.norm(residual)/np.linalg.norm(ref)),
                  far_relative=float(np.linalg.norm(residual)/np.linalg.norm(fs)),far_norm=float(np.linalg.norm(fs)),full_norm=float(np.linalg.norm(ref)))
    print(report,flush=True);(here/(args.current+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    if report['full_relative']>1e-10:raise ArithmeticError(report['full_relative'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tree',type=Path);p.add_argument('native_tree',type=Path);p.add_argument('--current',choices=['smooth','random'],default='smooth')
    p.add_argument('--tile',type=int,default=64);main(p.parse_args())
