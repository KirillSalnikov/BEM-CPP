#!/usr/bin/env python3
"""Full analytic SO(3) Mueller average of a BEM T matrix.

Uses Mackowski's generalized-spherical-function contractions, not Euler
quadrature. All 16 Mueller entries are retained, including optical activity.
Input convention is the regular/outgoing-wave T from build_fmm_tmatrix.py.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
from tmatrix_reference import modes

ROOT=Path(__file__).resolve().parents[1]


def analytic_mueller_tmatrix(t, order, theta_degrees, *, precision='auto', threads=4,
                            cyclic_order=1, reciprocal_fast_tol=1e-12, symmetry_tol=1e-3):
    start=time.monotonic()
    selected=modes(order);q=len(selected);half=q//2
    if order<1 or order>256 or t.shape!=(q,q) or threads<1 or cyclic_order<1:
        raise ValueError('invalid T dimensions, multipole order, threads, or symmetry')
    if precision not in ('auto','fp32','fp64'):raise ValueError('invalid T storage precision')
    precision=('fp64' if order<=32 else 'fp32') if precision=='auto' else precision
    dtype=np.complex128 if precision=='fp64' else np.complex64
    binary=Path(os.environ.get('BEM_SO3_BINARY_'+precision.upper(),str(ROOT/'bin'/('tmatrix_so3_mstm' if precision=='fp64' else 'tmatrix_so3_mstm_fp32'))))
    if not binary.exists(): raise RuntimeError(f'build {binary.name} before averaging')
    # Complete the two entries for which the original backend uses reciprocity
    # with a second contraction of the reciprocal partner. Do not symmetrize T.
    lookup={tuple(mode):i for i,mode in enumerate(selected)}
    flipped=np.array([lookup[p,l,-m] for p,l,m in selected])
    signs=np.array([(-1.)**m for p,l,m in selected])
    azimuth=np.array([m for p,l,m in selected])
    power=defect=forbidden=0.
    disk_bytes=q*q*np.dtype(dtype).itemsize
    temporary_root=os.environ.get('BEM_SO3_TMPDIR',str(ROOT/'runs'))
    Path(temporary_root).mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(temporary_root).free<disk_bytes+2**30:
        raise RuntimeError('insufficient temporary storage for analytic T contractions')
    # Shared T + shared and thread-local contraction tensors; budget before
    # starting the large process rather than allocating until the OS fails.
    dm_bytes=(2*order+3)*3*order*2*order*2*16
    estimated_ram=disk_bytes+2*dm_bytes*(threads+1)
    # Frozen binaries may still use one complete reduction tensor per
    # thread. Ask the executable before budgeting the shared-panel layout.
    probe=subprocess.run([str(binary),'--workspace'],capture_output=True,text=True)
    layout=probe.stdout.split()
    if probe.returncode==0 and len(layout)==2 and layout[0]=='shared_dm_panel':
        width=int(layout[1])
        panel=order*4*(2*order+3)*width*16
        thread_am=4*order*width*16
        fm=12*order**2*16
        # Includes shared special-function tables and angular-output buffers.
        tables=8*((4*order+5)**2+5*(2*order+1)**2+17*len(theta_degrees))
        estimated_ram=disk_bytes+dm_bytes+max(panel+(threads+1)*thread_am,(threads+1)*fm)+tables
    import psutil
    if estimated_ram>psutil.virtual_memory().available-4*2**30:
        raise RuntimeError(f'analytic contractions need approximately {estimated_ram/2**30:.1f} GiB RAM; reduce threads/storage precision')
    with tempfile.TemporaryDirectory(prefix='bem-so3-',dir=temporary_root) as directory:
        directory=Path(directory)
        # MSTM's p=1 is our electric N and p=2 our magnetic M. Its mode
        # address n*(n+1)+m is the same radial/azimuthal ordering, one-based.
        def export(partner=False):
            nonlocal power,defect,forbidden
            with (directory/'t.bin').open('wb') as stream:
                # The assembled .npy is column-major. Fetch adjacent rows of
                # the reciprocal transpose together to avoid rereading one
                # cache line (or disk page) for every incident column.
                batch=max(1,min(64,(32*2**20)//(2*q*16)))
                for first in range(0,half,batch):
                    stop=min(half,first+batch)
                    radial=np.arange(first,stop)
                    columns=np.column_stack((radial+half,radial)).ravel()
                    reciprocal=t.T[np.ix_(flipped,flipped[columns])].T.astype(np.complex128,copy=False)
                    reciprocal*=signs[None,:]
                    reciprocal*=signs[columns,None]
                    if partner:
                        values=reciprocal
                    else:
                        values=np.empty((len(columns),q),dtype=np.complex128)
                        values[0::2]=t[:,half+first:half+stop].T
                        values[1::2]=t[:,first:stop].T
                        power+=float(np.vdot(values,values).real)
                        reciprocal-=values
                        defect+=float(np.vdot(reciprocal,reciprocal).real)
                    if cyclic_order>1:
                        mask=(azimuth[None,:]-azimuth[columns,None])%cyclic_order!=0
                        if not partner:
                            rejected=values[mask]
                            forbidden+=float(np.vdot(rejected,rejected).real)
                        values[mask]=0
                    packed=np.empty((len(columns),half,2),dtype=dtype)
                    packed[:,:,0]=values[:,half:]
                    packed[:,:,1]=values[:,:half]
                    packed.tofile(stream)
        export()
        reciprocity_error=float(np.sqrt(defect/max(power,1e-300)))
        symmetry_error=float(np.sqrt(forbidden/max(power,1e-300)))
        if not np.isfinite(reciprocity_error):raise RuntimeError('nonfinite T matrix')
        if not np.isfinite(symmetry_error) or symmetry_error>symmetry_tol:
            raise RuntimeError(f'T cyclic-symmetry defect {symmetry_error:.3e} exceeds {symmetry_tol:.3e}')
        theta=np.radians(np.asarray(theta_degrees,dtype=float))
        theta.tofile(directory/'theta.bin')
        env=os.environ.copy();env['OMP_NUM_THREADS']=str(threads)
        command=[str(binary),str(order),str(len(theta)),str(directory/'t.bin'),
                 str(directory/'theta.bin'),str(directory/'mueller.bin'),str(cyclic_order)]
        contractions_seconds=0.
        def contract():
            nonlocal contractions_seconds
            if isinstance(t,np.memmap):
                import mmap
                t._mmap.madvise(mmap.MADV_DONTNEED)
            begin=time.monotonic()
            process=subprocess.run(command,env=env,text=True,capture_output=True)
            contractions_seconds+=time.monotonic()-begin
            if process.returncode: raise RuntimeError(f'analytic SO3 backend failed: {process.stdout}\n{process.stderr}')
            values=np.fromfile(directory/'mueller.bin',dtype=np.float64)
            if values.size!=16*len(theta):raise RuntimeError('incomplete analytic Mueller output')
            # MSTM uses a factor two in its dimensionless scattering matrix.
            return .5*values.reshape(4,4,len(theta),order='F').transpose(2,0,1)
        mean=contract()
        passes=1
        if reciprocity_error>reciprocal_fast_tol:
            export(partner=True)
            other=contract()
            mean[:,0,1]=other[:,1,0]
            mean[:,3,2]=-other[:,2,3]
            passes=2
        if not np.isfinite(mean).all(): raise RuntimeError('nonfinite analytic Mueller output')
        metadata={'method':'analytic_full_SO3_Mackowski_GSF','Euler_quadrature_nodes':0,
                  'all_16_mueller_entries':True,'order':order,'mode_count':q,
                  'reciprocity_relative_defect':reciprocity_error,'cyclic_relative_defect':symmetry_error,
                  'reciprocity_projection_applied':False,'reciprocal_partner_passes':passes,'cyclic_order':cyclic_order,
                  'T_storage_precision':precision,'contraction_precision':'fp64','threads':threads,
                  'estimated_peak_ram_gib':estimated_ram/2**30,'contractions_s':contractions_seconds,
                  'end_to_end_s':time.monotonic()-start,
                  'source':'https://github.com/dmckwski/MSTM/tree/a0c982121cf9ac352531f4816639a07d814385bd'}
        return mean,metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tmatrix',type=Path,required=True)
    parser.add_argument('--order',type=int,required=True)
    parser.add_argument('--ntheta',type=int,default=181)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--precision',choices=['auto','fp32','fp64'],default='auto')
    parser.add_argument('--cyclic-order',type=int,default=1)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    t=np.load(args.tmatrix,mmap_mode='r');theta=np.linspace(0,180,args.ntheta)
    mean,metadata=analytic_mueller_tmatrix(t,args.order,theta,precision=args.precision,
                                         threads=args.threads,cyclic_order=args.cyclic_order)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({**metadata,'theta':theta.tolist(),
                                  'mueller':np.moveaxis(mean,0,-1).tolist()},indent=2)+'\n')
    print(json.dumps(metadata,indent=2))
