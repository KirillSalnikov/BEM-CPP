"""Compare the cross-edge split with the full original near computation, both equation blocks."""
import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from edge import assets,here,prev
from surface import work,geo,native
from baseline import project

def run(folder,name,stem,binary,full):
    sch=json.loads((folder/'schedule.json').read_text())
    previous=json.loads((prev/'signed.json').read_text())
    # Every extra FFT pair must occur once in positive/negative corrections.
    stencil=json.loads((here/(stem+'.json')).read_text())['stencil_pairs']
    if previous['positive_correction_pairs']-previous['negative_correction_pairs']-sch['positive']+sch['negative']!=stencil:
        raise ArithmeticError(('incomplete edge stencil',sch,stencil))
    results=[]
    for kind in ('smooth','random') if full else ('smooth',):
        start=time.monotonic()
        raw=subprocess.check_output([binary,geo,folder,native/(kind+'.bin'),folder/'range_order',
                          folder/'correction.out','cpu_project'],text=True)
        wall=time.monotonic()-start
        y=np.fromfile(folder/'correction.out',complex)
        y+=np.memmap(work/('signed_'+kind+'.planar'),complex,'r')
        y+=np.memmap(folder/(kind+'.edges'),complex,'r')
        order=np.fromfile(work/'range_order',np.int32)
        truth=project(work/'baseline'/('all.fields' if kind=='smooth' else 'random.fields'),order)
        delta=y-truth
        e=float(np.linalg.norm(delta)/np.linalg.norm(truth))
        row=dict(current=kind,full_equations=len(y),near_relative_l2=e,
                 rms_error_by_block=[float(np.linalg.norm(x)/np.linalg.norm(r)) for x,r in
                                     zip(delta.reshape(2,-1),truth.reshape(2,-1))],
                 direct_kernel_s=float(raw),correction_including_io_projection_s=wall)
        print(row,flush=True);results.append(row)
        (here/(name+'.json')).write_text(json.dumps(dict(schedule=sch,tests=results),indent=2)+'\n')
        if not e<1.e-11:raise ArithmeticError(row)
if __name__=='__main__':
    variant=sys.argv[1];run(assets/variant,'verify_'+variant,'edge_'+variant,Path(sys.argv[2]),len(sys.argv)>3)
