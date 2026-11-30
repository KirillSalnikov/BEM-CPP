"""Replay the CPU strict client and a resident native CSR in a bounded memory scope."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

here=Path(__file__).resolve().parent
native=here.parent/'muller_ka80_week_20261116/native_ka80'

def main(a):
    scope=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    cap=(scope/'memory.max').read_text().strip()
    if cap=='max':raise RuntimeError('run in a memory-limited scope')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='12',OMP_NUM_THREADS='16',OMP_WAIT_POLICY='PASSIVE',
             BEM_FAR_HALF_LINK='1',BEM_FAR_PACK_DERIVATIVES='1',BEM_RADIAL_ASSETS=str(a.tensors),
             BEM_STRICT_CORRECTION_DICT=str(a.dictionary))
    result=a.output if a.output else here/(a.label+'.json')
    with tempfile.TemporaryDirectory() as tmp:
        sock=Path(tmp)/'strict.sock'
        cmd=[sys.executable,a.service,
             sock,a.tensors/'lookup_mapped',a.leaves,a.far]
        with result.with_suffix('.log').open('w') as log,subprocess.Popen(cmd,env=env,stdout=log,stderr=log) as service:
            try:
                while not sock.exists():
                    if service.poll() is not None:raise RuntimeError('service startup')
                    time.sleep(.1)
                raw=subprocess.check_output([a.client,sock,native,a.mode],env=env,text=True)
                if service.wait()!=0:raise RuntimeError('service failure')
            finally:
                if service.poll() is None:service.terminate();service.wait()
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len(rows)==4 and all(r['equations']==4552704 and r['relative']<1e-10 for r in rows)
    report=dict(mode=a.mode,memory_max=int(cap),memory_peak=int((scope/'memory.peak').read_text()),
                memory_swap_max=(scope/'memory.swap.max').read_text().strip(),
                memory_events=(scope/'memory.events').read_text().splitlines(),runs=rows)
    result.write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['dense','packed']);p.add_argument('label')
    for n in ('client','tensors','dictionary','leaves','far'):p.add_argument(n,type=Path)
    p.add_argument('--service',type=Path,default=here.parent/'ka80_compact_strict_20261130/backed_service.py')
    p.add_argument('--output',type=Path)
    main(p.parse_args())
