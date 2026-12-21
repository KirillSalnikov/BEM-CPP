"""Private CPU-vector socket bridge to the resident compressed prism operator.

Runs only as a companion of the native T worker. The native worker performs
the independent accurate residual checks, symmetry sectors and checkpointing.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
import hashlib
import json
import pickle
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

MAGIC=0x42454D4646543031


class Companion:
    """Start/stop the service with the driver's native worker lifetime."""
    def __init__(self,case,socket_path,output):
        self.case,self.socket_path,self.output=Path(case),Path(socket_path),Path(output)
        self.process=self.log=None

    def __enter__(self):
        try:
            self.log=(self.output/'external_fft.log').open('a')
            self.process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),
                '--case',str(self.case),'--socket',str(self.socket_path),
                '--report',str(self.output/'external_fft.json')],stdout=self.log,stderr=subprocess.STDOUT)
            start=time.monotonic()
            while not self.socket_path.exists():
                if self.process.poll() is not None:raise RuntimeError('FFT service startup failed; inspect external_fft.log')
                if time.monotonic()-start>60:raise RuntimeError('FFT service startup timeout')
                time.sleep(.05)
            return self
        except BaseException:
            self.__exit__(None,None,None);raise

    def __exit__(self,*_):
        if self.process is not None and self.process.poll() is None:
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        if self.log is not None:self.log.close()


def receive_into(connection, array):
    view=memoryview(array).cast('B')
    while view:
        count=connection.recv_into(view)
        if count==0:raise EOFError('Native FFT client disconnected')
        view=view[count:]


def check_handshake(data, meta):
    magic,*values=struct.unpack('=Q9d',data)
    expected=np.array([1,meta['system_dofs'],meta['ref'],meta['ka'],*meta['ri'],
                       meta['aspect'],meta['quadrature'],meta['duffy']],float)
    if magic!=MAGIC or not np.all(np.isfinite(values)) or not np.allclose(values,expected,rtol=1e-13,atol=0):
        raise ValueError('Compressed FFT geometry/material/quadrature mismatch')


def asset_files(case):
    files=[case/n for n in ('geometry.json','streamed_preparation.json','bound_operator.pkl',
                           'near_rows.bin','near_cols.bin','near_values.bin',
                           'mass_rows.bin','mass_cols.bin','mass_values.bin')]
    if (case/'execution.json').exists():
        files.append(case/'execution.json')
        config=json.loads((case/'execution.json').read_text())
        if config.get('local_storage','csr') in ('packed','host_packed'):
            files.extend(case/'packed_local'/name for name in ('metadata.json','rows.npy','columns.npy','coefficients.npy'))
    preparation=json.loads((case/'streamed_preparation.json').read_text())
    if preparation['status']!='complete':raise ValueError('Incomplete FFT preparation')
    for row in preparation['records']:
        files.extend([case/row['file']] if row['kind']=='2D' else
                     [case/row['directory']/name for name in ('left.npy','right.npy')])
    return files


def file_digest(path):
    result=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):result.update(block)
    return result.hexdigest()


def prepare_manifest(case):
    case=Path(case).resolve()
    return dict(format=1,geometry=json.loads((case/'geometry.json').read_text()),
                files={str(path.relative_to(case)):file_digest(path) for path in asset_files(case)})


def validate_manifest(case):
    case=Path(case).resolve()
    expected=json.loads((case/'service_assets.json').read_text())
    found=prepare_manifest(case)
    if found!=expected:raise ValueError('Compressed FFT asset hash mismatch')
    return expected


def load_operator(case):
    import torch
    from symmetric_galerkin_fft import TorchSymmetricAction
    torch.set_num_threads(1)
    config=json.loads((case/'execution.json').read_text()) if (case/'execution.json').exists() else {}
    if set(config)-{'local_storage','spectral_budget_MiB','frequency_batch','compact_maps','symbol_storage','shared_stream_buffers','trim_zero_rank'}:
        raise ValueError('Unknown FFT execution setting')
    with (case/'bound_operator.pkl').open('rb') as stream:cpu=pickle.load(stream)
    # Runtime snapshots may live elsewhere than the construction directory.
    # Read their own hashed correction/mass files, never a mutable old path.
    cpu.geometry.directory=case
    factors={}
    for row in json.loads((case/'streamed_preparation.json').read_text())['records']:
        if row['kind']=='2D':cpu.canonical[row['index']].symbol=np.load(case/row['file'],mmap_mode='c')
        else:factors[row['index']]=tuple(np.load(case/row['directory']/name,mmap_mode='r')
                                       for name in ('left.npy','right.npy'))
    local_storage=config.get('local_storage','csr')
    if local_storage in ('packed','host_packed'):
        cpu.packed_local_directory=case/'packed_local'
        packed_meta=json.loads((cpu.packed_local_directory/'metadata.json').read_text())
        if packed_meta['source_geometry']!=cpu.geometry.meta:raise ValueError('Packed correction geometry mismatch')
    else:cpu.load_correction()
    keep_device = os.environ.get('BEM_TMATRIX_FFT_KEEP_DEVICE', '0')
    if keep_device not in ('0', '1'):
        raise ValueError('BEM_TMATRIX_FFT_KEEP_DEVICE must be 0 or 1')
    tensor = os.environ.get('BEM_TMATRIX_FFT_TENSOR', 'none')
    if tensor not in ('none', 'tf32', 'split'):
        raise ValueError('BEM_TMATRIX_FFT_TENSOR must be none, tf32 or split')
    if tensor != 'none':
        if keep_device != '1' or os.environ.get('BEM_TMATRIX_FFT_WIDE_PANELS') not in ('both', 'factors'):
            raise ValueError('tensor products require resident wide factor panels')
        if torch.cuda.get_device_capability()[0] < 8:
            raise ValueError('tensor FFT panels require compute capability 8.0 or newer')
    if keep_device == '1' and local_storage == 'host_packed':
        local_storage = 'packed'
    options={}
    if 'spectral_budget_MiB' in config:
        options.update(spectral_budget_bytes=int(config['spectral_budget_MiB']*1024**2),
                       stream_cache=case/'.spectral-cache',frequency_batch=config.get('frequency_batch',16))
    result=TorchSymmetricAction(cpu,'cuda',torch.complex64,factors=factors,
                               factor_storage='half',local_storage=local_storage,
                               compact_maps=config.get('compact_maps',False),
                               shared_stream_buffers=config.get('shared_stream_buffers',False),
                               trim_zero_rank=config.get('trim_zero_rank',False),
                               symbol_storage=config.get('symbol_storage','full'),**options)
    protected_rank=os.environ.get('BEM_TMATRIX_FFT_FP16_HEAD_RANK')
    if protected_rank is not None:
        protected_rank=int(protected_rank)
        if protected_rank<0:raise ValueError('Negative protected spectral rank')
    result.protected_factor_rank=protected_rank
    result.transport_groups=[]
    result.lossless_symbol_groups=[]
    lossless=os.environ.get('BEM_TMATRIX_FFT_LOSSLESS_SYMBOLS','0')
    if lossless not in ('0','1'):raise ValueError('Expected 0 or 1 for lossless symbol transport')
    wide=os.environ.get('BEM_TMATRIX_FFT_WIDE_PANELS','off')
    if wide not in ('off','symbols','factors','both'):
        raise ValueError('FFT wide panels must be off, symbols, factors, or both')
    result.wide_panel_groups=[]
    schedule=os.environ.get('BEM_TMATRIX_FFT_RANK_PLAN')
    if schedule:
        plan=json.loads(Path(schedule).read_text())
        if plan['format']!=1 or plan['assets_sha256']!=file_digest(case/'service_assets.json'):
            raise ValueError('FFT rank plan source mismatch')
        factored={str(i):g['streamed'] for i,g in enumerate(result.groups)
                  if 'streamed' in g and g['streamed'].half}
        if set(plan['ranks'])!=set(factored):
            raise ValueError('FFT rank plan does not match streamed factor blocks')
        for key,block in factored.items():
            if block.batch!=plan['batch']:
                raise ValueError('FFT rank plan batch mismatch')
            block.set_batch_ranks(plan['ranks'][key])
        transverse=plan.get('transverse',{})
        if not set(transverse)<=set(factored):
            raise ValueError('Transverse plan contains unknown factor blocks')
        if transverse:
            from transverse_fft_interpolation import TransverseLines
            for key,options in transverse.items():
                g=result.groups[int(key)]
                op=g['op']
                block=factored[key]
                before=block.bytes
                options=dict(options)
                guard=options.pop('guard',0)
                block.set_transverse_lines(TransverseLines(op.target.nx,2*op.tc,**options),
                                           TransverseLines(op.source.nx,2*op.sc,**options),guard)
                result.bytes+=block.bytes-before
        if plan.get('direct_panels',False):
            for index,group in enumerate(result.groups):
                block=group.get('streamed')
                if block is not None and (block.half or (block.half_matrix and block.arrays[0].ndim==5)):
                    before=block.bytes
                    enabled=wide in ('both','factors' if block.half else 'symbols')
                    block.enable_direct_panels(wide=enabled)
                    if enabled and group['count'] in (6,12):result.wide_panel_groups.append(index)
                    result.bytes+=block.bytes-before
                elif 'symbol_half' in group and group['symbol_half'].ndim==5:
                    group['direct_currents']=True
                    group['wide_panels']=wide in ('both','symbols')
                    if group['wide_panels'] and group['count'] in (6,12):result.wide_panel_groups.append(index)
    if protected_rank is not None:
        for index,g in enumerate(result.groups):
            block=g.get('streamed')
            if block is not None and block.half:
                before=block.transfer_bytes
                block.set_factor_transport(protected_rank)
                if block.transfer_bytes<before:result.transport_groups.append(index)
    if lossless=='1':
        for index,g in enumerate(result.groups):
            block=g.get('streamed')
            if block is not None and block.half_matrix and block.arrays[0].ndim==5:
                before=block.bytes
                block.set_symbol_transport()
                result.bytes+=block.bytes-before
                if block.symbol_transport is not None:result.lossless_symbol_groups.append(index)
    if schedule or protected_rank is not None or lossless=='1':
        result.stream_transfer_bytes=sum(g['streamed'].transfer_bytes for g in result.groups if 'streamed' in g)
    if lossless=='1' and not result.lossless_symbol_groups:raise ValueError('No compressible streamed symbols in this plan')
    if protected_rank is not None and not result.transport_groups:raise ValueError('No compressed factor tails in this rank plan')
    if wide!='off' and not result.wide_panel_groups:raise ValueError('No wide panels in this FFT plan')
    budget=int(os.environ.get('BEM_TMATRIX_FFT_PINNED_BUDGET_MIB','0'))*2**20
    if budget<0:
        raise ValueError('Invalid pinned coefficient budget')
    result.pinned_coefficient_bytes=0
    result.resident_uploaded_bytes=0
    if keep_device == '1' and (lossless=='1' or protected_rank is not None):
        raise ValueError('resident FFT cannot use streaming transfer codecs')
    for group in result.groups:
        block=group.get('streamed')
        if block is not None and block.transfer_bytes<=budget:
            block.pin_coefficients()
            if keep_device == '1':
                moved = block.keep_on_device()
                budget -= moved
                result.bytes += moved
                result.resident_uploaded_bytes += moved
                result.stream_transfer_bytes -= moved
                # PyTorch otherwise keeps the staging buffers pinned for the
                # entire solve. No nonblocking copy from them remains pending.
                empty_pinned_cache = getattr(torch._C, '_host_emptyCache', None)
                if empty_pinned_cache is not None:
                    empty_pinned_cache()
                continue
            budget-=block.transfer_bytes
            result.pinned_bytes+=block.transfer_bytes
            result.pinned_coefficient_bytes+=block.transfer_bytes
        elif block is not None and (block.transverse or block.factor_transport is not None or block.symbol_transport is not None):
            raise ValueError('Pinned budget is too small for the transverse plan')
    if tensor != 'none':
        enabled = 0
        for group in result.groups:
            block = group.get('streamed')
            if block is not None and block.half and block.direct_panels:
                block.tensor_arithmetic = tensor
                enabled += 1
        if not enabled:
            raise ValueError('rank plan has no direct tensor factor panels')
    if keep_device == '1' and result.stream_transfer_bytes:
        raise ValueError('insufficient pinned budget for the resident FFT plan')
    if os.environ.get('BEM_TMATRIX_FFT_SINGLE_ROTATION')=='1':
        result.enable_rotation_folding(cpu)
    torch.cuda.empty_cache()
    return result


def serve(case, socket_path, report_path, *, paired_action=None):
    import torch
    start=time.perf_counter()
    meta=json.loads((case/'geometry.json').read_text())
    report=dict(status='listening',calls=0,action_s=0.,case=str(case),geometry=meta)
    def save():
        temporary=report_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(report_path)
    listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    # Never unlink another process's live socket.
    listener.bind(str(socket_path));listener.listen(1);save()
    try:
        # Hash large immutable assets while the native worker builds its FMM.
        # Delay GPU allocations until the native checker has reserved its scratch.
        def asset_state():
            paths=[case/'service_assets.json',*asset_files(case)]
            return [(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
                    for st in (p.stat() for p in paths)]
        check_start=time.perf_counter()
        initial_assets=asset_state()
        validate_manifest(case)
        report['asset_check_s']=time.perf_counter()-check_start
        with listener.accept()[0] as connection:
            header=bytearray(80);receive_into(connection,header);check_handshake(header,meta)
            report['status']='loading';save()
            if asset_state()!=initial_assets:
                validate_manifest(case)
            gpu=load_operator(case);n=meta['system_dofs']
            current=np.empty(n,np.complex128)
            compact_input=compact_output=device_input=None
            # Allocate Torch scratch now, before declaring the service ready.
            with torch.inference_mode():gpu(torch.zeros(n,device='cuda',dtype=torch.complex64))
            torch.cuda.synchronize()
            folding=getattr(gpu,'rotation_folding',None)
            if folding is not None:
                folding.hits=folding.fallbacks=0
            report.update(tensor_arithmetic=os.environ.get('BEM_TMATRIX_FFT_TENSOR','none'),
                          resident_uploaded_bytes=gpu.resident_uploaded_bytes,
                          local_storage=gpu.local_storage, free_gpu_bytes=torch.cuda.mem_get_info()[0])
            report.update(status='ready',wide_panel_groups=gpu.wide_panel_groups,protected_factor_rank=gpu.protected_factor_rank,transport_groups=gpu.transport_groups,lossless_symbol_groups=gpu.lossless_symbol_groups,GPU_operator_bytes=gpu.bytes,stream_bytes_per_action=gpu.stream_transfer_bytes,
                          pinned_coefficient_bytes=gpu.pinned_coefficient_bytes,setup_s=time.perf_counter()-start)
            save();connection.sendall(struct.pack('=QQ',MAGIC,n))
            previous=0
            pair_buffers=None
            while True:
                header=bytearray(16);receive_into(connection,header)
                operation,sequence=struct.unpack('=QQ',header)
                if operation==0:break
                if sequence!=previous+1:raise ValueError('Invalid FFT request sequence')
                previous=sequence
                if operation==3 and paired_action is not None:
                    if pair_buffers is None:
                        inputs=torch.empty((2,n),dtype=torch.complex64,pin_memory=True)
                        outputs=torch.empty_like(inputs,pin_memory=True)
                        device_inputs=torch.empty((2,n),dtype=torch.complex64,device='cuda')
                        pair_buffers=(inputs,outputs,device_inputs)
                    inputs,outputs,device_inputs=pair_buffers
                    receive_into(connection,inputs.numpy())
                    if not np.all(np.isfinite(inputs.numpy())):raise ValueError('Nonfinite paired FFT input')
                    begin=time.perf_counter()
                    with torch.inference_mode():
                        device_inputs.copy_(inputs,non_blocking=True)
                        values=paired_action(gpu,device_inputs.unbind(),inputs.unbind())
                        for target,value in zip(outputs.unbind(),values,strict=True):
                            target.copy_(value,non_blocking=True)
                        torch.cuda.current_stream().synchronize()
                    del values,value
                    if not np.all(np.isfinite(outputs.numpy())):raise ArithmeticError('Nonfinite paired FFT result')
                    report['action_s']+=time.perf_counter()-begin
                    report['calls']+=2
                    report['paired_requests']=report.get('paired_requests',0)+1
                    connection.sendall(struct.pack('=QQ',sequence,0))
                    connection.sendall(memoryview(outputs.numpy()).cast('B'))
                    continue
                if operation not in (1,2):raise ValueError('Unsupported FFT request')
                if operation==2 and compact_input is None:
                    compact_input=torch.empty(n,dtype=torch.complex64,pin_memory=True)
                    compact_output=torch.empty_like(compact_input,pin_memory=True)
                    device_input=torch.empty(n,dtype=torch.complex64,device='cuda')
                incoming=current if operation==1 else compact_input.numpy()
                receive_into(connection,incoming)
                if not np.all(np.isfinite(incoming)):raise ValueError('Nonfinite FFT input')
                begin=time.perf_counter()
                with torch.inference_mode():
                    if operation==1:
                        value=gpu(torch.as_tensor(current,device='cuda',dtype=torch.complex64)).to(
                            'cpu',dtype=torch.complex128).numpy()
                    else:
                        device_input.copy_(compact_input,non_blocking=True)
                        compact_output.copy_(gpu(device_input,host_input=compact_input),non_blocking=True)
                        torch.cuda.current_stream().synchronize()
                        value=compact_output.numpy()
                if not np.all(np.isfinite(value)):raise ValueError('Nonfinite FFT result')
                report['action_s']+=time.perf_counter()-begin;report['calls']+=1
                report['compact_calls']=report.get('compact_calls',0)+(operation==2)
                connection.sendall(struct.pack('=QQ',sequence,0));connection.sendall(memoryview(value).cast('B'))
                if getattr(gpu,'rotation_folding',None) is not None:
                    report['folded_rotation_calls']=gpu.rotation_folding.hits
                    report['mixed_rotation_calls']=gpu.rotation_folding.fallbacks
                if report['calls']%32==0:save()
        report.update(status='complete',elapsed_s=time.perf_counter()-start);save()
    except BaseException as error:
        report.update(status='failed',error=repr(error));save();raise
    finally:
        listener.close();socket_path.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--write-manifest',action='store_true')
    parser.add_argument('--socket',type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    if args.write_manifest:
        result=prepare_manifest(args.case)
        (args.case/'service_assets.json').write_text(json.dumps(result,indent=2)+'\n')
    else:
        if args.socket is None or args.report is None:parser.error('--socket and --report required')
        serve(args.case.resolve(),args.socket,args.report)
