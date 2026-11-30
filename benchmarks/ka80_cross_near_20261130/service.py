"""Serve the ref7 regular near term to the native Muller sector T solver over a private socket."""
import argparse
import os
import socket
import struct
import sys
import tempfile
from pathlib import Path
import numpy as np
from combined import EdgeNear
from edge import assets

MAGIC=0x42454d4e45415231
N=4552704
PARAMS=(1.,float(N),7.,80.,1.3116,0.,1.6495721976846451,7.,6.)

def receive(sock,view):
    while view:
        n=sock.recv_into(view)
        if n==0:raise EOFError('native T worker disconnected')
        view=view[n:]

def header(connection,size):
    data=bytearray(size);receive(connection,memoryview(data));return data

def serve(sock_path,binary,tree):
    variant=os.environ.get('BEM_NEAR_FACE_STENCIL','uniform')
    if variant=='target_phase':
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ka80_target_phase_20261130'))
        from combined_phase import PhaseNear
        op=PhaseNear(tree)
    elif variant=='uniform':
        op=EdgeNear(tree,24,22,'guard')
    else:
        raise ValueError(f'unknown face stencil {variant}')
    stream(sock_path,lambda path:op.apply(binary,path),MAGIC)

def stream(sock_path,apply,expected_magic):
    with tempfile.TemporaryDirectory(dir=assets) as temp,socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        payload=Path(temp)/'input'
        x=np.memmap(payload,np.complex128,'w+',shape=N)
        listener.bind(str(sock_path))
        try:
            os.chmod(sock_path,0o600);listener.listen(1)
            print('READY',flush=True)
            with listener.accept()[0] as connection:
                magic,*params=struct.unpack('=Q9d',header(connection,80))
                if magic!=expected_magic or not np.allclose(params,PARAMS,rtol=0,atol=2e-13):
                    raise ValueError('regular near role or geometry mismatch')
                connection.sendall(struct.pack('=QQ',expected_magic,N))
                previous=0
                while True:
                    opcode,seq=struct.unpack('=QQ',header(connection,16))
                    if seq!=previous+1:raise ValueError('unexpected input sequence')
                    if opcode==0:break
                    if opcode!=1:raise ValueError('strict residual requires complex128 input')
                    receive(connection,memoryview(x).cast('B'))
                    out,record=apply(payload)
                    if out.size!=N or not np.isfinite(out).all():raise ArithmeticError(record)
                    connection.sendall(struct.pack('=QQ',seq,0))
                    connection.sendall(memoryview(out).cast('B'))
                    print(seq,record,flush=True);previous=seq
        finally:
            sock_path.unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('socket',type=Path);p.add_argument('binary',type=Path);p.add_argument('tree',type=Path)
    args=p.parse_args();serve(args.socket,args.binary,args.tree)
