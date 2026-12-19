# SPDX-License-Identifier: MIT
"""Exercise the public client, SCM_RIGHTS transport and npud together on Linux."""
import ctypes as c
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

build = Path(sys.argv[1]).resolve()
lib = c.CDLL(str(build / 'test-client.so'))
ptr, size, u64 = c.c_void_p, c.c_size_t, c.c_uint64


def api(name, result, *args):
    fn = getattr(lib, 'npu_' + name)
    fn.restype, fn.argtypes = result, args
    return fn


connect = api('connect', ptr, c.c_char_p)
disconnect = api('disconnect', None, ptr)
open_fd = api('open_fd', ptr, ptr, c.c_int, c.c_uint32, ptr)
close = api('close', None, ptr)
get_caps = api('get_caps', c.c_int, ptr, ptr)
submit = api('submit', c.c_int, ptr, ptr, size, ptr, size, ptr)
wait = api('wait', c.c_int, ptr, u64, c.c_int, ptr)


def exercise(path, daemon, pool):
    for _ in range(200):
        a = connect(path)
        if a:
            break
        assert daemon.poll() is None
        time.sleep(.01)
    b = connect(path)
    assert a and b
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as legacy:
        legacy.connect(path)
        legacy.sendall(struct.pack('=III', 0x524e5055, 1, 5).ljust(104, b'\0'))
        assert struct.unpack_from('=IIi', legacy.recv(4096)) == (0x524e5055, 2, -1)

    model = os.memfd_create('test-model')
    os.write(model, b'mock dla model')
    offset = os.lseek(model, 3, os.SEEK_SET)
    opening = pool.submit(open_fd, a, model, 0, None)
    assert daemon.stdout.read(1) == b'C'
    caps = (c.c_uint32 * 8)()
    assert pool.submit(get_caps, b, caps).result(timeout=2) == 0 and caps[0] == 2
    daemon.stdin.write(b'C')
    first = opening.result(timeout=2)
    # Both opens must reuse the live instance. A second create would block.
    second = pool.submit(open_fd, a, model, 0, None).result(timeout=2)
    peer = pool.submit(open_fd, b, model, 0, None).result(timeout=2)
    assert first and second and peer and os.lseek(model, 0, os.SEEK_CUR) == offset
    src, dst = (c.c_int(os.memfd_create(name)) for name in ('src', 'dst'))
    for fd in (src, dst):
        os.ftruncate(fd.value, 4096)

    def enqueue(session):
        job = u64()
        assert submit(session, c.byref(src), 1, c.byref(dst), 1, c.byref(job)) == 0
        return job.value

    job = enqueue(first)
    assert daemon.stdout.read(1) == b'R'
    assert wait(first, job, 0, None) == -10
    assert wait(second, job, 0, None) == -2
    assert wait(peer, job, 0, None) == -2
    pending = pool.submit(wait, first, job, -1, None)
    assert pool.submit(get_caps, b, caps).result(timeout=2) == 0
    daemon.stdin.write(b'R')
    assert pending.result(timeout=2) == 0
    assert wait(first, job, 0, None) == -2

    # FIFO makes the peer job a completion barrier for all 63 earlier jobs.
    for _ in range(63):
        enqueue(first)
    assert wait(peer, enqueue(peer), 2000, None) == 0
    close(first)
    kept = enqueue(second)
    assert wait(peer, enqueue(peer), 2000, None) == 0
    assert wait(second, kept, 2000, None) == 0
    close(second)
    close(peer)
    disconnect(a)
    disconnect(b)
    for fd in (src.value, dst.value, model):
        os.close(fd)


with tempfile.TemporaryDirectory(prefix='npud-test-') as tmp, ThreadPoolExecutor(2) as threads:
    sock = os.fsencode(tmp + '/npu.sock')
    with subprocess.Popen([build / 'test-npud', '--socket', sock, '--runtime-lib',
                           build / 'mock-neuron.so'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0) as proc:
        try:
            exercise(sock, proc, threads)
            proc.terminate()
            assert proc.wait(timeout=3) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
print('PASS: test_rpc')
