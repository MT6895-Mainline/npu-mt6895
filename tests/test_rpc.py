# SPDX-License-Identifier: MIT
"""Exercise the public client, SCM_RIGHTS transport and npud together on Linux."""
import ctypes as c
import json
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
edma = api('edma_run', c.c_int, ptr, c.c_int, c.c_int, ptr, ptr)
open_graph = api('open_graph_json', ptr, ptr, c.c_char_p, size, c.c_int)
last_error = api('last_error', c.c_int, ptr)


def check_backend_validation(ctx, src, dst):
    # The daemon must reject impossible geometry before loading vendor libraries.
    def check(op, w, h, si, so, bpp, angle=0, pad=(0, 0, 0, 0), expected=-3):
        desc = (c.c_uint32 * 11)(op, w, h, si, so, bpp, angle, *pad)
        rc = edma(ctx, src, dst, c.byref(desc), None)
        assert rc == expected, (list(desc), rc)

    check(0, 64, 64, 63, 0, 1)
    check(0, 64, 64, 0, 128, 1)
    check(0, 64, 64, 128, 0, 1)
    check(0, 1 << 31, 1 << 31, 0, 0, 8)
    check(1, 64, 64, 0, 0, 1, pad=(1, 0, 0, 0))
    check(1, 10, 4, 21, 0, 2)
    check(1, 10, 4, 0, 0, 2, pad=(0, 0, 0xffffffff, 5))
    check(2, 64, 32, 64, 31, 1, 90)
    check(2, 64, 32, 0, 0, 4, 270)
    check(2, 64, 32, 0, 0, 1, 45, expected=-1)
    check(3, 64, 64, 0, 0, 10)
    check(3, 64, 32, 79, 0, 10)
    check(3, 64, 32, 0, 255, 12)
    check(3, 64, 31, 0, 0, 12, expected=-1)

    def invalid(tensor, expected, op='RELU', output=1):
        graph = dict(operator_codes=[dict(custom_code=op)], subgraphs=[dict(
            tensors=[tensor, tensor], inputs=[0], outputs=[output],
            operators=[dict(opcode_index=0, inputs=[0], outputs=[1])])])
        data = json.dumps(graph).encode()
        assert not open_graph(ctx, data, len(data), 0)
        assert last_error(ctx) == expected

    u8 = dict(type='uint8', shape=[1, 16, 16, 4], scale=.125, zero_point=128)
    invalid(u8, -1, output=2)
    invalid(dict(u8, shape=[1.5]), -1)
    invalid(dict(u8, shape=[0]), -3)
    invalid(dict(u8, shape=[65536, 65536]), -3)
    invalid(dict(u8, scale=0), -1)
    invalid(dict(u8, zero_point=256), -1)
    invalid(u8, -1, op='LOGISTIC')
    print('PASS: backend validation')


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

    check_backend_validation(a, src.value, dst.value)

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
