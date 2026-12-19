# SPDX-License-Identifier: MIT
"""Exercise the public client, SCM_RIGHTS transport and npud together on Linux."""
import ctypes as c
import errno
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
lib = c.CDLL(str(build / 'test-client.so'), use_errno=True)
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
get_info = api('get_info', c.c_int, ptr, ptr)
alloc = api('alloc_dmabuf', c.c_int, ptr, size, ptr)
submit = api('submit', c.c_int, ptr, ptr, size, ptr, size, ptr)
wait = api('wait', c.c_int, ptr, u64, c.c_int, ptr)
edma = api('edma_run', c.c_int, ptr, c.c_int, c.c_int, ptr, ptr)
open_graph = api('open_graph_json', ptr, ptr, c.c_char_p, size, c.c_int)
last_error = api('last_error', c.c_int, ptr)


UNKNOWN, DIRECT, COPY = range(3)


class ModelInfo(c.Structure):
    _fields_ = [('num_inputs', c.c_uint32), ('num_outputs', c.c_uint32),
                ('mode', c.c_uint32),
                ('tensors', c.c_uint64 * (32 * 9))]


def check_path(ctx, session, mode):
    info = ModelInfo()
    assert get_info(session, c.byref(info)) == 0 and last_error(ctx) == 0
    assert (info.num_inputs, info.num_outputs, info.tensors[0]) == (1, 1, 4096)
    assert info.mode == mode


def check_options(path, ctx, model):
    # Public options have nine uint32 fields followed by two 128-byte strings.
    for priority in (4, 90, 100, 110, 0xffffffff):
        bad = (c.c_uint32 * 73)(0, 0, priority)
        assert not open_fd(ctx, model, 0, bad) and last_error(ctx) == -1

    # Bypass client checks and exercise the server's length and priority checks.
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as raw:
        raw.connect(path)
        raw.settimeout(2)

        def reject(length, priority, *extra_fds, expected=-1):
            head = struct.pack('=IIIIQQII', 0x524e5055, 3, 8, 0, 0, length, 0, 0)
            req = (head + struct.pack('=III', 0, 0, priority)).ljust(336, b'\0')
            rights = struct.pack(f'={1 + len(extra_fds)}i', model, *extra_fds)
            raw.sendmsg([req], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)])
            assert struct.unpack_from('=IIi', raw.recv(4096)) == (0x524e5055, 3, expected)

        reject(292, 90)
        reject(291, 1)
        reject(293, 1)
        reject(292, 1, model, expected=-4)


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


def exercise(path, daemon, pool, forced):
    assert not connect(b'x' * 108) and c.get_errno() == errno.ENAMETOOLONG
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
        for version, length in [(1, 104), (2, 104), (2, 336), (3, 335)]:
            req = struct.pack('=III', 0x524e5055, version, 7)
            legacy.sendall(req.ljust(length, b'\0'))
            assert struct.unpack_from('=IIi', legacy.recv(4096)) == (0x524e5055, 3, -1)

    model = os.memfd_create('test-model')
    os.write(model, b'mock dla model')
    offset = os.lseek(model, 3, os.SEEK_SET)
    check_options(path, a, model)
    opts = (c.c_uint32 * 73)(0, 0, 3, 80) if not forced else None
    opening = pool.submit(open_fd, a, model, 0, opts)
    assert daemon.stdout.read(1) == b'C'
    caps = (c.c_uint32 * 10)()
    assert pool.submit(get_caps, b, caps).result(timeout=2) == 0
    assert caps[0] == 3 and caps[6:] == [16, 64, 64, 64]
    daemon.stdin.write(b'C')
    first = opening.result(timeout=2)
    # Both opens must reuse the live instance. A second create would block.
    second = pool.submit(open_fd, a, model, 0, opts).result(timeout=2)
    peer = pool.submit(open_fd, b, model, 0, opts).result(timeout=2)
    assert first and second and peer and os.lseek(model, 0, os.SEEK_CUR) == offset
    assert last_error(a) == 0
    fd = c.c_int()
    assert alloc(a, 0, c.byref(fd)) == last_error(a) == -3 and fd.value == -1
    assert alloc(a, 4096, None) == last_error(a) == -1
    assert alloc(a, 4096, c.byref(fd)) == last_error(a) == -5  # /dev/null heap
    check_path(a, first, COPY if forced else UNKNOWN)
    assert get_info(first, None) == last_error(a) == -1
    check_path(b, peer, COPY if forced else UNKNOWN)
    assert last_error(a) == -1
    check_path(a, second, COPY if forced else UNKNOWN)

    # Sessions share one model. The 64-session limit applies across connections.
    extra = [open_fd(a, model, 0, opts) for _ in range(caps[8] - 3)]
    assert all(extra)
    assert not open_fd(b, model, 0, opts) and last_error(b) == -8
    close(extra.pop())
    extra.append(open_fd(b, model, 0, opts))
    assert extra[-1] and last_error(b) == 0
    for session in extra:
        close(session)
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
    check_path(a, first, COPY if forced else DIRECT)
    check_path(b, peer, COPY if forced else DIRECT)
    assert wait(first, job, 0, None) == -2

    # FIFO makes the peer job a completion barrier for all 63 earlier jobs.
    for _ in range(caps[9] - 1):
        enqueue(first)
    final = enqueue(peer)
    assert submit(first, c.byref(src), 1, c.byref(dst), 1, c.byref(u64())) == -8
    assert wait(peer, final, 2000, None) == 0
    close(first)
    assert last_error(a) == 0
    kept = enqueue(second)
    assert wait(peer, enqueue(peer), 2000, None) == 0
    assert wait(second, kept, 2000, None) == 0
    close(second)
    close(peer)
    disconnect(a)
    disconnect(b)
    for fd in (src.value, dst.value, model):
        os.close(fd)


def run(tmp, threads, forced):
    sock = os.fsencode(tmp + '/npu.sock')
    args = ['--no-dmabuf-fd'] if forced else []
    with subprocess.Popen([build / 'test-npud', '--socket', sock, '--runtime-lib',
                           build / 'mock-neuron.so', '--dma-heap', '/dev/null', *args],
                          stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0) as proc:
        try:
            exercise(sock, proc, threads, forced)
            proc.terminate()
            assert proc.wait(timeout=3) == 0
        finally:
            if proc.poll() is None:
                proc.kill()


with tempfile.TemporaryDirectory(prefix='npud-test-') as tmp, ThreadPoolExecutor(2) as threads:
    run(tmp, threads, forced=False)
    run(tmp, threads, forced=True)
print('PASS: test_rpc')
