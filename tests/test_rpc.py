# SPDX-License-Identifier: MIT
"""Exercise the public client, SCM_RIGHTS transport and npud together on Linux."""
import ctypes as c
import errno
import fcntl
import json
import os
from pathlib import Path
import select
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


def temp_fd(name):
    if hasattr(os, 'memfd_create'):
        return os.memfd_create(name)
    with tempfile.TemporaryFile() as f:
        return os.dup(f.fileno())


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
submit = api('submit', c.c_int, ptr, ptr, size, ptr, size, ptr, ptr)
run_sync = api('run', c.c_int, ptr, ptr, size, ptr, size, ptr)
pending_job = api('pending_job', u64, ptr)
cancel = api('cancel', c.c_int, ptr, u64)
wait = api('wait', c.c_int, ptr, u64, c.c_int, ptr)
edma = api('edma_run', c.c_int, ptr, c.c_int, c.c_int, ptr, ptr)
open_graph = api('open_graph_json', ptr, ptr, c.c_char_p, size, ptr)
last_error = api('last_error', c.c_int, ptr)


UNKNOWN, DIRECT, COPY = range(3)


u32 = c.c_uint32


class BackendCaps(c.Structure):
    _fields_ = [('flags', u32), ('options', u32), ('metadata', u32)]


class Caps(c.Structure):
    _fields_ = [(k, u32) for k in ('proto_version', 'backends', 'flags', 'mdla_cores', 'mvpu_cores',
                                  'max_wg_size', 'max_io', 'max_models', 'max_sessions',
                                  'max_jobs', 'max_workers')]
    _fields_ += [(k, BackendCaps) for k in ('dla', 'tflite', 'graph', 'mvpu', 'edma')]


class Options(c.Structure):
    _fields_ = [(k, u32) for k in ('flags', 'required', 'accel', 'priority', 'boost',
                                  'duration', 'warmup', 'exec_ms', 'compile_ms', 'partitions')]
    _fields_ += [('cache', c.c_char * 128), ('compile', c.c_char * 128)]


class Tensor(c.Structure):
    _fields_ = [('bytes', u64), ('padded_bytes', u64), ('padded_dims', u32 * 8),
                ('rank', u32), ('dims', u32 * 8), ('dtype', u32), ('layout', u32),
                ('scale', c.c_float), ('zero', c.c_int32), ('flags', u32), ('reserved', u32)]


class ModelInfo(c.Structure):
    _fields_ = [(k, u32) for k in ('num_inputs', 'num_outputs', 'mode', 'backend',
                                  'requested', 'applied', 'ignored', 'vendor_priority')]
    _fields_ += [('effective', Options), ('inputs', Tensor * 16), ('outputs', Tensor * 16)]


class Profile(c.Structure):
    _fields_ = [('queue', u64), ('transfer', u64), ('execution', u64),
                ('flags', u32), ('reserved', u32)]


def check_path(ctx, session, mode):
    info = ModelInfo()
    assert get_info(session, c.byref(info)) == 0 and last_error(ctx) == 0
    assert (info.num_inputs, info.num_outputs, info.inputs[0].bytes) == (1, 1, 4096)
    assert info.mode == mode and info.backend == 1
    t = info.inputs[0]
    assert t.padded_bytes == 8192 and t.rank == 2 and t.padded_dims[:2] == [64, 128]
    assert t.flags == 0x70 and not any(t.dims) and info.outputs[0].flags == 16
    assert info.requested == (info.applied | info.ignored)
    assert info.effective.boost == 0 and info.vendor_priority == 0
    if info.requested:
        assert (info.applied, info.ignored, info.effective.priority) == (64, 128, 3)
    else:
        assert info.effective.priority == 2


def check_options(path, ctx, model):
    oversized = temp_fd('too-large')
    os.ftruncate(oversized, (256 << 20) + 1)
    assert not open_fd(ctx, oversized, 0, None) and last_error(ctx) == -3
    os.close(oversized)
    # The test runtime has no QoS setter.
    for opts in [Options(required=128, boost=80), Options(accel=2), Options(exec_ms=1)]:
        assert not open_fd(ctx, model, 0, c.byref(opts)) and last_error(ctx) == -11
    invalid = [Options(flags=4, accel=2), Options(required=128), Options(boost=101),
                 Options(warmup=33), Options(duration=60001), Options(exec_ms=60001),
                 Options(compile_ms=300001), Options(partitions=1025), Options(cache=b'/tmp'),
                 Options(cache=b'/tmp/npu-mt6895/../other')]
    for opts in invalid:
        assert not open_fd(ctx, model, 0, c.byref(opts)) and last_error(ctx) == -1
    for priority in (4, 90, 100, 110, 0xffffffff):
        bad = c.byref(Options(priority=priority))
        assert not open_fd(ctx, model, 0, bad) and last_error(ctx) == -1

    # Bypass client checks and exercise the server's length and priority checks.
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as raw:
        raw.connect(path)
        raw.settimeout(2)
        assert struct.unpack('=IIi', raw.recv(12)) == (0x524e5055, 6, 0)

        def reject(length, options, *extra_fds, expected=-1):
            head = struct.pack('=IIIIQQII', 0x524e5055, 6, 8, 0, 0, length, 0, 0)
            req = head + bytes(options)
            rights = struct.pack(f'={1 + len(extra_fds)}i', model, *extra_fds)
            raw.sendmsg([req], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)])
            assert struct.unpack_from('=IIi', raw.recv(4096)) == (0x524e5055, 6, expected)

        for opts in [*invalid, Options(priority=90)]:
            reject(c.sizeof(opts), opts)
        reject(296, bytes(295))
        reject(296, bytes(297))
        reject(0, Options())
        reject(295, Options(priority=1))
        reject(297, Options(priority=1))
        reject(296, Options(priority=1), model, expected=-4)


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

    def invalid(tensor, expected, op='RELU', output=1, opcode=0, operands=(0,)):
        graph = dict(operator_codes=[dict(custom_code=op)], subgraphs=[dict(
            tensors=[tensor, tensor], inputs=[0], outputs=[output],
            operators=[dict(opcode_index=opcode, inputs=operands, outputs=[1])])])
        data = json.dumps(graph).encode()
        assert not open_graph(ctx, data, len(data), 0)
        assert last_error(ctx) == expected

    u8 = dict(type='uint8', shape=[1, 16, 16, 4], scale=.125, zero_point=128)
    invalid(u8, -1, output=2)
    invalid(u8, -1, opcode=1)
    invalid(u8, -1, op='SUB', operands=(0, 2))
    invalid(dict(u8, shape=[1.5]), -1)
    invalid(dict(u8, shape=[0]), -3)
    invalid(dict(u8, shape=[65536, 65536]), -3)
    invalid(dict(u8, scale=0), -1)
    invalid(dict(u8, zero_point=256), -1)
    invalid(u8, -1, op='LOGISTIC')
    print('PASS: backend validation')


def connect_ready(path, daemon):
    for _ in range(200):
        a = connect(path)
        if a:
            return a
        assert daemon.poll() is None
        time.sleep(.01)
    raise AssertionError("daemon did not become ready")


def exercise(path, daemon, pool, forced, workers):
    assert not connect(b'x' * 108) and c.get_errno() == errno.ENAMETOOLONG
    a = connect_ready(path, daemon)
    b = connect(path)
    assert a and b
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as legacy:
        legacy.connect(path)
        assert struct.unpack('=IIi', legacy.recv(12)) == (0x524e5055, 6, 0)
        for version, length in [(1, 104), (2, 104), (2, 336), (3, 336), (4, 336), (5, 336), (6, 39), (6, 41), (6, 353)]:
            req = struct.pack('=III', 0x524e5055, version, 7)
            legacy.sendall(req.ljust(length, b'\0'))
            reply = legacy.recv(4096)
            assert len(reply) == 16 and struct.unpack_from('=IIi', reply) == (0x524e5055, 6, -1)
        legacy.sendall(struct.pack('=III', 0x524e5055, 6, 7).ljust(40, b'\0'))
        assert len(legacy.recv(4096)) == 120

    model = temp_fd('test-model')
    os.write(model, b'mock dla model')
    offset = os.lseek(model, 3, os.SEEK_SET)
    check_options(path, a, model)
    opts = c.byref(Options(priority=3, boost=80)) if not forced else None
    opening = pool.submit(open_fd, a, model, 0, opts)
    assert daemon.stdout.read(1) == b'C'
    caps = Caps()
    assert pool.submit(get_caps, b, c.byref(caps)).result(timeout=2) == 0
    assert caps.proto_version == 6 and caps.max_io == 16
    assert (caps.max_models, caps.max_sessions, caps.max_jobs, caps.max_workers) == (64, 64, 64, workers)
    assert caps.backends & 1 and caps.dla.flags & 0xe0 == 0xe0
    assert not caps.dla.options & 128 and caps.dla.options & 64 and caps.dla.metadata == 0x70
    # A different key in the same backend can compile while the first
    # create call is blocked. The last release must not hold the registry.
    extra_model = temp_fd('independent')
    os.write(extra_model, b'L slow release')
    loading = pool.submit(open_fd, b, extra_model, 0, opts)
    assert select.select([daemon.stdout], [], [], 2)[0] and daemon.stdout.read(1) == b'C'
    matching_ctx = connect(path)
    assert matching_ctx
    matching = pool.submit(open_fd, matching_ctx, model, 0, opts)
    daemon.stdin.write(b'CC')
    first = opening.result(timeout=2)
    shared = matching.result(timeout=2)
    assert shared
    close(shared)
    disconnect(matching_ctx)
    independent = loading.result(timeout=2)
    assert independent
    releasing = pool.submit(close, independent)
    assert daemon.stdout.read(1) == b'F'
    second = pool.submit(open_fd, a, model, 0, opts).result(timeout=2)
    daemon.stdin.write(b'F')
    releasing.result(timeout=2)
    os.close(extra_model)
    # Another connection must reuse the same live instance.
    peer = pool.submit(open_fd, b, model, 0, opts).result(timeout=2)
    assert first and second and peer and os.lseek(model, 0, os.SEEK_CUR) == offset
    assert last_error(a) == 0
    if hasattr(os, 'memfd_create'):
        for immutable in (True, False):
            source = os.memfd_create("sealed-test", os.MFD_ALLOW_SEALING)
            os.write(source, b'S immutable model' if immutable else b'W writable model')
            seals = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
            fcntl.fcntl(source, fcntl.F_ADD_SEALS, seals | (fcntl.F_SEAL_WRITE if immutable else 0))
            daemon.stdin.write(b'C')
            live = open_fd(a, source, 0, opts)
            assert live and daemon.stdout.read(1) == b'C'
            shared = pool.submit(open_fd, b, source, 0, opts).result(timeout=2)
            assert shared and os.lseek(source, 0, os.SEEK_CUR) == os.fstat(source).st_size
            os.close(source)
            close(live)
            check_path(b, shared, COPY if forced else UNKNOWN)
            close(shared)
    # Matching format, size and options still require identical contents.
    different = temp_fd("other-content")
    os.write(different, b'x' * os.fstat(model).st_size)
    daemon.stdin.write(b'C')
    other_session = open_fd(b, different, 0, opts)
    assert other_session and daemon.stdout.read(1) == b'C'
    close(other_session)
    os.close(different)
    # Two NO_CACHE opens must each create a fresh instance even while both live.
    private = []
    for _ in range(2):
        daemon.stdin.write(b'C')
        private.append(open_fd(a, model, 0, c.byref(Options(flags=16))))
        assert private[-1] and daemon.stdout.read(1) == b'C'
    close(private.pop())
    independent = private.pop()
    fd = c.c_int()
    assert alloc(a, 0, c.byref(fd)) == last_error(a) == -3 and fd.value == -1
    assert alloc(a, 4096, None) == last_error(a) == -1
    assert alloc(a, 4096, c.byref(fd)) == last_error(a) == -5  # /dev/null heap
    check_path(a, first, COPY if forced else UNKNOWN)
    assert get_info(first, None) == last_error(a) == -1
    check_path(b, peer, COPY if forced else UNKNOWN)
    assert last_error(a) == -1
    check_path(a, second, COPY if forced else UNKNOWN)

    # The limit counts three shared handles and one private handle across clients.
    extra = [open_fd(a, model, 0, opts) for _ in range(caps.max_sessions - 4)]
    assert all(extra)
    assert not open_fd(b, model, 0, opts) and last_error(b) == -8
    close(extra.pop())
    extra.append(open_fd(b, model, 0, opts))
    assert extra[-1] and last_error(b) == 0
    for session in extra:
        close(session)
    src, dst, other = (c.c_int(temp_fd(name)) for name in ('src', 'dst', 'other'))
    for fd in (src, dst, other):
        os.ftruncate(fd.value, 4096)

    check_backend_validation(a, src.value, dst.value)
    # Both tensors have logical size 4096 and require 8192 bytes of storage.
    os.ftruncate(dst.value, 8192)
    assert run_sync(first, c.byref(src), 1, c.byref(dst), 1, None) == -3
    os.ftruncate(src.value, 8192)
    assert submit(first, c.byref(src), 1, c.byref(other), 1, c.byref(u64()), None) == -3
    os.ftruncate(other.value, 8192)

    def enqueue(session, event=None, output=dst):
        job = u64()
        assert submit(session, c.byref(src), 1, c.byref(output), 1, c.byref(job), event) == 0
        return job.value

    ready, dropped = c.c_int(), c.c_int()
    job = enqueue(first, c.byref(ready))
    assert daemon.stdout.read(1) == b'R'
    assert wait(first, job, 0, None) == -10
    assert wait(second, job, 0, None) == -2
    assert wait(peer, job, 0, None) == -2
    assert cancel(first, job) == -6
    queued = enqueue(second, c.byref(dropped))
    assert cancel(first, queued) == -2 and cancel(peer, queued) == -2
    # The shared model is stalled. A lower-priority private instance must
    # reach the vendor runtime while the shared job remains cancelable.
    parallel = enqueue(independent, output=other)
    if workers == 2:
        assert select.select([daemon.stdout], [], [], 2)[0]
        assert daemon.stdout.read(1) == b'R'
        assert cancel(independent, parallel) == -6
    else:
        assert cancel(independent, parallel) == 0
        assert wait(independent, parallel, 0, None) == -12
    with select.epoll() as poll:
        poll.register(ready.value, select.EPOLLIN)
        poll.register(dropped.value, select.EPOLLIN)
        assert not poll.poll(0)
        assert cancel(second, queued) == 0
        assert poll.poll(1) == [(dropped.value, select.EPOLLIN)]
        assert os.read(dropped.value, 8) == struct.pack('=Q', 1)
        assert not poll.poll(0)
        assert cancel(second, queued) == -13
        assert wait(second, queued, 0, None) == -12 and last_error(a) == -12
        assert wait(second, queued, 0, None) == -2
    os.close(dropped.value)
    profile = Profile()
    pending = pool.submit(wait, first, job, -1, c.byref(profile))
    assert pool.submit(get_caps, b, c.byref(caps)).result(timeout=2) == 0
    daemon.stdin.write(b'R' * workers)
    assert pending.result(timeout=2) == 0
    if workers == 2:
        assert wait(independent, parallel, 2000, None) == 0
    close(independent)
    print(f'PASS: {workers} inference worker(s), shared model serialization')
    assert profile.flags == (7 if forced else 15) and profile.execution > 0
    assert os.read(ready.value, 8) == struct.pack('=Q', 1)
    os.close(ready.value)
    assert cancel(first, job) == -2
    check_path(a, first, COPY if forced else DIRECT)
    check_path(b, peer, COPY if forced else DIRECT)
    assert wait(first, job, 0, None) == -2

    # FIFO makes the peer job a completion barrier for all 63 earlier jobs.
    for _ in range(caps.max_jobs - 1):
        enqueue(first)
    final = enqueue(peer)
    assert submit(first, c.byref(src), 1, c.byref(dst), 1, c.byref(u64()), None) == -8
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
    for fd in (src.value, dst.value, other.value, model):
        os.close(fd)


def exercise_recovery(path, daemon, pool):
    ctx = connect_ready(path, daemon)
    clients = [connect(path) for _ in range(31)]
    assert all(clients)
    assert not connect(path) and c.get_errno() == errno.EBUSY
    for client in clients:
        disconnect(client)

    model, src, dst = [temp_fd(k) for k in ('model', 'in', 'out')]
    os.write(model, b'X needs copy')
    for fd in (src, dst):
        os.ftruncate(fd, 8192)
    i, o = c.c_int(src), c.c_int(dst)
    daemon.stdin.write(b'C')
    s = open_fd(ctx, model, 0, None)
    assert s and daemon.stdout.read(1) == b'C'
    # A stuck backend must not make synchronous calls wait forever or
    # let another job use the model before the first completes.
    waiting = pool.submit(run_sync, s, c.byref(i), 1, c.byref(o), 1, None)
    assert daemon.stdout.read(1) == b'R'
    assert waiting.result(timeout=2) == -10
    job = pending_job(s)
    assert job and cancel(s, job) == -6
    assert run_sync(s, c.byref(i), 1, c.byref(o), 1, None) == -6
    assert wait(s, job, -1, None) == -10 and pending_job(s) == job
    queued, event = u64(), c.c_int()
    assert submit(s, c.byref(i), 1, c.byref(o), 1, c.byref(queued), c.byref(event)) == 0
    assert select.select([event.value], [], [], 2)[0]
    assert wait(s, queued.value, 0, None) == -14
    os.close(event.value)
    daemon.stdin.write(b'R')
    assert wait(s, job, -1, None) == 0 and not pending_job(s)
    check_path(ctx, s, COPY)

    # The first model's FD fallback must not disable the second model's probe.
    os.pwrite(model, b'D direct fd ', 0)
    daemon.stdin.write(b'C')
    direct = open_fd(ctx, model, 0, None)
    assert direct and daemon.stdout.read(1) == b'C'
    check_path(ctx, direct, UNKNOWN)
    daemon.stdin.write(b'R')
    assert run_sync(direct, c.byref(i), 1, c.byref(o), 1, None) == 0
    assert daemon.stdout.read(1) == b'R'
    check_path(ctx, direct, DIRECT)
    check_path(ctx, s, COPY)
    close(direct)
    close(s)
    disconnect(ctx)
    for fd in (model, src, dst):
        os.close(fd)
    print('PASS: admission, bounded waits, queue expiry, per-model DMA-BUF mode')


def run(tmp, threads, forced=False, workers=None, recovery=False):
    sock = os.fsencode(tmp + '/npu.sock')
    args = ['--no-dmabuf-fd'] if forced else []
    if recovery:
        args.extend(['--job-timeout-ms', '150'])
    if workers is not None:
        args.extend(['--workers', str(workers)])
    with subprocess.Popen([build / 'test-npud', '--socket', sock, '--runtime-lib',
                           build / 'mock-neuron.so', '--dma-heap', '/dev/null', *args],
                          stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0) as proc:
        try:
            if recovery:
                exercise_recovery(sock, proc, threads)
            else:
                exercise(sock, proc, threads, forced, workers or 2)
            proc.terminate()
            assert proc.wait(timeout=3) == 0
        finally:
            if proc.poll() is None:
                proc.kill()


with tempfile.TemporaryDirectory(prefix='npud-test-') as tmp, ThreadPoolExecutor(3) as threads:
    for bad in ['0', '-1', '2bad', '65']:
        proc = subprocess.run([build / 'test-npud', '--workers', bad, '--socket', tmp + '/bad'],
                              stderr=subprocess.PIPE, timeout=2)
        assert proc.returncode == 2
    run(tmp, threads)
    run(tmp, threads, forced=True)
    run(tmp, threads, workers=1)
    run(tmp, threads, workers=1, recovery=True)
print('PASS: test_rpc')
