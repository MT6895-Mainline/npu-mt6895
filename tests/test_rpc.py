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
from contextlib import contextmanager

build = Path(sys.argv[1]).resolve()
os.environ.pop('NPU_MVPU_SOCK', None)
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
dla_open_fd = api('dla_open_fd', ptr, ptr, c.c_int, ptr)
dla_inference = api('dla_inference', ptr, ptr)
dla_close = api('dla_close', None, ptr)
get_caps = api('get_caps', c.c_int, ptr, ptr)
get_info = api('get_info', c.c_int, ptr, ptr)
alloc = api('alloc_dmabuf', c.c_int, ptr, size, ptr)
submit = api('submit', c.c_int, ptr, ptr, size, ptr, size, ptr, ptr)
run_sync = api('run', c.c_int, ptr, ptr, size, ptr, size, ptr)
pending_job = api('pending_job', u64, ptr)
cancel = api('cancel', c.c_int, ptr, u64)
wait = api('wait', c.c_int, ptr, u64, c.c_int, ptr)
edma = api('edma_run', c.c_int, ptr, c.c_int, c.c_int, ptr, ptr)
open_graph = api('graph_compile_json', ptr, ptr, c.c_char_p, size, ptr)
cl_build = api('cl_build', ptr, ptr, c.c_char_p, c.c_char_p)
cl_run = api('cl_run', c.c_int, ptr, ptr, ptr)
cl_release = api('cl_release', None, ptr)
last_error = api('last_error', c.c_int, ptr)


class DlaModel:
    def __init__(self, handle):
        self.handle = handle
        self._as_parameter_ = ptr(dla_inference(handle))
        assert self._as_parameter_.value


def open_fd(ctx, fd, opts):
    model = dla_open_fd(ctx, fd, opts)
    return DlaModel(model) if model else None


def close(model):
    dla_close(model.handle)


UNKNOWN, DIRECT, COPY = range(3)
PROTOCOL = 7
NO_CACHE, LOW_LATENCY, PRIORITY, BOOST_HINT, COMPILE_OPTS = (1 << i for i in range(5))


u32 = c.c_uint32


class BackendCaps(c.Structure):
    _fields_ = [('flags', u32), ('options', u32), ('metadata', u32)]


class Caps(c.Structure):
    _fields_ = [(k, u32) for k in ('proto_version', 'backends', 'flags', 'mdla_cores', 'mvpu_cores',
                                  'max_wg_size', 'max_io', 'max_models', 'max_sessions',
                                  'max_jobs', 'max_workers')]
    _fields_ += [(k, BackendCaps) for k in ('dla', 'graph', 'mvpu', 'edma')]


class Options(c.Structure):
    _fields_ = [(k, u32) for k in ('flags', 'required', 'priority', 'boost')]
    _fields_ += [('compile_opts', c.c_char * 128)]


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
        assert (info.applied, info.ignored, info.effective.priority) == (PRIORITY, BOOST_HINT, 3)
    else:
        assert info.effective.priority == 2


def check_options(path, ctx, model):
    oversized = temp_fd('too-large')
    os.ftruncate(oversized, (256 << 20) + 1)
    assert not open_fd(ctx, oversized, None) and last_error(ctx) == -3
    os.close(oversized)
    tflite = temp_fd('uncompiled')
    os.write(tflite, b'1234TFL3model')
    assert not open_fd(ctx, tflite, None) and last_error(ctx) == -11
    os.close(tflite)
    # The test runtime has no QoS setter.
    for opts in [Options(required=BOOST_HINT, boost=80),
                 Options(required=LOW_LATENCY, flags=LOW_LATENCY),
                 Options(required=COMPILE_OPTS, compile_opts=b'graph-only')]:
        assert not open_fd(ctx, model, c.byref(opts)) and last_error(ctx) == -11
    invalid = [Options(flags=PRIORITY), Options(flags=1 << 31), Options(required=BOOST_HINT),
               Options(boost=101), Options(compile_opts=b'x' * 128)]
    for opts in invalid:
        assert not open_fd(ctx, model, c.byref(opts)) and last_error(ctx) == -1
    for priority in (4, 90, 100, 110, 0xffffffff):
        bad = c.byref(Options(priority=priority))
        assert not open_fd(ctx, model, bad) and last_error(ctx) == -1

    # Bypass client checks and exercise the server's length and priority checks.
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as raw:
        raw.connect(path)
        raw.settimeout(2)
        assert struct.unpack('=IIi', raw.recv(12)) == (0x524e5055, PROTOCOL, 0)

        def reject(length, options, *extra_fds, expected=-1):
            head = struct.pack('=IIIIQQII', 0x524e5055, PROTOCOL, 8, length, 0, 0, 0, 0)
            req = head + bytes(options)
            rights = struct.pack(f'={1 + len(extra_fds)}i', model, *extra_fds)
            raw.sendmsg([req], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)])
            assert struct.unpack_from('=IIi', raw.recv(4096)) == (0x524e5055, PROTOCOL, expected)

        for opts in [*invalid, Options(priority=90)]:
            reject(c.sizeof(opts), opts)
        size = c.sizeof(Options)
        assert size == 144
        reject(size, bytes(size - 1))
        reject(size, bytes(size + 1))
        reject(0, Options())
        reject(size - 1, Options(priority=1))
        reject(size + 1, Options(priority=1))
        reject(size, Options(priority=1), model, expected=-4)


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

    def invalid(tensor, expected, op='RELU', output=1, opcode=0, operands=(0,), **attrs):
        graph = dict(operator_codes=[dict(custom_code=op)], subgraphs=[dict(
            tensors=[tensor, tensor], inputs=[0], outputs=[output],
            operators=[dict(opcode_index=opcode, inputs=operands, outputs=[1], **attrs)])])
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
    invalid(u8, -1, op='ADD', operands=(0,))
    invalid(u8, -11, op='SOFTMAX', beta=2)
    invalid(u8, -11, op='ADD', operands=(0, 0), builtin_options={'activation': 'RELU'})
    invalid(dict(u8, buffer=1), -11)
    invalid(dict(u8, data=[1, 2]), -11)
    for name in ('CONV_2D', 'DEPTHWISE_CONV_2D', 'AVERAGE_POOL_2D', 'MAX_POOL_2D'):
        invalid(u8, -11, op=name)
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
        assert struct.unpack('=IIi', legacy.recv(12)) == (0x524e5055, PROTOCOL, 0)
        for version, length in [(PROTOCOL - 1, 40), (PROTOCOL, 39), (PROTOCOL, 41), (PROTOCOL, 353)]:
            req = struct.pack('=III', 0x524e5055, version, 7)
            legacy.sendall(req.ljust(length, b'\0'))
            reply = legacy.recv(4096)
            assert len(reply) == 16 and struct.unpack_from('=IIi', reply) == (0x524e5055, PROTOCOL, -1)
        legacy.sendall(struct.pack('=III', 0x524e5055, PROTOCOL, 7).ljust(40, b'\0'))
        assert len(legacy.recv(4096)) == 16 + c.sizeof(Caps)

    model = temp_fd('test-model')
    os.write(model, b'mock dla model')
    offset = os.lseek(model, 3, os.SEEK_SET)
    check_options(path, a, model)
    opts = c.byref(Options(priority=3, boost=80)) if not forced else None
    opening = pool.submit(open_fd, a, model, opts)
    assert daemon.stdout.read(1) == b'C'
    caps = Caps()
    assert pool.submit(get_caps, b, c.byref(caps)).result(timeout=2) == 0
    assert caps.proto_version == PROTOCOL and caps.max_io == 16
    assert (caps.max_models, caps.max_sessions, caps.max_jobs, caps.max_workers) == (64, 64, 64, workers)
    assert caps.backends & 1 and caps.dla.flags & 0xe0 == 0xe0
    assert caps.dla.options == (NO_CACHE | PRIORITY) and caps.dla.metadata == 0x70
    # A different key in the same backend can compile while the first
    # create call is blocked. The last release must not hold the registry.
    extra_model = temp_fd('independent')
    os.write(extra_model, b'L slow release')
    loading = pool.submit(open_fd, b, extra_model, opts)
    assert select.select([daemon.stdout], [], [], 2)[0] and daemon.stdout.read(1) == b'C'
    matching_ctx = connect(path)
    assert matching_ctx
    matching = pool.submit(open_fd, matching_ctx, model, opts)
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
    second = pool.submit(open_fd, a, model, opts).result(timeout=2)
    daemon.stdin.write(b'F')
    releasing.result(timeout=2)
    os.close(extra_model)
    # Another connection must reuse the same live instance.
    peer = pool.submit(open_fd, b, model, opts).result(timeout=2)
    assert first and second and peer and os.lseek(model, 0, os.SEEK_CUR) == offset
    assert last_error(a) == 0
    if hasattr(os, 'memfd_create'):
        for immutable in (True, False):
            source = os.memfd_create("sealed-test", os.MFD_ALLOW_SEALING)
            os.write(source, b'S immutable model' if immutable else b'W writable model')
            seals = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
            fcntl.fcntl(source, fcntl.F_ADD_SEALS, seals | (fcntl.F_SEAL_WRITE if immutable else 0))
            daemon.stdin.write(b'C')
            live = open_fd(a, source, opts)
            assert live and daemon.stdout.read(1) == b'C'
            shared = pool.submit(open_fd, b, source, opts).result(timeout=2)
            assert shared and os.lseek(source, 0, os.SEEK_CUR) == os.fstat(source).st_size
            os.close(source)
            close(live)
            check_path(b, shared, COPY if forced else UNKNOWN)
            close(shared)
    # Matching format, size and options still require identical contents.
    different = temp_fd("other-content")
    os.write(different, b'x' * os.fstat(model).st_size)
    daemon.stdin.write(b'C')
    other_session = open_fd(b, different, opts)
    assert other_session and daemon.stdout.read(1) == b'C'
    close(other_session)
    os.close(different)
    # Two NO_CACHE opens must each create a fresh instance even while both live.
    private = []
    for _ in range(2):
        daemon.stdin.write(b'C')
        private.append(open_fd(a, model, c.byref(Options(flags=NO_CACHE))))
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
    extra = [open_fd(a, model, opts) for _ in range(caps.max_sessions - 4)]
    assert all(extra)
    assert not open_fd(b, model, opts) and last_error(b) == -8
    close(extra.pop())
    extra.append(open_fd(b, model, opts))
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
    # Close the only handle while running.
    # The job owns the model until cleanup, which must precede eventfd.
    os.pwrite(model, b'L release after run', 0)
    daemon.stdin.write(b'C')
    held = open_fd(a, model, None)
    assert held and daemon.stdout.read(1) == b'C'
    finished = c.c_int()
    enqueue(held, c.byref(finished))
    assert daemon.stdout.read(1) == b'R'
    pool.submit(close, held).result(timeout=2)
    assert not select.select([daemon.stdout, finished.value], [], [], 0)[0]
    daemon.stdin.write(b'R')
    assert daemon.stdout.read(1) == b'F'
    assert not select.select([finished.value], [], [], 0)[0]
    daemon.stdin.write(b'F')
    assert select.select([finished.value], [], [], 2)[0]
    os.close(finished.value)
    print('PASS: detached inference retains the model until completion')
    # A peer can also disappear without releasing its handle.
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as raw:
        raw.connect(path)
        raw.settimeout(2)
        assert struct.unpack('=IIi', raw.recv(12)) == (0x524e5055, PROTOCOL, 0)
        daemon.stdin.write(b'C')
        req = struct.pack('=IIIIQQII', 0x524e5055, PROTOCOL, 8, 0, 0, 0, 0, 0)
        raw.sendmsg([req], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack('i', model))])
        assert struct.unpack_from('=IIi', raw.recv(4096)) == (0x524e5055, PROTOCOL, 0)
        assert daemon.stdout.read(1) == b'C'
    assert daemon.stdout.read(1) == b'F'
    daemon.stdin.write(b'F')
    disconnect(a)
    disconnect(b)
    for fd in (src.value, dst.value, other.value, model):
        os.close(fd)


class ClBuffer(c.Structure):
    _fields_ = [('fd', c.c_int), ('mode', u32), ('offset', u64), ('bytes', u64)]


class Launch(c.Structure):
    _fields_ = [('dim', u32), ('gsz', u32 * 3), ('num_buffers', u32),
                ('buffers', ClBuffer * 16), ('num_scalars', u32),
                ('scalars', u32 * 8), ('repeat', u32)]


@contextmanager
def mvpu_service(mvpu_sock):
    with subprocess.Popen([build / 'test-mvpud', '--socket', mvpu_sock,
                           '--mvpu-lib', build / 'mock-mvpu.so']) as mvpu:
        try:
            for _ in range(200):
                if os.path.exists(mvpu_sock):
                    yield
                    return
                assert mvpu.poll() is None
                time.sleep(.01)
            raise AssertionError('mvpud did not become ready')
        finally:
            mvpu.terminate()
            assert mvpu.wait(timeout=3) == 0


def exercise_mvpu_restart(ctx, mvpu_sock):
    caps = Caps()
    launch = Launch(dim=1, gsz=(1, 0, 0))
    source = b'__kernel void ping(void) {}'

    def build_ping():
        kernel = cl_build(ctx, b'ping', source)
        assert kernel and cl_run(kernel, c.byref(launch), None) == 0
        return kernel

    with mvpu_service(mvpu_sock):
        old = build_ping()
    # mvpud restarts its ID sequence at 1. Neither RUN nor CLOSE on
    # an old handle may reach a fresh kernel with the same numeric ID.
    for query_first in (True, False):
        with mvpu_service(mvpu_sock):
            if query_first:
                assert get_caps(ctx, c.byref(caps)) == 0 and caps.backends & 2
            new = build_ping()
            assert cl_run(old, c.byref(launch), None) == -2
            cl_release(old)
            assert last_error(ctx) == -2
            assert cl_run(new, c.byref(launch), None) == 0
            old = new
    # A failed launch must not be replayed. Future discovery and build
    # calls can reconnect even if the service was initially unavailable.
    assert cl_run(old, c.byref(launch), None) == -9
    assert get_caps(ctx, c.byref(caps)) == 0 and not caps.backends & 2
    assert not cl_build(ctx, b'ping', source) and last_error(ctx) == -11
    with mvpu_service(mvpu_sock):
        new = build_ping()
        cl_release(old)
        assert last_error(ctx) == -2
        assert cl_run(new, c.byref(launch), None) == 0
        cl_release(new)
        assert last_error(ctx) == 0
    print('PASS: MVPU restart, discovery, direct rebuild and stale kernel ID isolation')


def exercise_parallel(path, daemon, pool):
    ctx = connect_ready(path, daemon)
    mvpu_sock = os.path.join(os.path.dirname(path), b'mvpu.sock')
    model, src, dst = [temp_fd(name) for name in ('parallel', 'src', 'dst')]
    os.write(model, b'parallel dla model')
    for fd in (src, dst):
        os.ftruncate(fd, 8192)
    daemon.stdin.write(b'C')
    dla = open_fd(ctx, model, None)
    assert dla and daemon.stdout.read(1) == b'C'
    with mvpu_service(mvpu_sock):
        caps = Caps()
        assert get_caps(ctx, c.byref(caps)) == 0 and caps.backends & 2
        source = b'__kernel void ping(void) {}'
        assert not cl_build(ctx, b'unknown', source) and last_error(ctx) == -7
        kernel = cl_build(ctx, b'ping', source)
        assert kernel
        # Neither a zero ID nor another connection's kernel can be closed.
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as peer:
            peer.connect(mvpu_sock)
            peer.settimeout(2)
            assert struct.unpack('=IIi', peer.recv(12)) == (0x524e5055, PROTOCOL, 0)
            for sid in (0, 1):
                peer.sendall(struct.pack('=IIIIQQII', 0x524e5055, PROTOCOL, 4, 0, sid, 0, 0, 0))
                assert struct.unpack('=IIiI', peer.recv(4096)) == (0x524e5055, PROTOCOL, -2, 4)
        # Each daemon issued ID 1. The synchronous call owns the npud
        # stream until its runtime checkpoint is released below.
        pending = pool.submit(run_sync, dla, c.byref(c.c_int(src)), 1,
                              c.byref(c.c_int(dst)), 1, None)
        assert daemon.stdout.read(1) == b'R'
        try:
            launch = Launch(dim=1, gsz=(1, 0, 0))
            profile = Profile()
            call = pool.submit(cl_run, kernel, c.byref(launch), c.byref(profile))
            assert call.result(timeout=2) == 0 and profile.flags == 7
            assert not pending.done()
            pool.submit(cl_release, kernel).result(timeout=2)
            assert last_error(ctx) == 0 and not pending.done()
        finally:
            daemon.stdin.write(b'R')
        assert pending.result(timeout=2) == 0
        check_path(ctx, dla, DIRECT)
        print('PASS: MVPU launch and release during blocked DLA run on one context')
    exercise_mvpu_restart(ctx, mvpu_sock)
    check_path(ctx, dla, DIRECT)
    close(dla)
    disconnect(ctx)
    for fd in (model, src, dst):
        os.close(fd)


def exercise_enqueue(daemon, handle, inputs, outputs, depth):
    def enqueue(mode):
        os.pwrite(inputs[0], mode, 1)
        job, event = u64(), c.c_int()
        assert submit(handle, inputs, 2, outputs, 2, c.byref(job), c.byref(event)) == 0
        return job.value, event.value

    def collect(job, event, expected):
        assert select.select([event], [], [], 2)[0]
        assert os.read(event, 8) == struct.pack('Q', 1)
        os.close(event)
        profile = Profile()
        assert wait(handle, job, 0, c.byref(profile)) == expected
        if not expected:
            assert profile.flags == 15 and not profile.transfer

    # Neither a rejected request nor a callback error may be replayed.
    for mode in (b'R', b'E'):
        collect(*enqueue(mode), -7)
    job, event = enqueue(b'I')
    assert daemon.stdout.read(1) == b'I'
    assert wait(handle, job, 0, None) == -10 and cancel(handle, job) == -6
    assert not select.select([event], [], [], 0)[0]
    daemon.stdin.write(b'I')
    collect(job, event, 0)

    # Hold every native completion. Use distinct outputs and vendor ID zero
    # for every request, then drop the model before the callbacks arrive.
    pending = []
    for _ in range(depth):
        out = (c.c_int * 2)(temp_fd('sum'), temp_fd('product'))
        for fd in out:
            os.ftruncate(fd, 4096)
        job, event = u64(), c.c_int()
        os.pwrite(inputs[0], b'Q', 1)
        assert submit(handle, inputs, 2, out, 2, c.byref(job), c.byref(event)) == 0
        assert daemon.stdout.read(1) == b'Q'
        assert cancel(handle, job.value) == -6 and wait(handle, job.value, 0, None) == -10
        pending.append((event.value, out))
    job, event = enqueue(b'Q')
    assert cancel(handle, job) == 0
    collect(job, event, -12)
    close(handle)
    assert not select.select([event for event, _ in pending], [], [], 0)[0]
    daemon.stdin.write(b'Q' * depth)
    for event, out in pending:
        assert select.select([event], [], [], 2)[0]
        assert [os.pread(fd, 1, 0) for fd in out] == [b'C', b'D']
        for fd in (event, *out):
            os.close(fd)
    print(f'PASS: native enqueue depth {depth}, inline/error callbacks and detached release')


def exercise_v6(path, daemon, forced, workers):
    ctx = connect_ready(path, daemon)
    caps = Caps()
    assert get_caps(ctx, c.byref(caps)) == 0
    assert caps.dla.metadata == 2 and caps.dla.options == (NO_CACHE | PRIORITY | LOW_LATENCY | BOOST_HINT)
    model = temp_fd('multi')
    os.write(model, b'two inputs and two outputs')
    fds = [temp_fd(str(i)) for i in range(4)]
    for i, fd in enumerate(fds):
        os.ftruncate(fd, (i + 1) * 1024)
    os.pwrite(fds[0], b'A', 0)
    os.pwrite(fds[1], b'B', 0)
    inputs, outputs = (c.c_int * 2)(*fds[:2]), (c.c_int * 2)(*fds[2:])

    for priority, vendor in [(0, 1), (1, 0), (2, 1), (3, 2)]:
        opts = Options(priority=priority, flags=LOW_LATENCY, boost=80, required=BOOST_HINT)
        handle = open_fd(ctx, model, c.byref(opts))
        assert handle and daemon.stdout.read(3) == bytes([2, vendor, 80])
        info = ModelInfo()
        assert get_info(handle, c.byref(info)) == 0
        assert (info.num_inputs, info.num_outputs) == (2, 2)
        assert (info.vendor_priority, info.effective.boost, info.ignored) == (vendor, 80, 0)
        assert info.applied == LOW_LATENCY | BOOST_HINT | (PRIORITY if priority else 0)
        assert [t.dtype for t in info.inputs[:2] + info.outputs[:2]] == [1, 6, 5, 0]
        assert [t.flags for t in info.inputs[:2] + info.outputs[:2]] == [2, 2, 2, 0]
        profile = Profile()
        assert run_sync(handle, inputs, 2, outputs, 2, c.byref(profile)) == 0
        assert bool(profile.flags & 8) != forced
        assert run_sync(handle, inputs, 2, outputs, 2, c.byref(profile)) == 0
        assert profile.flags == (7 if forced else 15)
        assert [os.pread(fd, 1, 0) for fd in fds[2:]] == [b'C', b'D']
        close(handle)

    opts = Options(boost=13, required=BOOST_HINT)
    assert not open_fd(ctx, model, c.byref(opts)) and last_error(ctx) == -11
    assert daemon.stdout.read(3) == bytes([0, 1, 13])
    opts.required = 0
    handle = open_fd(ctx, model, c.byref(opts))
    assert handle and daemon.stdout.read(3) == bytes([0, 1, 13])
    assert get_info(handle, c.byref(info)) == 0 and info.ignored == BOOST_HINT
    assert not info.applied and not info.effective.boost
    if forced:
        close(handle)
    else:
        assert run_sync(handle, inputs, 2, outputs, 2, None) == 0
        exercise_enqueue(daemon, handle, inputs, outputs, min(2, workers))
    disconnect(ctx)
    for fd in [model, *fds]:
        os.close(fd)
    print(f'PASS: RuntimeV2 multi-I/O, QoS and dtype (force_copy={forced})')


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
    s = open_fd(ctx, model, None)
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
    direct = open_fd(ctx, model, None)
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


def run(tmp, threads, forced=False, workers=None, recovery=False, parallel=False, v6=False):
    sock = os.fsencode(tmp + '/npu.sock')
    args = ['--no-dmabuf-fd'] if forced else []
    if recovery:
        args.extend(['--job-timeout-ms', '150'])
    if workers is not None:
        args.extend(['--workers', str(workers)])
    runtime = 'mock-neuron_v6.so' if v6 else 'mock-neuron.so'
    with subprocess.Popen([build / 'test-npud', '--socket', sock, '--runtime-lib',
                           build / runtime, '--dma-heap', '/dev/null', *args],
                          stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, bufsize=0) as proc:
        try:
            if v6:
                exercise_v6(sock, proc, forced, workers or 2)
            elif parallel:
                exercise_parallel(sock, proc, threads)
            elif recovery:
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
    run(tmp, threads, workers=1, parallel=True)
    run(tmp, threads, v6=True, workers=3)
    run(tmp, threads, v6=True, workers=1)
    run(tmp, threads, v6=True, forced=True)
print('PASS: test_rpc')
