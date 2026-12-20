// SPDX-License-Identifier: MIT
/*
 * Host-runnable unit tests for npu-mt6895 core primitives:
 *   - wire protocol / ABI invariants
 *   - one-shot & streaming FNV-1a hashing
 *   - priority scheduler: ordering, FIFO tie-break, timeout, owner auth,
 *     detached-client auto-reclaim, cleanup, and drain
 */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "npu_mt6895.h"
#include "npu_proto.h"
#include "../daemon/npud_internal.h"

struct order_rec {
	pthread_mutex_t mu;
	int items[16];
	int count;
	int cleanups;
};

struct job_arg {
	struct order_rec *rec;
	int tag;
	int sleep_ms;
	int ret_status;
	uint64_t ret_exec_us;
	int *gate_started;
	pthread_cond_t *gate_cv;
	int *gate_release;
};

static int record_job(void *arg, struct npu_profile *profile, struct npu_completion *done)
{
	(void)done;
	struct job_arg *j = (struct job_arg *)arg;
	if (j->gate_started) {
		pthread_mutex_lock(&j->rec->mu);
		*j->gate_started = 1;
		pthread_cond_broadcast(j->gate_cv);
		while (!*j->gate_release)
			pthread_cond_wait(j->gate_cv, &j->rec->mu);
		pthread_mutex_unlock(&j->rec->mu);
	}
	if (j->sleep_ms > 0) {
		struct timespec ts = {
			.tv_sec = j->sleep_ms / 1000,
			.tv_nsec = (long)(j->sleep_ms % 1000) * 1000000L,
		};
		nanosleep(&ts, NULL);
	}
	pthread_mutex_lock(&j->rec->mu);
	if (j->rec->count < 16)
		j->rec->items[j->rec->count++] = j->tag;
	pthread_mutex_unlock(&j->rec->mu);
	profile->exec_us = j->ret_exec_us;
	return j->ret_status;
}

static void record_cleanup(void *arg)
{
	struct job_arg *j = (struct job_arg *)arg;
	pthread_mutex_lock(&j->rec->mu);
	j->rec->cleanups++;
	pthread_mutex_unlock(&j->rec->mu);
}

static struct npu_job test_job(struct job_arg *arg)
{
	return (struct npu_job){ .start = record_job, .cleanup = record_cleanup, .arg = arg };
}

static void test_abi_and_hash(void)
{
	assert(NPU_PROTO_VERSION == 7u);
	assert(sizeof(struct npu_req) == 352);
	assert(sizeof(struct npu_resp) == 3784);
	assert(offsetof(struct npu_req, opts) == 40);
	assert(offsetof(struct npu_model_info, inputs) == 176);
	assert(offsetof(struct npu_resp_info, tensors) == 184);
	struct npu_req req = { .type = NPU_MSG_RUN };
	struct npu_resp resp = { .type = NPU_MSG_RUN };
	assert(npu_req_bytes(&req) == 40 && npu_resp_bytes(&resp, sizeof(resp)) == 48);
	resp.status = NPU_ERR_TIMEOUT;
	assert(npu_resp_bytes(&resp, sizeof(resp)) == 24);
	resp.type = NPU_MSG_WAIT;
	assert(npu_resp_bytes(&resp, sizeof(resp)) == 16);
	resp.status = NPU_OK;
	req.type = NPU_MSG_CL_RUN;
	req.num_buffers = 3;
	assert(npu_req_bytes(&req) == 144);
	req.num_buffers = NPU_MAX_IO + 1;
	assert(!npu_req_bytes(&req));
	resp.type = NPU_MSG_CL_BUILD;
	assert(npu_resp_bytes(&resp, sizeof(resp)) == 24);
	resp.type = NPU_MSG_DLA_OPEN;
	assert(npu_resp_bytes(&resp, sizeof(resp)) == 32);
	resp.type = NPU_MSG_GRAPH_COMPILE;
	assert(npu_resp_bytes(&resp, sizeof(resp)) == 32);
	resp.type = NPU_MSG_INFO;
	resp.info.num_inputs = resp.info.num_outputs = 1;
	assert(!npu_resp_bytes(&resp, 199) && npu_resp_bytes(&resp, sizeof(resp)) == 424);
	resp.info.num_outputs = NPU_MAX_IO + 1;
	assert(!npu_resp_bytes(&resp, sizeof(resp)));
	assert(strcmp(npu_strerror(NPU_ERR_TIMEOUT), "operation timed out") == 0);
	assert(npu_last_error(NULL) == NPU_ERR_PROTO);

	struct npu_open_opts a = { .boost_hint = 80 };
	struct npu_open_opts b = a;
	assert(npu_hash_bytes(&a, sizeof(a)) == npu_hash_bytes(&b, sizeof(b)));
	b.flags |= NPU_OPT_NO_CACHE;
	assert(npu_hash_bytes(&a, sizeof(a)) != npu_hash_bytes(&b, sizeof(b)));

	const char *msg = "hello-npu-mt6895";
	uint64_t h = npu_hash_init();
	h = npu_hash_update(h, msg, 6);
	h = npu_hash_update(h, msg + 6, strlen(msg) - 6);
	assert(h == npu_hash_bytes(msg, strlen(msg)));
	printf("PASS: test_abi_and_hash\n");
}

static void test_dma_bounds(void)
{
	uint32_t addr;
	assert(edma_iova32(UINT32_MAX - 4095, 4096, &addr) && addr == UINT32_MAX - 4095);
	assert(!edma_iova32(0, 1, &addr));
	assert(!edma_iova32(1, 0, &addr));
	assert(!edma_iova32(UINT32_MAX, 2, &addr));
	assert(!edma_iova32((1ULL << 32) + 4096, 16, &addr));
	assert(!edma_iova32(UINT64_MAX, 16, &addr));
	assert(!edma_iova32(4, UINT64_MAX, &addr));
	struct npu_tensor_desc desc = { .bytes = 4096, .padded_bytes = 8192 };
	assert(npu_tensor_storage_bytes(&desc) == 4096);
	desc.flags = NPU_TENSOR_PADDED_BYTES;
	assert(npu_tensor_storage_bytes(&desc) == 8192);
	printf("PASS: test_dma_bounds\n");
}

static void test_open_opts(void)
{
	struct npu_req req = { .type = NPU_MSG_DLA_OPEN };
	assert(npu_req_bytes(&req) == 40);
	req.flags = sizeof(req.opts);
	assert(npu_req_bytes(&req) == 184);
	req.type = NPU_MSG_GRAPH_COMPILE;
	assert(npu_req_bytes(&req) == 184);

	struct npu_open_opts opts = {
		.flags = NPU_OPT_LOW_LATENCY | NPU_OPT_NO_CACHE,
		.required = NPU_OPT_BOOST_HINT,
		.priority = NPU_PRIO_LOW, .boost_hint = 80,
	};
	assert(npu_validate_opts(&opts) == NPU_OK);
	assert(npu_requested_opts(&opts) == (opts.flags | NPU_OPT_PRIORITY | NPU_OPT_BOOST_HINT));
	opts.priority = 90;
	assert(npu_validate_opts(&opts) == NPU_ERR_PROTO);
	opts = (struct npu_open_opts){ .required = NPU_OPT_COMPILE_OPTS };
	assert(npu_validate_opts(&opts) == NPU_ERR_PROTO);
	strcpy(opts.compile_opts, "option");
	assert(npu_validate_opts(&opts) == NPU_OK);
	assert(npu_requested_opts(&opts) == NPU_OPT_COMPILE_OPTS);
	memset(opts.compile_opts, 'x', sizeof(opts.compile_opts));
	assert(npu_validate_opts(&opts) == NPU_ERR_PROTO);
	printf("PASS: test_open_opts\n");
}

static void test_priority_and_fifo(void)
{
	struct order_rec rec;
	memset(&rec, 0, sizeof(rec));
	pthread_mutex_init(&rec.mu, NULL);
	pthread_cond_t gate_cv = PTHREAD_COND_INITIALIZER;
	int gate_started = 0, gate_release = 0;

	struct npu_scheduler *s = npu_sched_create(8, 1, DEFAULT_JOB_TIMEOUT_MS);
	assert(s != NULL);

	struct job_arg jobs[5] = {
		{ &rec, 100, 0, NPU_OK, 11, &gate_started, &gate_cv, &gate_release },
		{ &rec, 10,  0, NPU_OK, 22, NULL, NULL, NULL }, /* LOW */
		{ &rec, 20,  0, NPU_OK, 33, NULL, NULL, NULL }, /* MEDIUM #1 */
		{ &rec, 30,  0, NPU_OK, 44, NULL, NULL, NULL }, /* HIGH */
		{ &rec, 21,  0, NPU_OK, 55, NULL, NULL, NULL }, /* MEDIUM #2 */
	};
	int prios[5] = { 0, NPU_PRIO_LOW, NPU_PRIO_MEDIUM, NPU_PRIO_HIGH, NPU_PRIO_MEDIUM };
	uint64_t ids[5] = {0};

	assert(npu_sched_submit(s, 1, 101, 0, prios[0], test_job(&jobs[0]), &ids[0], NULL) == 0);
	pthread_mutex_lock(&rec.mu);
	while (!gate_started)
		pthread_cond_wait(&gate_cv, &rec.mu);
	pthread_mutex_unlock(&rec.mu);

	for (int i = 1; i < 5; i++)
		assert(npu_sched_submit(s, 1, 101, 0, prios[i], test_job(&jobs[i]), &ids[i], NULL) == 0);
	assert(npu_sched_queued(s) == 4);

	/* Poll while blocked must return timeout (-2); wrong owner must return -1. */
	assert(npu_sched_wait(s, 1, 101, ids[3], 0, NULL, NULL) == -2);
	assert(npu_sched_wait(s, 2, 101, ids[3], 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 999, ids[3], 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 0, ids[3], 0, NULL, NULL) == -1);

	pthread_mutex_lock(&rec.mu);
	gate_release = 1;
	pthread_cond_broadcast(&gate_cv);
	pthread_mutex_unlock(&rec.mu);

	for (int i = 0; i < 5; i++) {
		int st = -999;
		struct npu_profile profile = {0};
		assert(npu_sched_wait(s, 1, 101, ids[i], 2000, &st, &profile) == 0);
		assert(st == NPU_OK);
		assert((profile.flags & NPU_PROFILE_QUEUE) && profile.exec_us == jobs[i].ret_exec_us);
	}
	int expected[5] = { 100, 30, 20, 21, 10 };
	assert(rec.count == 5);
	for (int i = 0; i < 5; i++)
		assert(rec.items[i] == expected[i]);
	assert(rec.cleanups == 5);
	assert(npu_sched_used(s) == 0);

	assert(npu_sched_wait(s, 1, 101, ids[0], 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 101, 999999, 0, NULL, NULL) == -1);

	npu_sched_destroy(s);
	pthread_cond_destroy(&gate_cv);
	pthread_mutex_destroy(&rec.mu);
	printf("PASS: test_priority_and_fifo\n");
}

static void test_detach_and_timeout(void)
{
	struct order_rec rec;
	memset(&rec, 0, sizeof(rec));
	pthread_mutex_init(&rec.mu, NULL);

	struct npu_scheduler *s = npu_sched_create(4, 1, DEFAULT_JOB_TIMEOUT_MS);
	assert(s != NULL);

	/* 1. Timeout then wait succeeds. */
	struct job_arg j1 = { &rec, 77, 60, NPU_ERR_BACKEND, 1234, NULL, NULL, NULL };
	uint64_t id1 = 0;
	assert(npu_sched_submit(s, 3, 301, 0, NPU_PRIO_MEDIUM, test_job(&j1), &id1, NULL) == 0);
	assert(npu_sched_wait(s, 3, 301, id1, 10, NULL, NULL) == -2);

	int st = 0;
	struct npu_profile profile = {0};
	assert(npu_sched_wait(s, 3, 301, id1, 2000, &st, &profile) == 0);
	assert(st == NPU_ERR_BACKEND && profile.exec_us == 1234);

	/* 2. Disconnecting client reclaims both done and in-flight jobs. */
	struct job_arg j2 = { &rec, 88, 0, NPU_OK, 50, NULL, NULL, NULL };
	struct job_arg j3 = { &rec, 89, 50, NPU_OK, 60, NULL, NULL, NULL };
	uint64_t id2 = 0, id3 = 0;
	assert(npu_sched_submit(s, 7, 701, 0, NPU_PRIO_MEDIUM, test_job(&j2), &id2, NULL) == 0);
	assert(npu_sched_submit(s, 7, 701, 0, NPU_PRIO_MEDIUM, test_job(&j3), &id3, NULL) == 0);
	npu_sched_detach_client(s, 7);
	assert(npu_sched_wait(s, 7, 701, id2, 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 7, 701, id3, 0, NULL, NULL) == -1);

	npu_sched_destroy(s);
	assert(rec.cleanups == 3);
	pthread_mutex_destroy(&rec.mu);
	printf("PASS: test_detach_and_timeout\n");
}

static void test_parallel_models(void)
{
	struct order_rec rec = { .mu = PTHREAD_MUTEX_INITIALIZER };
	pthread_cond_t gate = PTHREAD_COND_INITIALIZER;
	int started = 0, release = 0;
	struct job_arg blocked = {
		.rec = &rec, .tag = 1, .gate_started = &started, .gate_release = &release,
		.gate_cv = &gate,
	};
	struct job_arg same = { .rec = &rec, .tag = 2 };
	struct job_arg other = { .rec = &rec, .tag = 3 };
	assert(!npu_sched_create(4, 0, DEFAULT_JOB_TIMEOUT_MS) && !npu_sched_create(1, 2, DEFAULT_JOB_TIMEOUT_MS));
	struct npu_scheduler *s = npu_sched_create(5, 2, DEFAULT_JOB_TIMEOUT_MS);
	assert(s);
	uint64_t running, queued, canceled, independent;
	assert(!npu_sched_submit(s, 1, 11, 0, NPU_PRIO_LOW, test_job(&blocked), &running, NULL));
	pthread_mutex_lock(&rec.mu);
	while (!started)
		pthread_cond_wait(&gate, &rec.mu);
	pthread_mutex_unlock(&rec.mu);

	/* Canceling a queued job must not clear the running instance's busy bit. */
	assert(!npu_sched_submit(s, 2, 22, 0, NPU_PRIO_HIGH, test_job(&same), &canceled, NULL));
	assert(!npu_sched_cancel(s, 2, 22, canceled));
	assert(!npu_sched_submit(s, 2, 22, 0, NPU_PRIO_HIGH, test_job(&same), &queued, NULL));
	assert(!npu_sched_submit(s, 1, 33, 1, NPU_PRIO_LOW, test_job(&other), &independent, NULL));
	assert(!npu_sched_wait(s, 1, 33, independent, 2000, NULL, NULL));
	assert(npu_sched_queued(s) == 1);
	/* Simulate the hard watchdog threshold without sleeping. The job
	 * that owns the model stays busy until the callback really returns. */
	assert(!npu_sched_maintain(s, UINT64_MAX));
	assert(npu_sched_cancel(s, 1, 11, running) == NPU_ERR_BUSY);
	assert(npu_sched_wait(s, 2, 22, queued, 0, NULL, NULL) == -2);
	pthread_mutex_lock(&rec.mu);
	release = 1;
	pthread_cond_broadcast(&gate);
	pthread_mutex_unlock(&rec.mu);
	npu_sched_destroy(s);
	assert(rec.cleanups == 4 && rec.count == 3);
	assert(rec.items[0] == 3 && rec.items[1] == 1 && rec.items[2] == 2);
	pthread_cond_destroy(&gate);
	pthread_mutex_destroy(&rec.mu);
	printf("PASS: test_parallel_models\n");
}

static int defer_job(void *arg, struct npu_profile *profile, struct npu_completion *done)
{
	(void)profile;
	int fd = *(int *)arg;
	assert(write(fd, &done, sizeof(done)) == sizeof(done));
	return NPU_PENDING;
}

static void *complete_later(void *arg)
{
	struct npu_completion *done;
	int fd = *(int *)arg;
	assert(read(fd, &done, sizeof(done)) == sizeof(done));
	npu_sched_complete(done, NPU_OK);
	return NULL;
}

static void test_async_completion(void)
{
	int pipefd[2];
	assert(!pipe(pipefd));
	struct npu_job async = { .start = defer_job, .arg = &pipefd[1] };
	struct order_rec rec = { .mu = PTHREAD_MUTEX_INITIALIZER };
	pthread_cond_t gate = PTHREAD_COND_INITIALIZER;
	int started = 0, release = 0;
	struct job_arg blocked = {
		.rec = &rec, .gate_started = &started, .gate_release = &release, .gate_cv = &gate,
	};
	struct npu_scheduler *s = npu_sched_create(4, 2, 5000);
	assert(s);
	uint64_t first, second, third;
	struct npu_completion *done;
	assert(!npu_sched_submit(s, 1, 11, 0, 1, async, &first, NULL));
	assert(read(pipefd[0], &done, sizeof(done)) == sizeof(done));
	assert(!npu_sched_maintain(s, UINT64_MAX));
	assert(!npu_sched_submit(s, 1, 11, 1, 1, test_job(&blocked), &second, NULL));
	pthread_mutex_lock(&rec.mu);
	while (!started)
		pthread_cond_wait(&gate, &rec.mu);
	pthread_mutex_unlock(&rec.mu);

	/* Both slots count against the global limit. A blocked synchronous
	 * call must not prevent queue expiry or a native completion. */
	assert(!npu_sched_submit(s, 1, 11, 2, 1, async, &third, NULL));
	assert(npu_sched_maintain(s, now_us() + 6000000));
	int status;
	assert(!npu_sched_wait(s, 1, 11, third, 0, &status, NULL) && status == NPU_ERR_EXPIRED);
	npu_sched_complete(done, NPU_ERR_BACKEND);
	assert(!npu_sched_wait(s, 1, 11, first, 2000, &status, NULL) && status == NPU_ERR_BACKEND);
	pthread_mutex_lock(&rec.mu);
	release = 1;
	pthread_cond_broadcast(&gate);
	pthread_mutex_unlock(&rec.mu);
	assert(!npu_sched_wait(s, 1, 11, second, 2000, NULL, NULL));

	/* Shutdown drains detached vendor work, including the final eventfd. */
	pthread_t callback;
	int event_fd;
	assert(!npu_sched_submit(s, 1, 11, 2, 1, async, &third, &event_fd));
	npu_sched_detach_client(s, 1);
	assert(!pthread_create(&callback, NULL, complete_later, &pipefd[0]));
	npu_sched_destroy(s);
	assert(!pthread_join(callback, NULL));
	uint64_t count;
	assert(read(event_fd, &count, sizeof(count)) == sizeof(count) && count == 1);
	close(event_fd);
	close(pipefd[0]);
	close(pipefd[1]);
	pthread_cond_destroy(&gate);
	pthread_mutex_destroy(&rec.mu);
	printf("PASS: test_async_completion\n");
}

static void test_session_close(void)
{
	struct order_rec rec = { .mu = PTHREAD_MUTEX_INITIALIZER };
	pthread_cond_t gate = PTHREAD_COND_INITIALIZER;
	int started = 0, release = 0;
	struct job_arg fast = { .rec = &rec };
	struct job_arg slow = {
		.rec = &rec, .gate_started = &started, .gate_release = &release, .gate_cv = &gate,
	};
	struct npu_scheduler *s = npu_sched_create(4, 1, DEFAULT_JOB_TIMEOUT_MS);
	assert(s);
	uint64_t done, running, queued, peer, extra;
	int event_fd = -1;
	assert(!npu_sched_submit(s, 1, 10, 0, 1, test_job(&fast), &done, NULL));
	assert(!npu_sched_submit(s, 1, 10, 0, 1, test_job(&slow), &running, &event_fd));
	pthread_mutex_lock(&rec.mu);
	while (!started)
		pthread_cond_wait(&gate, &rec.mu);
	pthread_mutex_unlock(&rec.mu);
	assert(!npu_sched_submit(s, 1, 10, 0, 1, test_job(&fast), &queued, NULL));
	assert(!npu_sched_submit(s, 1, 11, 0, 1, test_job(&fast), &peer, NULL));
	assert(npu_sched_used(s) == 4);
	npu_sched_detach_session(s, 1, 10);
	assert(npu_sched_used(s) == 3);
	assert(npu_sched_wait(s, 1, 10, done, 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 10, running, 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 10, queued, 0, NULL, NULL) == -1);
	assert(!npu_sched_submit(s, 2, 12, 0, 1, test_job(&fast), &extra, NULL));
	pthread_mutex_lock(&rec.mu);
	release = 1;
	pthread_cond_broadcast(&gate);
	pthread_mutex_unlock(&rec.mu);
	assert(!npu_sched_wait(s, 1, 11, peer, 2000, NULL, NULL));
	assert(!npu_sched_wait(s, 2, 12, extra, 2000, NULL, NULL));
	uint64_t count;
	assert(read(event_fd, &count, sizeof(count)) == sizeof(count) && count == 1);
	close(event_fd);
	assert(npu_sched_used(s) == 0);
	npu_sched_destroy(s);
	assert(rec.cleanups == 5);
	pthread_cond_destroy(&gate);
	pthread_mutex_destroy(&rec.mu);
	printf("PASS: test_session_close\n");
}

int main(void)
{
	test_abi_and_hash();
	test_open_opts();
	test_dma_bounds();
	test_priority_and_fifo();
	test_detach_and_timeout();
	test_parallel_models();
	test_async_completion();
	test_session_close();
	printf("ALL UNIT TESTS PASSED\n");
	return 0;
}
