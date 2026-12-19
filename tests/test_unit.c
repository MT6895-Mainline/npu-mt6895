// SPDX-License-Identifier: MIT
/*
 * Host-runnable unit tests for npu-mt6895 core primitives:
 *   - wire protocol / ABI invariants (version = 3)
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
#include "../daemon/scheduler.h"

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

static int record_job(void *arg, int *status_out, uint64_t *exec_us_out)
{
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
	*status_out = j->ret_status;
	*exec_us_out = j->ret_exec_us;
	return 0;
}

static void record_cleanup(void *arg)
{
	struct job_arg *j = (struct job_arg *)arg;
	pthread_mutex_lock(&j->rec->mu);
	j->rec->cleanups++;
	pthread_mutex_unlock(&j->rec->mu);
}

static void test_abi_and_hash(void)
{
	assert(NPU_PROTO_VERSION == 3u);
	assert(sizeof(struct npu_req) == 336);
	assert(sizeof(struct npu_resp) == 2352);
	assert(offsetof(struct npu_req, opts) == 40);
	assert(offsetof(struct npu_model_info, inputs) == 16);
	assert(offsetof(struct npu_resp_info, inputs) == 24);
	assert(strcmp(npu_strerror(NPU_ERR_TIMEOUT), "operation timed out") == 0);
	assert(npu_last_error(NULL) == NPU_ERR_PROTO);

	struct npu_open_opts a = { .boost_hint = 80 };
	struct npu_open_opts b = a;
	assert(npu_hash_bytes(&a, sizeof(a)) == npu_hash_bytes(&b, sizeof(b)));
	b.flags |= NPU_OPT_DEEP_FUSION;
	assert(npu_hash_bytes(&a, sizeof(a)) != npu_hash_bytes(&b, sizeof(b)));

	const char *msg = "hello-npu-mt6895";
	uint64_t h = npu_hash_init();
	h = npu_hash_update(h, msg, 6);
	h = npu_hash_update(h, msg + 6, strlen(msg) - 6);
	assert(h == npu_hash_bytes(msg, strlen(msg)));
	printf("PASS: test_abi_and_hash\n");
}

static void test_open_opts(void)
{
	struct npu_open_opts opts = {
		.flags = NPU_OPT_LOW_LATENCY, .accel_mode = NPU_ACCEL_NEURON,
		.priority = NPU_PRIO_LOW, .boost_hint = 80, .boost_duration_ms = 10,
		.warmup_runs = 2, .exec_timeout_ms = 30, .compile_timeout_ms = 40,
		.max_partitions = 5, .cache_dir = "/tmp/test", .compile_opts = "option",
	};
	struct npu_wire_opts wire;
	struct npu_open_opts result;
	assert(npu_validate_opts(&opts) == NPU_OK);
	npu_encode_opts(&wire, &opts);
	assert(sizeof(wire) == 292 && wire.priority == 1);
	assert(offsetof(struct npu_wire_opts, cache_dir) == 36);
	assert(offsetof(struct npu_wire_opts, compile_opts) == 164);
	npu_decode_opts(&result, &wire);
	assert(!memcmp(&opts, &result, sizeof(opts)));
	result.priority = 90;
	assert(npu_validate_opts(&result) == NPU_ERR_PROTO);
	result.priority = NPU_PRIO_DEFAULT;
	memset(result.cache_dir, 'x', sizeof(result.cache_dir));
	assert(npu_validate_opts(&result) == NPU_ERR_PROTO);
	printf("PASS: test_open_opts\n");
}

static void test_priority_and_fifo(void)
{
	struct order_rec rec;
	memset(&rec, 0, sizeof(rec));
	pthread_mutex_init(&rec.mu, NULL);
	pthread_cond_t gate_cv = PTHREAD_COND_INITIALIZER;
	int gate_started = 0, gate_release = 0;

	struct npu_scheduler *s = npu_sched_create(8);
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

	assert(npu_sched_submit(s, 1, 101, prios[0], record_job, record_cleanup, &jobs[0], &ids[0]) == 0);
	pthread_mutex_lock(&rec.mu);
	while (!gate_started)
		pthread_cond_wait(&gate_cv, &rec.mu);
	pthread_mutex_unlock(&rec.mu);

	for (int i = 1; i < 5; i++)
		assert(npu_sched_submit(s, 1, 101, prios[i], record_job, record_cleanup, &jobs[i], &ids[i]) == 0);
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
		uint64_t us = 0;
		assert(npu_sched_wait(s, 1, 101, ids[i], 2000, &st, &us) == 0);
		assert(st == NPU_OK);
		assert(us == jobs[i].ret_exec_us);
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

	struct npu_scheduler *s = npu_sched_create(4);
	assert(s != NULL);

	/* 1. Timeout then wait succeeds. */
	struct job_arg j1 = { &rec, 77, 60, NPU_ERR_BACKEND, 1234, NULL, NULL, NULL };
	uint64_t id1 = 0;
	assert(npu_sched_submit(s, 3, 301, NPU_PRIO_MEDIUM, record_job, record_cleanup, &j1, &id1) == 0);
	assert(npu_sched_wait(s, 3, 301, id1, 10, NULL, NULL) == -2);

	int st = 0;
	uint64_t us = 0;
	assert(npu_sched_wait(s, 3, 301, id1, 2000, &st, &us) == 0);
	assert(st == NPU_ERR_BACKEND && us == 1234);

	/* 2. Disconnecting client reclaims both done and in-flight jobs. */
	struct job_arg j2 = { &rec, 88, 0, NPU_OK, 50, NULL, NULL, NULL };
	struct job_arg j3 = { &rec, 89, 50, NPU_OK, 60, NULL, NULL, NULL };
	uint64_t id2 = 0, id3 = 0;
	assert(npu_sched_submit(s, 7, 701, NPU_PRIO_MEDIUM, record_job, record_cleanup, &j2, &id2) == 0);
	assert(npu_sched_submit(s, 7, 701, NPU_PRIO_MEDIUM, record_job, record_cleanup, &j3, &id3) == 0);
	npu_sched_detach_client(s, 7);
	assert(npu_sched_wait(s, 7, 701, id2, 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 7, 701, id3, 0, NULL, NULL) == -1);

	npu_sched_destroy(s);
	assert(rec.cleanups == 3);
	pthread_mutex_destroy(&rec.mu);
	printf("PASS: test_detach_and_timeout\n");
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
	struct npu_scheduler *s = npu_sched_create(4);
	assert(s);
	uint64_t done, running, queued, peer, extra;
	assert(!npu_sched_submit(s, 1, 10, 1, record_job, record_cleanup, &fast, &done));
	assert(!npu_sched_submit(s, 1, 10, 1, record_job, record_cleanup, &slow, &running));
	pthread_mutex_lock(&rec.mu);
	while (!started)
		pthread_cond_wait(&gate, &rec.mu);
	pthread_mutex_unlock(&rec.mu);
	assert(!npu_sched_submit(s, 1, 10, 1, record_job, record_cleanup, &fast, &queued));
	assert(!npu_sched_submit(s, 1, 11, 1, record_job, record_cleanup, &fast, &peer));
	assert(npu_sched_used(s) == 4);
	npu_sched_detach_session(s, 1, 10);
	assert(npu_sched_used(s) == 3);
	assert(npu_sched_wait(s, 1, 10, done, 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 10, running, 0, NULL, NULL) == -1);
	assert(npu_sched_wait(s, 1, 10, queued, 0, NULL, NULL) == -1);
	assert(!npu_sched_submit(s, 2, 12, 1, record_job, record_cleanup, &fast, &extra));
	pthread_mutex_lock(&rec.mu);
	release = 1;
	pthread_cond_broadcast(&gate);
	pthread_mutex_unlock(&rec.mu);
	assert(!npu_sched_wait(s, 1, 11, peer, 2000, NULL, NULL));
	assert(!npu_sched_wait(s, 2, 12, extra, 2000, NULL, NULL));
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
	test_priority_and_fifo();
	test_detach_and_timeout();
	test_session_close();
	printf("ALL UNIT TESTS PASSED\n");
	return 0;
}
