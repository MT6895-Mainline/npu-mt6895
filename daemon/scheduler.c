// SPDX-License-Identifier: MIT
/*
 * Priority-ordered background job scheduler for npud.
 * Enforces owner (client, session) checks on wait and auto-reclaims detached jobs.
 */
#define _POSIX_C_SOURCE 200809L
#include "scheduler.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum job_state {
	JOB_FREE = 0,
	JOB_QUEUED = 1,
	JOB_RUNNING = 2,
	JOB_DONE = 3,
	JOB_CANCELING,
};

struct job_slot {
	enum job_state     state;
	bool               detached;
	int                owner_client;
	uint64_t           owner_session;
	uint64_t           id;
	uint64_t           seq;
	size_t             model_idx;
	int                priority;
	npu_job_fn         fn;
	npu_job_cleanup_fn cleanup;
	void              *arg;
	int                status;
	uint64_t           queued_at;
	uint64_t           started_at;
	int                event_fd;
	struct npu_profile profile;
};

struct npu_scheduler {
	pthread_mutex_t  mu;
	pthread_cond_t   cv_work;
	pthread_cond_t   cv_done;
	bool             model_busy[MAX_MODEL_INSTANCES];
	bool             stopping;
	uint64_t         next_id;
	uint64_t         next_seq;
	size_t           cap;
	struct job_slot *slots;
	uint32_t         timeout_ms;
	size_t           num_workers;
	pthread_t        workers[];
};

uint64_t npu_hash_init(void)
{
	return 14695981039346656037ULL;
}

uint64_t npu_hash_update(uint64_t h, const void *data, size_t len)
{
	const uint8_t *p = (const uint8_t *)data;
	for (size_t i = 0; i < len; i++) {
		h ^= (uint64_t)p[i];
		h *= 1099511628211ULL;
	}
	return h;
}

uint64_t npu_hash_bytes(const void *data, size_t len)
{
	return npu_hash_update(npu_hash_init(), data, len);
}

static size_t pick_next_job(const struct npu_scheduler *sched)
{
	size_t best = sched->cap;
	for (size_t i = 0; i < sched->cap; i++) {
		const struct job_slot *j = &sched->slots[i];
		/* Leave blocked jobs queued and cancelable. An idle worker can
		 * take the next eligible model even at a lower priority. */
		if (j->state != JOB_QUEUED || sched->model_busy[j->model_idx])
			continue;
		if (best == sched->cap ||
		    j->priority > sched->slots[best].priority ||
		    (j->priority == sched->slots[best].priority &&
		     j->seq < sched->slots[best].seq)) {
			best = i;
		}
	}
	return best;
}

uint64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

/* Publish only after cleanup, so a readable fd also means the buffers
 * are no longer in use. Detached jobs still notify their fd owner. */
static void finish_job(struct npu_scheduler *sched, struct job_slot *j, int status)
{
	pthread_mutex_lock(&sched->mu);
	if (j->state == JOB_RUNNING)
		sched->model_busy[j->model_idx] = false;
	j->status = status;
	j->state = JOB_DONE;
	if (j->event_fd >= 0) {
		uint64_t one = 1;
		while (write(j->event_fd, &one, sizeof(one)) < 0 && errno == EINTR)
			;
		close(j->event_fd);
		j->event_fd = -1;
	}
	if (j->detached)
		memset(j, 0, sizeof(*j));
	pthread_cond_broadcast(&sched->cv_done);
	pthread_mutex_unlock(&sched->mu);
}

/* Caller holds mu. Claim the job before releasing mu for cleanup. */
static void discard_queued(struct npu_scheduler *sched, struct job_slot *j, int status)
{
	j->state = JOB_CANCELING;
	npu_job_cleanup_fn cleanup = j->cleanup;
	void *arg = j->arg;
	j->cleanup = NULL;
	j->arg = NULL;
	pthread_mutex_unlock(&sched->mu);
	if (cleanup)
		cleanup(arg);
	finish_job(sched, j, status);
}

static bool expired(const struct npu_scheduler *sched, const struct job_slot *j, uint64_t now)
{
	return now >= j->queued_at + (uint64_t)sched->timeout_ms * 1000;
}

bool npu_sched_maintain(struct npu_scheduler *sched, uint64_t now)
{
	const uint64_t hard_limit = ((uint64_t)sched->timeout_ms + 30000) * 1000;
	pthread_mutex_lock(&sched->mu);
	for (size_t i = 0; i < sched->cap; i++) {
		struct job_slot *j = &sched->slots[i];
		if (j->state == JOB_RUNNING && now >= j->started_at + hard_limit) {
			pthread_mutex_unlock(&sched->mu);
			return false;
		}
		if (j->state == JOB_QUEUED && expired(sched, j, now)) {
			discard_queued(sched, j, NPU_ERR_EXPIRED);
			pthread_mutex_lock(&sched->mu);
		}
	}
	pthread_mutex_unlock(&sched->mu);
	return true;
}

static void *worker_main(void *arg)
{
	struct npu_scheduler *sched = (struct npu_scheduler *)arg;

	pthread_mutex_lock(&sched->mu);
	for (;;) {
		size_t idx = pick_next_job(sched);
		if (idx == sched->cap) {
			if (sched->stopping)
				break;
			pthread_cond_wait(&sched->cv_work, &sched->mu);
			continue;
		}

		struct job_slot *j = &sched->slots[idx];
		j->started_at = now_us();
		if (expired(sched, j, j->started_at)) {
			discard_queued(sched, j, NPU_ERR_EXPIRED);
			pthread_mutex_lock(&sched->mu);
			continue;
		}
		sched->model_busy[j->model_idx] = true;
		j->state = JOB_RUNNING;
		j->profile.queue_us = j->started_at - j->queued_at;
		j->profile.flags = NPU_PROFILE_QUEUE;
		npu_job_fn fn = j->fn;
		npu_job_cleanup_fn cleanup = j->cleanup;
		void *job_arg = j->arg;
		j->arg = NULL;
		j->cleanup = NULL;
		pthread_mutex_unlock(&sched->mu);

		int status = 0;
		int rc = fn(job_arg, &status, &j->profile);
		if (cleanup)
			cleanup(job_arg);
		if (rc != 0 && status == 0)
			status = rc;

		finish_job(sched, j, status);
		pthread_mutex_lock(&sched->mu);
	}
	pthread_mutex_unlock(&sched->mu);
	return NULL;
}

struct npu_scheduler *npu_sched_create(size_t max_jobs, size_t workers, uint32_t timeout_ms)
{
	if (!timeout_ms || timeout_ms > INT32_MAX || !max_jobs || !workers || workers > max_jobs || workers > MAX_MODEL_INSTANCES)
		return NULL;
	struct npu_scheduler *sched = calloc(1, sizeof(*sched) + workers * sizeof(pthread_t));
	if (!sched)
		return NULL;
	sched->slots = calloc(max_jobs, sizeof(*sched->slots));
	if (!sched->slots) {
		free(sched);
		return NULL;
	}
	sched->cap = max_jobs;
	sched->timeout_ms = timeout_ms;
	sched->next_id = 1;
	sched->next_seq = 1;
	pthread_mutex_init(&sched->mu, NULL);
	pthread_cond_init(&sched->cv_work, NULL);

	pthread_condattr_t attr;
	pthread_condattr_init(&attr);
	pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
	pthread_cond_init(&sched->cv_done, &attr);
	pthread_condattr_destroy(&attr);

	while (sched->num_workers < workers) {
		if (pthread_create(&sched->workers[sched->num_workers], NULL, worker_main, sched)) {
			npu_sched_destroy(sched);
			return NULL;
		}
		sched->num_workers++;
	}
	return sched;
}

void npu_sched_destroy(struct npu_scheduler *sched)
{
	if (!sched)
		return;
	pthread_mutex_lock(&sched->mu);
	sched->stopping = true;
	pthread_cond_broadcast(&sched->cv_work);
	pthread_mutex_unlock(&sched->mu);

	for (size_t i = 0; i < sched->num_workers; i++)
		pthread_join(sched->workers[i], NULL);

	for (size_t i = 0; i < sched->cap; i++) {
		if (sched->slots[i].cleanup)
			sched->slots[i].cleanup(sched->slots[i].arg);
	}
	pthread_cond_destroy(&sched->cv_done);
	pthread_cond_destroy(&sched->cv_work);
	pthread_mutex_destroy(&sched->mu);
	free(sched->slots);
	free(sched);
}

int npu_sched_submit(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		     size_t model_idx, int priority, npu_job_fn fn, npu_job_cleanup_fn cleanup,
		     void *arg, uint64_t *out_job_id, int *out_event_fd)
{
	if (!sched || !owner_session || model_idx >= MAX_MODEL_INSTANCES || !fn || !out_job_id)
		return NPU_ERR_PROTO;
	pthread_mutex_lock(&sched->mu);
	if (sched->stopping) {
		pthread_mutex_unlock(&sched->mu);
		return NPU_ERR_LIMIT;
	}
	size_t free_idx = sched->cap;
	for (size_t i = 0; i < sched->cap; i++) {
		if (sched->slots[i].state == JOB_FREE) {
			free_idx = i;
			break;
		}
	}
	if (free_idx == sched->cap) {
		pthread_mutex_unlock(&sched->mu);
		return NPU_ERR_LIMIT;
	}
	struct job_slot *j = &sched->slots[free_idx];
	j->event_fd = -1;
	if (out_event_fd) {
		int fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
		if (fd < 0 || (j->event_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0)) < 0) {
			if (fd >= 0)
				close(fd);
			pthread_mutex_unlock(&sched->mu);
			return NPU_ERR_IO;
		}
		*out_event_fd = fd;
	}
	j->queued_at = now_us();
	j->state = JOB_QUEUED;
	j->detached = false;
	j->owner_client = owner_client;
	j->owner_session = owner_session;
	j->id = sched->next_id++;
	j->seq = sched->next_seq++;
	j->model_idx = model_idx;
	j->priority = priority;
	j->fn = fn;
	j->cleanup = cleanup;
	j->arg = arg;
	j->status = 0;

	*out_job_id = j->id;
	pthread_cond_signal(&sched->cv_work);
	pthread_mutex_unlock(&sched->mu);
	return 0;
}

static struct job_slot *find_job(struct npu_scheduler *sched, int client,
				 uint64_t session, uint64_t id)
{
	for (size_t i = 0; i < sched->cap; i++) {
		struct job_slot *j = &sched->slots[i];
		if (j->state != JOB_FREE && !j->detached && j->id == id &&
		    j->owner_client == client && j->owner_session == session)
			return j;
	}
	return NULL;
}

int npu_sched_cancel(struct npu_scheduler *sched, int client, uint64_t session, uint64_t id)
{
	pthread_mutex_lock(&sched->mu);
	struct job_slot *j = find_job(sched, client, session, id);
	if (!j || j->state != JOB_QUEUED) {
		int rc = !j ? NPU_ERR_INVALID_SESSION :
			 j->state == JOB_DONE ? NPU_ERR_ALREADY_DONE : NPU_ERR_BUSY;
		pthread_mutex_unlock(&sched->mu);
		return rc;
	}
	discard_queued(sched, j, NPU_ERR_CANCELED);
	return NPU_OK;
}

int npu_sched_wait(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		   uint64_t job_id, int timeout_ms, int *out_status, struct npu_profile *profile)
{
	if (!sched || !owner_session || !job_id)
		return -1;

	if (timeout_ms < 0 || (uint32_t)timeout_ms > sched->timeout_ms)
		timeout_ms = (int)sched->timeout_ms;
	struct timespec deadline = {0};
	if (timeout_ms > 0) {
		clock_gettime(CLOCK_MONOTONIC, &deadline);
		deadline.tv_sec += timeout_ms / 1000;
		deadline.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
		if (deadline.tv_nsec >= 1000000000L) {
			deadline.tv_sec += 1;
			deadline.tv_nsec -= 1000000000L;
		}
	}

	pthread_mutex_lock(&sched->mu);
	for (;;) {
		struct job_slot *j = find_job(sched, owner_client, owner_session, job_id);
		if (!j) {
			pthread_mutex_unlock(&sched->mu);
			return -1;
		}
		if (j->state == JOB_DONE) {
			if (out_status)
				*out_status = j->status;
			if (profile)
				*profile = j->profile;
			memset(j, 0, sizeof(*j));
			pthread_mutex_unlock(&sched->mu);
			return 0;
		}
		if (timeout_ms == 0) {
			pthread_mutex_unlock(&sched->mu);
			return -2;
		}
		int rc = pthread_cond_timedwait(&sched->cv_done, &sched->mu, &deadline);
		if (rc != 0) {
			pthread_mutex_unlock(&sched->mu);
			return -2;
		}
	}
}

static void detach_jobs(struct npu_scheduler *sched, int client_idx, uint64_t session_id)
{
	if (!sched)
		return;
	pthread_mutex_lock(&sched->mu);
	for (size_t i = 0; i < sched->cap; i++) {
		struct job_slot *j = &sched->slots[i];
		if (j->state == JOB_FREE || j->owner_client != client_idx ||
		    (session_id && j->owner_session != session_id))
			continue;
		if (j->state == JOB_DONE) {
			memset(j, 0, sizeof(*j));
		} else {
			j->detached = true;
		}
	}
	pthread_cond_broadcast(&sched->cv_done);
	pthread_mutex_unlock(&sched->mu);
}

void npu_sched_detach_client(struct npu_scheduler *sched, int client_idx)
{
	detach_jobs(sched, client_idx, 0);
}

void npu_sched_detach_session(struct npu_scheduler *sched, int client_idx, uint64_t session_id)
{
	if (session_id)
		detach_jobs(sched, client_idx, session_id);
}

size_t npu_sched_queued(struct npu_scheduler *sched)
{
	if (!sched)
		return 0;
	pthread_mutex_lock(&sched->mu);
	size_t n = 0;
	for (size_t i = 0; i < sched->cap; i++) {
		if (sched->slots[i].state == JOB_QUEUED)
			n++;
	}
	pthread_mutex_unlock(&sched->mu);
	return n;
}

size_t npu_sched_used(struct npu_scheduler *sched)
{
	if (!sched)
		return 0;
	pthread_mutex_lock(&sched->mu);
	size_t n = 0;
	for (size_t i = 0; i < sched->cap; i++) {
		if (sched->slots[i].state != JOB_FREE)
			n++;
	}
	pthread_mutex_unlock(&sched->mu);
	return n;
}
