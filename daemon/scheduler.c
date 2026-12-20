// SPDX-License-Identifier: MIT
/*
 * One bounded slot table for admission, callbacks and uncollected results.
 * Only the backend decides whether a start completes inline or asynchronously.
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
	JOB_FREE,
	JOB_QUEUED,
	JOB_RUNNING,
	JOB_PENDING,
	JOB_DONE,
	JOB_CANCELING,
};

struct npu_completion {
	struct npu_scheduler *sched;
	enum job_state     state;
	bool               detached;
	int                owner_client;
	uint64_t           owner_session;
	uint64_t           id;
	size_t             resource;
	int                priority;
	struct npu_job     job;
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
	bool             busy[NPU_SCHED_RESOURCES];
	uint8_t          pending[NPU_SCHED_RESOURCES];
	bool             stopping;
	uint64_t         next_id;
	size_t           cap;
	struct npu_completion *slots;
	uint32_t         timeout_ms;
	size_t           limit;
	size_t           active;   /* includes requests owned by the vendor */
	size_t           occupied; /* threads inside start or cleanup */
	size_t           num_workers;
	pthread_t        workers[];
};

/* A callback may arrive inside enqueue. Only the submitting thread can
 * change RUNNING to PENDING, so cleanup cannot race the return from start.
 * The last model reference may join this very callback thread on release. */
void npu_sched_complete(struct npu_completion *j, int status)
{
	struct npu_scheduler *sched = j->sched;
	pthread_mutex_lock(&sched->mu);
	j->status = status;
	if (j->state == JOB_PENDING)
		pthread_cond_signal(&sched->cv_work);
	pthread_mutex_unlock(&sched->mu);
}

static bool eligible(const struct npu_scheduler *sched, size_t resource)
{
	return sched->active < sched->limit && !sched->busy[resource] &&
	       sched->pending[resource] < NPU_ASYNC_DEPTH;
}

static struct npu_completion *pick_next_job(struct npu_scheduler *sched)
{
	struct npu_completion *best = NULL;
	for (size_t i = 0; i < sched->cap; i++) {
		struct npu_completion *j = &sched->slots[i];
		if (j->state == JOB_PENDING && j->status != NPU_PENDING &&
		    !sched->busy[j->resource])
			return j;
		if (j->state != JOB_QUEUED || !eligible(sched, j->resource))
			continue;
		if (!best || j->priority > best->priority ||
		    (j->priority == best->priority && j->id < best->id))
			best = j;
	}
	return best;
}

/* Publish only after cleanup, so a readable fd also means the buffers
 * are no longer in use. Detached jobs still notify their fd owner. */
static void finish_job(struct npu_scheduler *sched, struct npu_completion *j, int status)
{
	if (j->state == JOB_QUEUED)
		j->state = JOB_CANCELING;
	pthread_mutex_unlock(&sched->mu);
	if (j->job.cleanup)
		j->job.cleanup(j->job.arg);
	pthread_mutex_lock(&sched->mu);
	if (j->state == JOB_RUNNING) {
		sched->active--;
		if (sched->stopping && !sched->active)
			pthread_cond_broadcast(&sched->cv_work);
	}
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
}

static bool expired(const struct npu_scheduler *sched, const struct npu_completion *j, uint64_t now)
{
	return now >= j->queued_at + (uint64_t)sched->timeout_ms * 1000;
}

bool npu_sched_maintain(struct npu_scheduler *sched, uint64_t now)
{
	const uint64_t hard_limit = ((uint64_t)sched->timeout_ms + 30000) * 1000;
	pthread_mutex_lock(&sched->mu);
	for (size_t i = 0; i < sched->cap; i++) {
		struct npu_completion *j = &sched->slots[i];
		if ((j->state == JOB_RUNNING || j->state == JOB_PENDING) &&
		    now >= j->started_at + hard_limit) {
			pthread_mutex_unlock(&sched->mu);
			return false;
		}
		if (j->state == JOB_QUEUED && expired(sched, j, now))
			finish_job(sched, j, NPU_ERR_EXPIRED);
	}
	pthread_mutex_unlock(&sched->mu);
	return true;
}

static void *worker_main(void *arg);

static bool add_worker(struct npu_scheduler *sched)
{
	if (pthread_create(&sched->workers[sched->num_workers], NULL, worker_main, sched))
		return false;
	sched->num_workers++;
	return true;
}

/* Keep a thread available for pending callbacks when an unrelated
 * synchronous backend may block. Never spawn threads on a vendor callback. */
static void wake_worker(struct npu_scheduler *sched, bool need_reaper)
{
	if (sched->occupied < sched->num_workers) {
		pthread_cond_signal(&sched->cv_work);
		return;
	}
	if (sched->stopping || sched->num_workers == sched->limit ||
	    (!need_reaper && !pick_next_job(sched)))
		return;
	add_worker(sched);
}

/* Called with mu held. Serialized starts preserve the order passed to
 * the runtime. A pending request counts against the admission limit. */
static int start_job(struct npu_scheduler *sched, struct npu_completion *j)
{
	sched->active++;
	j->status = NPU_PENDING;
	j->profile.queue_us = j->started_at - j->queued_at;
	j->profile.flags = NPU_PROFILE_QUEUE;
	/* Only other instances can need a reaper while this one is busy. */
	size_t pending = sched->active - sched->occupied;
	wake_worker(sched, pending > sched->pending[j->resource]);
	pthread_mutex_unlock(&sched->mu);
	int status = j->job.start(j->job.arg, &j->profile, j);
	pthread_mutex_lock(&sched->mu);
	return status == NPU_PENDING ? j->status : status;
}

static void *worker_main(void *arg)
{
	struct npu_scheduler *sched = arg;
	pthread_mutex_lock(&sched->mu);
	for (;;) {
		struct npu_completion *j = pick_next_job(sched);
		if (!j) {
			if (sched->stopping && !sched->active)
				break;
			pthread_cond_wait(&sched->cv_work, &sched->mu);
			continue;
		}
		bool start = j->state == JOB_QUEUED;
		if (start) {
			j->started_at = now_us();
			if (expired(sched, j, j->started_at)) {
				finish_job(sched, j, NPU_ERR_EXPIRED);
				continue;
			}
		} else {
			sched->pending[j->resource]--;
		}
		j->state = JOB_RUNNING;
		size_t resource = j->resource;
		sched->busy[resource] = true;
		sched->occupied++;
		int status = start ? start_job(sched, j) : j->status;
		if (status == NPU_PENDING) {
			sched->pending[j->resource]++;
			j->state = JOB_PENDING;
		} else {
			finish_job(sched, j, status);
		}
		sched->busy[resource] = false;
		sched->occupied--;
	}
	pthread_mutex_unlock(&sched->mu);
	return NULL;
}

struct npu_scheduler *npu_sched_create(size_t max_jobs, size_t workers, uint32_t timeout_ms)
{
	if (!timeout_ms || timeout_ms > INT32_MAX || !max_jobs || !workers ||
	    workers > max_jobs || workers > NPU_SCHED_RESOURCES)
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
	sched->limit = workers;
	pthread_mutex_init(&sched->mu, NULL);
	pthread_cond_init(&sched->cv_work, NULL);

	pthread_condattr_t attr;
	pthread_condattr_init(&attr);
	pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
	pthread_cond_init(&sched->cv_done, &attr);
	pthread_condattr_destroy(&attr);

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

	pthread_cond_destroy(&sched->cv_done);
	pthread_cond_destroy(&sched->cv_work);
	pthread_mutex_destroy(&sched->mu);
	free(sched->slots);
	free(sched);
}

int npu_sched_submit(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		     size_t resource, int priority, struct npu_job job,
		     uint64_t *out_job_id, int *out_event_fd)
{
	if (!sched || !owner_session || resource >= NPU_SCHED_RESOURCES || !job.start || !out_job_id)
		return NPU_ERR_PROTO;
	pthread_mutex_lock(&sched->mu);
	struct npu_completion *j = NULL;
	for (size_t i = 0; i < sched->cap; i++) {
		if (sched->slots[i].state == JOB_FREE) {
			j = &sched->slots[i];
			break;
		}
	}
	if (!j || sched->stopping || (!sched->num_workers && !add_worker(sched))) {
		pthread_mutex_unlock(&sched->mu);
		return NPU_ERR_LIMIT;
	}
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
	j->owner_client = owner_client;
	j->owner_session = owner_session;
	j->id = sched->next_id++;
	j->sched = sched;
	j->resource = resource;
	j->priority = priority;
	j->job = job;

	*out_job_id = j->id;
	if (eligible(sched, resource))
		wake_worker(sched, false);
	pthread_mutex_unlock(&sched->mu);
	return 0;
}

static struct npu_completion *find_job(struct npu_scheduler *sched, int client,
				       uint64_t session, uint64_t id)
{
	for (size_t i = 0; i < sched->cap; i++) {
		struct npu_completion *j = &sched->slots[i];
		if (j->state != JOB_FREE && !j->detached && j->id == id &&
		    j->owner_client == client && j->owner_session == session)
			return j;
	}
	return NULL;
}

int npu_sched_cancel(struct npu_scheduler *sched, int client, uint64_t session, uint64_t id)
{
	pthread_mutex_lock(&sched->mu);
	struct npu_completion *j = find_job(sched, client, session, id);
	if (!j || j->state != JOB_QUEUED) {
		int rc = !j ? NPU_ERR_INVALID_SESSION :
			 j->state == JOB_DONE ? NPU_ERR_ALREADY_DONE : NPU_ERR_BUSY;
		pthread_mutex_unlock(&sched->mu);
		return rc;
	}
	finish_job(sched, j, NPU_ERR_CANCELED);
	pthread_mutex_unlock(&sched->mu);
	return NPU_OK;
}

int npu_sched_wait(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		   uint64_t job_id, int timeout_ms, int *out_status, struct npu_profile *profile)
{
	if (!sched || !owner_session || !job_id)
		return -1;

	if (timeout_ms < 0 || (uint32_t)timeout_ms > sched->timeout_ms)
		timeout_ms = (int)sched->timeout_ms;
	uint64_t until = now_us() + (uint64_t)timeout_ms * 1000;
	struct timespec deadline = {
		.tv_sec = until / 1000000,
		.tv_nsec = (until % 1000000) * 1000,
	};

	pthread_mutex_lock(&sched->mu);
	for (;;) {
		struct npu_completion *j = find_job(sched, owner_client, owner_session, job_id);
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
		if (!timeout_ms || pthread_cond_timedwait(&sched->cv_done, &sched->mu, &deadline)) {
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
		struct npu_completion *j = &sched->slots[i];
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

static size_t count_jobs(struct npu_scheduler *sched, bool queued_only)
{
	if (!sched)
		return 0;
	pthread_mutex_lock(&sched->mu);
	size_t n = 0;
	for (size_t i = 0; i < sched->cap; i++) {
		enum job_state state = sched->slots[i].state;
		n += queued_only ? state == JOB_QUEUED : state != JOB_FREE;
	}
	pthread_mutex_unlock(&sched->mu);
	return n;
}

size_t npu_sched_queued(struct npu_scheduler *sched)
{
	return count_jobs(sched, true);
}

size_t npu_sched_used(struct npu_scheduler *sched)
{
	return count_jobs(sched, false);
}
