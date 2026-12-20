/* SPDX-License-Identifier: MIT */
#ifndef NPU_SCHEDULER_H
#define NPU_SCHEDULER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "job.h"

#ifdef __cplusplus
extern "C" {
#endif

struct npu_scheduler;
struct npu_completion;

/* A start function returns a terminal status or NPU_PENDING. In the latter
 * case it must complete exactly once, possibly before start itself returns.
 * Cleanup always runs off the vendor callback thread. */
#define NPU_PENDING 1
/* One native request executing and at most one waiting per instance. */
#define NPU_ASYNC_DEPTH 2

struct npu_job {
	int (*start)(void *arg, struct npu_profile *profile, struct npu_completion *done);
	void (*cleanup)(void *arg);
	void *arg;
};

void npu_sched_complete(struct npu_completion *done, int status);

#define NPU_SCHED_RESOURCES 64

int npu_sched_cancel(struct npu_scheduler *sched, int client, uint64_t session, uint64_t id);

/* Limit active inferences. Serialize calls into each backend instance. */
struct npu_scheduler *npu_sched_create(size_t max_jobs, size_t workers, uint32_t timeout_ms);

/* Expire queued work independently of blocked workers. False indicates a
 * vendor call still running after its deadline and the recovery grace. */
bool npu_sched_maintain(struct npu_scheduler *sched, uint64_t now);

/* Drain pending/active jobs and destroy scheduler. */
void npu_sched_destroy(struct npu_scheduler *sched);

/*
 * Enqueue a job owned by (owner_client, owner_session) with priority
 * (higher runs first, FIFO among eligible jobs of equal priority).
 * Returns npu_status. On success the caller owns the optional event fd.
 */
int npu_sched_submit(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		     size_t resource, int priority, struct npu_job job,
		     uint64_t *out_job_id, int *out_event_fd);

/*
 * Wait for a completed job owned by this exact (client, session) pair.
 * A negative timeout uses the daemon limit, zero polls without blocking.
 * Returns 0 when completed, -1 if unknown/unauthorized, or -2 on timeout.
 */
int npu_sched_wait(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		   uint64_t job_id, int timeout_ms, int *out_status, struct npu_profile *profile);

/*
 * Reclaim all completed job slots owned by client_idx, and mark any queued/running
 * jobs owned by client_idx as detached so they auto-reclaim upon completion.
 */
void npu_sched_detach_client(struct npu_scheduler *sched, int client_idx);
void npu_sched_detach_session(struct npu_scheduler *sched, int client_idx, uint64_t session_id);

/* Return number of currently queued (not yet started) jobs. */
size_t npu_sched_queued(struct npu_scheduler *sched);

/* Return number of occupied slots (queued + running + unconsumed done). */
size_t npu_sched_used(struct npu_scheduler *sched);

#ifdef __cplusplus
}
#endif

#endif /* NPU_SCHEDULER_H */
