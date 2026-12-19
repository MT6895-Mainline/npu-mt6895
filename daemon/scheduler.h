/* SPDX-License-Identifier: MIT */
#ifndef NPU_SCHEDULER_H
#define NPU_SCHEDULER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*npu_job_fn)(void *arg, int *status_out, uint64_t *exec_us_out);
typedef void (*npu_job_cleanup_fn)(void *arg);

struct npu_scheduler;

/* Deterministic 64-bit FNV-1a hash (one-shot and streaming). */
uint64_t npu_hash_init(void);
uint64_t npu_hash_update(uint64_t h, const void *data, size_t len);
uint64_t npu_hash_bytes(const void *data, size_t len);

/* Create/start a priority worker scheduler with fixed queue capacity. */
struct npu_scheduler *npu_sched_create(size_t max_jobs);

/* Drain pending/active jobs and destroy scheduler. */
void npu_sched_destroy(struct npu_scheduler *sched);

/*
 * Enqueue a job owned by (owner_client, owner_session) with priority
 * (higher runs first; FIFO within same priority).
 * Returns 0 on success and writes a non-zero job_id to *out_job_id.
 */
int npu_sched_submit(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		     int priority, npu_job_fn fn, npu_job_cleanup_fn cleanup, void *arg,
		     uint64_t *out_job_id);

/*
 * Wait for a completed job owned by this exact (client, session) pair.
 * timeout_ms < 0 waits indefinitely; 0 polls without blocking.
 * Returns 0 when completed, -1 if unknown/unauthorized, or -2 on timeout.
 */
int npu_sched_wait(struct npu_scheduler *sched, int owner_client, uint64_t owner_session,
		   uint64_t job_id, int timeout_ms, int *out_status, uint64_t *out_exec_us);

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
