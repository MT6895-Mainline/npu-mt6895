/* SPDX-License-Identifier: MIT */
#ifndef NPU_JOB_H
#define NPU_JOB_H

#include <pthread.h>
#include <stdint.h>
#include "npu_types.h"

struct npu_job {
	int (*run)(void *arg, struct npu_profile *profile);
	void (*cleanup)(void *arg);
	void *arg;
};

uint64_t now_us(void);

/* Both dispatch paths finish cleanup before publishing completion. */
int npu_job_execute(struct npu_job job, struct npu_profile *profile);

/* A synchronous device owns its lock. No worker or resource slot from
 * another device is needed, even if that device has a full queue. */
int npu_job_serial(pthread_mutex_t *device, struct npu_job job, struct npu_profile *profile);

#endif
