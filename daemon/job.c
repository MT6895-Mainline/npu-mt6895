// SPDX-License-Identifier: MIT
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#include "job.h"

uint64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

int npu_job_execute(struct npu_job job, struct npu_profile *profile)
{
	int status = job.run(job.arg, profile);
	if (job.cleanup)
		job.cleanup(job.arg);
	return status;
}

int npu_job_serial(pthread_mutex_t *device, struct npu_job job, struct npu_profile *profile)
{
	uint64_t start = now_us();
	pthread_mutex_lock(device);
	*profile = (struct npu_profile) {
		.queue_us = now_us() - start,
		.flags = NPU_PROFILE_QUEUE,
	};
	int status = npu_job_execute(job, profile);
	pthread_mutex_unlock(device);
	return status;
}
