/* SPDX-License-Identifier: MIT */
#ifndef NPU_JOB_H
#define NPU_JOB_H

#include <pthread.h>
#include <stdint.h>
#include "npu_types.h"

uint64_t now_us(void);

/* MVPU and EDMA each serialize on their own device lock. */
typedef int (*npu_device_fn)(void *arg, struct npu_profile *profile);
int npu_job_serial(pthread_mutex_t *device, npu_device_fn run, void *arg,
		   struct npu_profile *profile);

#endif
