/* SPDX-License-Identifier: MIT */
#ifndef NEURON_ABI_H
#define NEURON_ABI_H

#include <stddef.h>
#include <stdint.h>

/* NeuroPilot 6 RuntimeV2_1.h and TypesV2.h on arm64. Keep the complete
 * IOBuffer stride even when using offset zero and no extension fields. */
struct nr_tensor {
	void *buffer;
	size_t length;
	int32_t fd;
	int32_t offset;
	uint32_t reserved1;
	uint64_t reserved2;
	uint64_t reserved3;
};

struct nr_request {
	struct nr_tensor *inputs;
	struct nr_tensor *outputs;
};

struct nr_async_request {
	struct nr_tensor *inputs;
	struct nr_tensor *outputs;
	void (*finish)(uint64_t id, void *opaque, int status);
	void *opaque;
};

struct nr_qos_options {
	uint32_t preference;
	uint32_t priority;
	uint8_t boost_value;
	uint8_t max_boost_value;
	uint8_t min_boost_value;
	uint16_t deadline;
	uint16_t abort_time;
	int32_t delayed_power_off_ms;
	uint32_t power_policy;
	uint32_t application_type;
	void *profiled_qos_data;
};

_Static_assert(sizeof(struct nr_tensor) == 48 &&
	       offsetof(struct nr_tensor, fd) == 16 &&
	       offsetof(struct nr_tensor, offset) == 20 &&
	       offsetof(struct nr_tensor, reserved1) == 24 &&
	       offsetof(struct nr_tensor, reserved3) == 40, "Neuron IOBuffer ABI");
_Static_assert(sizeof(struct nr_request) == 16, "Neuron SyncInferenceRequest ABI");
_Static_assert(sizeof(struct nr_async_request) == 32 &&
	       offsetof(struct nr_async_request, finish) == 16 &&
	       offsetof(struct nr_async_request, opaque) == 24, "Neuron AsyncInferenceRequest ABI");
_Static_assert(sizeof(struct nr_qos_options) == 40 &&
	       offsetof(struct nr_qos_options, priority) == 4 &&
	       offsetof(struct nr_qos_options, boost_value) == 8 &&
	       offsetof(struct nr_qos_options, deadline) == 12 &&
	       offsetof(struct nr_qos_options, abort_time) == 14 &&
	       offsetof(struct nr_qos_options, delayed_power_off_ms) == 16 &&
	       offsetof(struct nr_qos_options, profiled_qos_data) == 32, "Neuron QoSOptions ABI");

#endif
