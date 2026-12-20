// SPDX-License-Identifier: MIT
/* Host-only OpenCL double for one no-argument "ping" kernel. The daemon
 * still handles discovery, compilation, dispatch, ownership and release. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static struct _cl_platform_id { int tag; } platform;
static struct _cl_device_id { int tag; } device;
static struct _cl_context { int tag; } context;
static struct _cl_command_queue { int tag; } queue;
struct _cl_program;
struct _cl_kernel;
struct _cl_event;

int clGetPlatformIDs(unsigned n, struct _cl_platform_id **out, unsigned *count)
{
	if (!n) return -1;
	*out = &platform;
	*count = 1;
	return 0;
}

int clGetDeviceIDs(struct _cl_platform_id *p, uint64_t type, unsigned n,
		   struct _cl_device_id **out, unsigned *count)
{
	if (p != &platform || !n || !type) return -1;
	*out = &device;
	*count = 1;
	return 0;
}

struct _cl_context *clCreateContext(const intptr_t *props, unsigned n,
				     struct _cl_device_id *const *devs,
				     void (*cb)(const char *, const void *, size_t, void *),
				     void *arg, int *err)
{
	if (props || n != 1 || *devs != &device || cb || arg) abort();
	*err = 0;
	return &context;
}

struct _cl_command_queue *clCreateCommandQueue(struct _cl_context *ctx, struct _cl_device_id *dev,
					       uint64_t props, int *err)
{
	if (ctx != &context || dev != &device || props) abort();
	*err = 0;
	return &queue;
}

struct _cl_program *clCreateProgramWithSource(struct _cl_context *ctx, unsigned n,
					      const char **src, const size_t *len, int *err)
{
	if (ctx != &context || n != 1 || !*len || !strstr(*src, "ping")) abort();
	*err = 0;
	return malloc(1);
}

int clBuildProgram(struct _cl_program *prog, unsigned n, struct _cl_device_id *const *devs,
		   const char *options, void (*cb)(struct _cl_program *, void *), void *arg)
{
	return !prog || n != 1 || *devs != &device || *options || cb || arg;
}

struct _cl_kernel *clCreateKernel(struct _cl_program *prog, const char *name, int *err)
{
	*err = !prog || strcmp(name, "ping");
	return *err ? NULL : malloc(1);
}

int clEnqueueNDRangeKernel(struct _cl_command_queue *q, struct _cl_kernel *kernel,
			   unsigned dim, const size_t *offset,
			   const size_t *size, const size_t *local, unsigned n,
			   struct _cl_event *const *events, struct _cl_event **event)
{
	return q != &queue || !kernel || dim != 1 || offset || *size != 1 || local || n || events || event;
}

int clFinish(struct _cl_command_queue *q) { return q != &queue; }
int clReleaseKernel(struct _cl_kernel *k) { free(k); return 0; }
int clReleaseProgram(struct _cl_program *p) { free(p); return 0; }
int clReleaseContext(struct _cl_context *ctx) { return ctx != &context; }
int clReleaseCommandQueue(struct _cl_command_queue *q) { return q != &queue; }

/* Required discovery symbols that this kernel cannot use. */
void clGetProgramBuildInfo(void) { abort(); }
void clSetKernelArg(void) { abort(); }
void clCreateBuffer(void) { abort(); }
void clReleaseMemObject(void) { abort(); }
void clEnqueueWriteBuffer(void) { abort(); }
void clEnqueueReadBuffer(void) { abort(); }
