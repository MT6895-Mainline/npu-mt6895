// SPDX-License-Identifier: MIT
/*
 * Minimal bionic shim for libapuwareutils_v2.mtk.so required by vendor
 * libtflite_mtk.so when running outside Android without APUWareUtilsServer.
 */
#include <stdbool.h>
#include <stdint.h>

__attribute__((visibility("default")))
const char *queryHwConfigInternal(uint32_t *out_len)
{
	if (out_len)
		*out_len = 0;
	return "";
}

__attribute__((visibility("default")))
int32_t acquirePerformanceLockInternal(int32_t hdl, int32_t type, int32_t duration)
{
	(void)type;
	(void)duration;
	return hdl;
}

__attribute__((visibility("default")))
bool releasePerformanceLockInternal(int32_t hdl)
{
	(void)hdl;
	return true;
}
