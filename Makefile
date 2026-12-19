# SPDX-License-Identifier: MIT
# Build npud (Android bionic arm64) and Debian arm64 client lib/tools/tests.

BUILD_DIR ?= $(CURDIR)/build
HOST_CC   ?= $(if $(wildcard ../../workspace/build/vaapi-cc),$(CURDIR)/../../workspace/build/vaapi-cc,aarch64-linux-gnu-gcc)
CFLAGS    := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude
PUBLIC_HEADERS := include/npu_mt6895.h include/npu_types.h
IPC_HEADERS := internal/npu_proto.h include/npu_types.h

ANDROID_NDK_HOME ?= $(firstword $(wildcard $(HOME)/Android/Sdk/ndk/* /opt/android-ndk*))
NDK_CC ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang

.PHONY: all client daemon test test-headers clean

all: client daemon

client: $(BUILD_DIR)/libnpu-mt6895.so $(BUILD_DIR)/libnpu-mt6895.a $(BUILD_DIR)/npu-cli $(BUILD_DIR)/test-npu

daemon: $(BUILD_DIR)/npud $(BUILD_DIR)/libapuwareutils_v2.mtk.so

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/npu_client.o: lib/npu_client.c $(PUBLIC_HEADERS) $(IPC_HEADERS) | $(BUILD_DIR)
	$(HOST_CC) $(CFLAGS) -Iinternal -fPIC -c $< -o $@

$(BUILD_DIR)/libnpu-mt6895.so: $(BUILD_DIR)/npu_client.o
	$(HOST_CC) -shared -Wl,-soname,libnpu-mt6895.so.1 $< -o $@

$(BUILD_DIR)/libnpu-mt6895.a: $(BUILD_DIR)/npu_client.o
	ar rcs $@ $<

$(BUILD_DIR)/npu-cli: tools/npu_cli.c $(BUILD_DIR)/libnpu-mt6895.a $(PUBLIC_HEADERS)
	$(HOST_CC) $(CFLAGS) $< $(BUILD_DIR)/libnpu-mt6895.a -o $@

$(BUILD_DIR)/test-npu: tests/test_npu.c tests/test_backends.c $(BUILD_DIR)/libnpu-mt6895.a $(PUBLIC_HEADERS)
	$(HOST_CC) $(CFLAGS) tests/test_npu.c tests/test_backends.c $(BUILD_DIR)/libnpu-mt6895.a -lm -o $@

DAEMON_SRCS := daemon/npud.c daemon/ipc.c daemon/scheduler.c daemon/backend_neuron.c \
	       daemon/backend_tflite.c daemon/tflite_import.c daemon/tflite_meta.c daemon/backend_mvpu.c \
	       daemon/backend_graph.c daemon/backend_edma.c

$(BUILD_DIR)/npud: $(DAEMON_SRCS) daemon/npud_internal.h daemon/scheduler.h $(IPC_HEADERS) | $(BUILD_DIR)
	@test -x "$(NDK_CC)" || { echo "Set ANDROID_NDK_HOME to an Android NDK." >&2; exit 1; }
	$(NDK_CC) $(CFLAGS) -Iinternal -D_FORTIFY_SOURCE=2 -Wl,--export-dynamic $(DAEMON_SRCS) -ldl -o $@

test-headers: $(PUBLIC_HEADERS) tests/test_headers.c
	cc $(CFLAGS) -fsyntax-only tests/test_headers.c
	$(CXX) -x c++ -std=c++17 -Wall -Wextra -Werror -Iinclude -fsyntax-only tests/test_headers.c

test: test-headers $(BUILD_DIR)/test-unit $(BUILD_DIR)/test-npud $(BUILD_DIR)/test-client.so $(BUILD_DIR)/mock-neuron.so
	$(BUILD_DIR)/test-unit
	timeout 20s python3 tests/test_rpc.py "$(BUILD_DIR)"

$(BUILD_DIR)/test-npud: $(DAEMON_SRCS) daemon/npud_internal.h daemon/scheduler.h $(IPC_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -pthread $(DAEMON_SRCS) -ldl -o $@

$(BUILD_DIR)/test-client.so: lib/npu_client.c $(PUBLIC_HEADERS) $(IPC_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -shared -fPIC $< -o $@

$(BUILD_DIR)/mock-neuron.so: tests/mock_neuron.c | $(BUILD_DIR)
	cc $(CFLAGS) -shared -fPIC $< -o $@

$(BUILD_DIR)/test-unit: tests/test_unit.c daemon/scheduler.c daemon/tflite_meta.c daemon/npud_internal.h daemon/scheduler.h lib/npu_client.c $(PUBLIC_HEADERS) $(IPC_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -pthread tests/test_unit.c daemon/scheduler.c daemon/tflite_meta.c lib/npu_client.c -o $@

$(BUILD_DIR)/libapuwareutils_v2.mtk.so: daemon/apuware_stub.c | $(BUILD_DIR)
	@test -x "$(NDK_CC)" || { echo "Set ANDROID_NDK_HOME to an Android NDK." >&2; exit 1; }
	$(NDK_CC) -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC $< -o $@

clean:
	rm -rf $(BUILD_DIR)
