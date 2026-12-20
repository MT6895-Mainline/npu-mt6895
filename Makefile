# SPDX-License-Identifier: MIT
# Build npud (native Debian arm64 glibc, NeuroPilot 6), optional mvpud (Android
# bionic arm64, stock libmvpu_runtime.so), client library, CLI tools and tests.

BUILD_DIR ?= $(CURDIR)/build
HOST_CC   ?= $(if $(wildcard ../../workspace/build/vaapi-cc),$(CURDIR)/../../workspace/build/vaapi-cc,aarch64-linux-gnu-gcc)
CFLAGS    := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude
PUBLIC_HEADERS := include/npu_mt6895.h include/npu_types.h
IPC_HEADERS := internal/npu_proto.h include/npu_types.h

ANDROID_NDK_HOME ?= $(firstword $(wildcard $(HOME)/Android/Sdk/ndk/* /opt/android-ndk*))
NDK_CC ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang

.PHONY: all client daemon mvpud test test-headers clean

all: client daemon

client: $(BUILD_DIR)/libnpu-mt6895.so $(BUILD_DIR)/libnpu-mt6895.a $(BUILD_DIR)/npu-cli $(BUILD_DIR)/test-npu

daemon: $(BUILD_DIR)/npud

mvpud: $(BUILD_DIR)/mvpud

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/npu_client.o: lib/npu_client.c $(PUBLIC_HEADERS) $(IPC_HEADERS) | $(BUILD_DIR)
	$(HOST_CC) $(CFLAGS) -Iinternal -pthread -fPIC -c $< -o $@

$(BUILD_DIR)/libnpu-mt6895.so: $(BUILD_DIR)/libnpu-mt6895.so.2
	ln -sfn libnpu-mt6895.so.2 $@

$(BUILD_DIR)/libnpu-mt6895.so.2: $(BUILD_DIR)/npu_client.o
	$(HOST_CC) -pthread -shared -Wl,-soname,libnpu-mt6895.so.2 $< -o $@

$(BUILD_DIR)/libnpu-mt6895.a: $(BUILD_DIR)/npu_client.o
	ar rcs $@ $<

$(BUILD_DIR)/npu-cli: tools/npu_cli.c $(BUILD_DIR)/libnpu-mt6895.a $(PUBLIC_HEADERS)
	$(HOST_CC) $(CFLAGS) -pthread $< $(BUILD_DIR)/libnpu-mt6895.a -o $@

$(BUILD_DIR)/test-npu: tests/test_npu.c tests/test_backends.c $(BUILD_DIR)/libnpu-mt6895.a $(PUBLIC_HEADERS)
	$(HOST_CC) $(CFLAGS) -pthread tests/test_npu.c tests/test_backends.c $(BUILD_DIR)/libnpu-mt6895.a -lm -o $@

COMMON_HEADERS := daemon/common.h daemon/job.h $(IPC_HEADERS)
DAEMON_HEADERS := daemon/npud_internal.h daemon/neuron_abi.h daemon/scheduler.h $(COMMON_HEADERS)
COMMON_SRCS := daemon/job.c daemon/ipc.c
DAEMON_SRCS := daemon/npud.c $(COMMON_SRCS) daemon/models.c daemon/inference.c \
	       daemon/scheduler.c daemon/backend_neuron.c \
	       daemon/backend_graph.c daemon/backend_edma.c

$(BUILD_DIR)/npud: $(DAEMON_SRCS) $(DAEMON_HEADERS) | $(BUILD_DIR)
	$(HOST_CC) $(CFLAGS) -Iinternal -D_FORTIFY_SOURCE=2 -pthread -Wl,--export-dynamic $(DAEMON_SRCS) -ldl -o $@

MVPUD_SRCS := daemon/mvpud.c $(COMMON_SRCS) daemon/backend_mvpu.c

$(BUILD_DIR)/mvpud: $(MVPUD_SRCS) daemon/mvpud_internal.h $(COMMON_HEADERS) | $(BUILD_DIR)
	@test -x "$(NDK_CC)" || { echo "Set ANDROID_NDK_HOME to an Android NDK." >&2; exit 1; }
	$(NDK_CC) $(CFLAGS) -Iinternal -D_FORTIFY_SOURCE=2 -Wl,--export-dynamic $(MVPUD_SRCS) -ldl -o $@

test-headers: $(PUBLIC_HEADERS) tests/test_headers.c
	cc $(CFLAGS) -fsyntax-only tests/test_headers.c
	$(CXX) -x c++ -std=c++17 -Wall -Wextra -Werror -Iinclude -fsyntax-only tests/test_headers.c

test: test-headers $(BUILD_DIR)/test-unit $(BUILD_DIR)/test-npud $(BUILD_DIR)/test-mvpud \
      $(BUILD_DIR)/test-client.so $(BUILD_DIR)/mock-neuron.so $(BUILD_DIR)/mock-neuron_v6.so $(BUILD_DIR)/mock-mvpu.so
	$(BUILD_DIR)/test-unit
	python3 tests/test_installer.py
	timeout 20s python3 tests/test_rpc.py "$(BUILD_DIR)"

$(BUILD_DIR)/test-npud: $(DAEMON_SRCS) $(DAEMON_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -pthread $(DAEMON_SRCS) -ldl -o $@

$(BUILD_DIR)/test-client.so: lib/npu_client.c $(PUBLIC_HEADERS) $(IPC_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -pthread -shared -fPIC $< -o $@

$(BUILD_DIR)/test-mvpud: $(MVPUD_SRCS) daemon/mvpud_internal.h $(COMMON_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -pthread $(MVPUD_SRCS) -ldl -o $@

$(BUILD_DIR)/mock-neuron.so $(BUILD_DIR)/mock-neuron_v6.so: daemon/neuron_abi.h

$(BUILD_DIR)/mock-%.so: tests/mock_%.c | $(BUILD_DIR)
	cc $(CFLAGS) -pthread -shared -fPIC $< -o $@

$(BUILD_DIR)/test-unit: tests/test_unit.c daemon/scheduler.c daemon/job.c $(DAEMON_HEADERS) lib/npu_client.c $(PUBLIC_HEADERS) | $(BUILD_DIR)
	cc $(CFLAGS) -Iinternal -pthread tests/test_unit.c daemon/scheduler.c daemon/job.c lib/npu_client.c -o $@

clean:
	rm -rf $(BUILD_DIR)
