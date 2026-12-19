# SPDX-License-Identifier: MIT
# Build npud (Android bionic arm64) and Debian arm64 client lib/tools/tests.

BUILD_DIR ?= $(CURDIR)/build
HOST_CC   ?= $(if $(wildcard ../../workspace/build/vaapi-cc),$(CURDIR)/../../workspace/build/vaapi-cc,aarch64-linux-gnu-gcc)
CFLAGS    := -std=c11 -O2 -Wall -Wextra -Werror -Iinclude

ANDROID_NDK_HOME ?= $(firstword $(wildcard $(HOME)/Android/Sdk/ndk/* /opt/android-ndk*))
NDK_CC ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang

.PHONY: all client daemon clean

all: client daemon

client: $(BUILD_DIR)/libnpu-mt6895.so $(BUILD_DIR)/libnpu-mt6895.a $(BUILD_DIR)/npu-cli $(BUILD_DIR)/test-npu

daemon: $(BUILD_DIR)/npud

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/npu_client.o: lib/npu_client.c include/npu_mt6895.h include/npu_proto.h | $(BUILD_DIR)
	$(HOST_CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD_DIR)/libnpu-mt6895.so: $(BUILD_DIR)/npu_client.o
	$(HOST_CC) -shared -Wl,-soname,libnpu-mt6895.so.1 $< -o $@

$(BUILD_DIR)/libnpu-mt6895.a: $(BUILD_DIR)/npu_client.o
	ar rcs $@ $<

$(BUILD_DIR)/npu-cli: tools/npu_cli.c $(BUILD_DIR)/libnpu-mt6895.a include/npu_mt6895.h include/npu_proto.h
	$(HOST_CC) $(CFLAGS) $< $(BUILD_DIR)/libnpu-mt6895.a -o $@

$(BUILD_DIR)/test-npu: tests/test_npu.c $(BUILD_DIR)/libnpu-mt6895.a include/npu_mt6895.h include/npu_proto.h
	$(HOST_CC) $(CFLAGS) $< $(BUILD_DIR)/libnpu-mt6895.a -o $@

$(BUILD_DIR)/npud: daemon/npud.c include/npu_proto.h | $(BUILD_DIR)
	@test -x "$(NDK_CC)" || { echo "Set ANDROID_NDK_HOME to an Android NDK." >&2; exit 1; }
	$(NDK_CC) $(CFLAGS) -D_FORTIFY_SOURCE=2 $< -ldl -o $@

clean:
	rm -rf $(BUILD_DIR)
