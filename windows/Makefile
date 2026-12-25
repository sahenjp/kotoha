# Cross-builds the Windows package with llvm-mingw: make -C windows
MINGW ?= $(HOME)/.cache/kotoha-win/llvm-mingw
# An unpacked llama.cpp release for Windows, and headers of the same version.
LLAMA ?= $(HOME)/.cache/kotoha-win/llama
LLAMA_INCLUDE ?= /usr/include
MODEL ?= ../data/models/kotoha-ultra-90m-v1-Q8_0.gguf
VERSION = $(shell sed -n 's/^version = "\(.*\)"/\1/p' ../engine/Cargo.toml)

T = x86_64-pc-windows-gnullvm
B = ../target/windows
OUT = $(B)/Kotoha
CC64 = $(MINGW)/bin/x86_64-w64-mingw32-clang
CC32 = $(MINGW)/bin/i686-w64-mingw32-clang
RC = $(MINGW)/bin/x86_64-w64-mingw32-windres
FLAGS = -std=c17 -O2 -Wall -Wextra -Wno-unused-parameter -D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00
SHARED = ../front/settings.c ../panel/panel.c
SERVER = server.c setup.c canvas_gdip.c $(SHARED)
TIP = $(wildcard tip/*.c)
RUST = $(wildcard ../engine/src/* ../engine/asm/* ../engine/csrc/*) ../engine/build.rs ../engine/Cargo.toml
CARGO = PATH="$(MINGW)/bin:$$PATH" CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=$(CC64) \
	CC_x86_64_pc_windows_gnullvm=$(CC64) AR_x86_64_pc_windows_gnullvm=$(MINGW)/bin/llvm-ar \
	LLAMA_LIB=$(abspath $(B)/lib) LLAMA_INCLUDE=$(abspath $(B)/include) cargo build --release --target $(T)

all: $(B)/Kotoha-$(VERSION)-windows-x64.zip

$(B)/lib/libllama.a: $(LLAMA)/llama.dll
	mkdir -p $(B)/lib $(B)/include
	cp $(LLAMA_INCLUDE)/llama.h $(LLAMA_INCLUDE)/ggml*.h $(LLAMA_INCLUDE)/gguf.h $(B)/include/
	for n in llama ggml ggml-base; do \
	    $(MINGW)/bin/gendef - $(LLAMA)/$$n.dll > $(B)/lib/$$n.def && \
	    $(MINGW)/bin/llvm-dlltool -m i386:x86-64 -D $$n.dll -d $(B)/lib/$$n.def -l $(B)/lib/lib$$n.a || exit 1; done

$(B)/engine/$(T)/release/libkotoha.a: $(RUST)
	cd .. && $(CARGO) --lib --no-default-features --target-dir target/windows/engine

$(B)/model/$(T)/release/kotoha.exe: $(RUST) $(B)/lib/libllama.a
	cd .. && $(CARGO) --bin kotoha --target-dir target/windows/model

$(OUT)/kotoha-ime.exe: $(SERVER) app.rc app.manifest kotoha.ico wire.h setup.h canvas_gdip.h $(wildcard ../panel/*.h ../front/settings.h) $(B)/engine/$(T)/release/libkotoha.a
	mkdir -p $(OUT)
	$(RC) app.rc $(B)/app.o
	$(CC64) $(FLAGS) -DUNICODE -D_UNICODE -DKT_VERSION='L"$(VERSION)"' -I. -I../panel -I../front -I../engine/include $(SERVER) $(B)/app.o \
	    $(B)/engine/$(T)/release/libkotoha.a -o $@ -static -municode -mwindows -s -lgdiplus -ldwmapi -lshcore \
	    -lole32 -luuid -lshell32 -ladvapi32 -lgdi32 -luser32 -lntdll -lws2_32 -luserenv -lbcrypt -lsynchronization

$(OUT)/kotoha.dll: $(TIP) tip/tip.h tip/guids.h tip/kotoha.def wire.h
	mkdir -p $(OUT)
	$(CC64) $(FLAGS) -shared -static -s $(TIP) tip/kotoha.def -o $@ -lole32 -loleaut32 -luuid -ladvapi32 -luser32

$(OUT)/kotoha32.dll: $(TIP) tip/tip.h tip/guids.h tip/kotoha.def wire.h
	mkdir -p $(OUT)
	$(CC32) $(FLAGS) -shared -static -s $(TIP) tip/kotoha.def -o $@ -lole32 -loleaut32 -luuid -ladvapi32 -luser32

$(OUT)/kotoha.exe: $(B)/model/$(T)/release/kotoha.exe
	mkdir -p $(OUT)
	cp $< $@
	cp $(LLAMA)/llama.dll $(LLAMA)/ggml.dll $(LLAMA)/ggml-base.dll $(LLAMA)/ggml-cpu-*.dll $(OUT)/
	mkdir -p $(OUT)/gpu && cp $(LLAMA)/ggml-vulkan.dll $(OUT)/gpu/
	-cp $(LLAMA)/libomp*.dll $(OUT)/

$(OUT)/kotoha.dict: ../target/kotoha.dict
	mkdir -p $(OUT)
	cp $< $@
	cp $(MODEL) $(OUT)/
	cp ../LICENSE $(OUT)/LICENSE.txt
	cp ../data/overlays/THIRD_PARTY_NOTICES.md $(OUT)/
	cp ../packaging/kotoha.conf $(OUT)/kotoha.conf.example
	cp install.txt $(OUT)/はじめにお読みください.txt
	cp install.cmd $(OUT)/

stage: $(OUT)/kotoha-ime.exe $(OUT)/kotoha.dll $(OUT)/kotoha32.dll $(OUT)/kotoha.exe $(OUT)/kotoha.dict

$(B)/Kotoha-$(VERSION)-windows-x64.zip: stage
	rm -f $@
	cd $(B) && bsdtar -acf $(notdir $@) Kotoha

.PHONY: all stage

.PHONY: desktop
desktop: $(B)/desktop64.exe $(B)/desktop32.exe

$(B)/desktop64.exe: CC = $(CC64)
$(B)/desktop32.exe: CC = $(CC32)
$(B)/desktop64.exe $(B)/desktop32.exe: test/desktop.c tip/guids.h wire.h
	mkdir -p $(B)
	$(CC) $(FLAGS) $< -o $@ -static -lole32 -luuid -lgdi32 -luser32
