# Builds the macOS app and installer on a Mac: make -C macos
# A llama.cpp source tree, of the version named in .github/workflows/macos.yml.
LLAMA ?= ../data/llama.cpp
MODEL ?= ../data/models/kotoha-ultra-90m-v1-Q8_0.gguf
# A Developer ID to sign with; "-" signs for this machine only.
SIGN ?= -
VERSION = $(shell sed -n 's/^version = "\(.*\)"/\1/p' ../engine/Cargo.toml)

export MACOSX_DEPLOYMENT_TARGET = 13.0
ARCHS = arm64 x86_64
T_arm64 = aarch64-apple-darwin
T_x86_64 = x86_64-apple-darwin
# llama.cpp's Metal code targets Apple GPUs; Intel Macs run the model on the CPU.
METAL_arm64 = ON
METAL_x86_64 = OFF
# rustc links without compiler-rt, where the version checks in the Metal code live.
GPU_arm64 = -lggml-metal -framework Metal -framework MetalKit $(shell clang -print-runtime-dir)/libclang_rt.osx.a

B = ../target/macos
APP = $(B)/root/Kotoha.app
IN = $(APP)/Contents
FLAGS = -std=gnu17 -O2 -Wall -Wextra -Wno-unused-parameter -I. -I../panel -I../front -I../engine/include
SRC = main.m controller.m window.m canvas_cg.c ../panel/panel.c ../front/settings.c
HEADERS = app.h ../panel/panel.h ../panel/canvas.h ../front/settings.h ../engine/include/kotoha.h
RUST = $(wildcard ../engine/src/* ../engine/asm/* ../engine/csrc/*) ../engine/build.rs ../engine/Cargo.toml

all: $(B)/Kotoha-$(VERSION)-macos.pkg

$(B)/%/llama/lib/libllama.a: $(LLAMA)/CMakeLists.txt
	cmake -S $(LLAMA) -B $(B)/$*/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$(abspath $(B)/$*/llama) \
	    -DCMAKE_SYSTEM_NAME=Darwin -DCMAKE_SYSTEM_PROCESSOR=$* -DCMAKE_OSX_ARCHITECTURES=$* \
	    -DCMAKE_OSX_DEPLOYMENT_TARGET=$(MACOSX_DEPLOYMENT_TARGET) -DBUILD_SHARED_LIBS=OFF \
	    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_METAL=$(METAL_$*) -DGGML_METAL_EMBED_LIBRARY=$(METAL_$*) \
	    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
	    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
	cmake --build $(B)/$*/build --parallel
	cmake --install $(B)/$*/build

# The app's copy of the engine leaves llama.cpp to the separate process.
$(B)/%/libkotoha.a: $(RUST)
	mkdir -p $(@D)
	cd .. && cargo build --locked --release --lib --no-default-features --target $(T_$*) --target-dir target/macos/engine
	cp $(B)/engine/$(T_$*)/release/libkotoha.a $@

$(B)/%/kotoha: $(RUST) $(B)/%/llama/lib/libllama.a
	cd .. && LLAMA_LIB=$(abspath $(B)/$*/llama/lib) LLAMA_INCLUDE=$(abspath $(B)/$*/llama/include) \
	    cargo rustc --locked --release -p kotoha --bin kotoha --target $(T_$*) --target-dir target/macos/model -- \
	    -C link-args="-lggml-cpu $(GPU_$*) -lc++ -framework Foundation -framework Accelerate"
	cp $(B)/model/$(T_$*)/release/kotoha $@

$(B)/%/Kotoha.bin: $(SRC) $(HEADERS) $(B)/%/libkotoha.a
	for f in $(SRC); do \
	    case $$f in *.m) arc=-fobjc-arc;; *) arc=;; esac; \
	    clang -arch $* $(FLAGS) $$arc -c $$f -o $(B)/$*/$$(basename $$f).o || exit 1; done
	clang -arch $* $(addprefix $(B)/$*/,$(addsuffix .o,$(notdir $(SRC)))) $(B)/$*/libkotoha.a -o $@ -Wl,-dead_strip \
	    -framework Cocoa -framework Carbon -framework InputMethodKit -framework QuartzCore

../target/kotoha.dict:
	cd .. && cargo run --locked --release --no-default-features --bin kotoha -- build data target/kotoha.dict

$(IN)/_CodeSignature/CodeResources: $(ARCHS:%=$(B)/%/Kotoha.bin) $(ARCHS:%=$(B)/%/kotoha) ../target/kotoha.dict Info.plist \
    $(wildcard *.pdf *.icns *.lproj/*) ../packaging/kotoha.conf $(MODEL) ../LICENSE ../data/overlays/THIRD_PARTY_NOTICES.md
	rm -rf $(APP)
	mkdir -p $(IN)/MacOS $(IN)/Helpers $(IN)/Resources
	sed 's/@VERSION@/$(VERSION)/; s/@MINIMUM@/$(MACOSX_DEPLOYMENT_TARGET)/' Info.plist > $(IN)/Info.plist
	plutil -lint $(IN)/Info.plist
	lipo -create $(ARCHS:%=$(B)/%/Kotoha.bin) -output $(IN)/MacOS/Kotoha
	lipo -create $(ARCHS:%=$(B)/%/kotoha) -output $(IN)/Helpers/kotoha
	strip -S $(IN)/MacOS/Kotoha $(IN)/Helpers/kotoha
	cp -R ja.lproj en.lproj japanese.pdf roman.pdf Kotoha.icns ../target/kotoha.dict $(MODEL) $(IN)/Resources/
	cp ../LICENSE ../data/overlays/THIRD_PARTY_NOTICES.md $(IN)/Resources/
	# The system owns the input mode here, and the fonts differ.
	sed -e '1s/.*/# 変えたい項目の行頭の # を消し、入力メニューの「設定を反映する」を選んでください。/' \
	    -e '/^# 起動した時点で/d' -e '/^#Active/d' -e 's/Noto Sans CJK JP/HiraginoSans-W4/' \
	    ../packaging/kotoha.conf > $(IN)/Resources/kotoha.conf.example
	codesign --force --sign "$(SIGN)" $(IN)/Helpers/kotoha
	codesign --force --sign "$(SIGN)" $(APP)

$(B)/Kotoha-$(VERSION)-macos.pkg: $(IN)/_CodeSignature/CodeResources component.plist scripts/postinstall
	pkgbuild --root $(B)/root --component-plist component.plist --scripts scripts --install-location "/Library/Input Methods" \
	    --identifier site.kotoha.inputmethod.Kotoha --version $(VERSION) $@

desktop: $(B)/desktop

$(B)/desktop: test/desktop.m
	mkdir -p $(B)
	clang $(ARCHS:%=-arch %) $(FLAGS) -fobjc-arc $< -o $@ -framework Cocoa -framework Carbon

.PHONY: all desktop
.SECONDARY:
