PREFIX ?= /usr
LIBDIR ?= $(PREFIX)/lib
DATADIR ?= $(PREFIX)/share
DATA ?= data
CC = clang
CXX = clang++
B = target/addon

PKGS = Fcitx5Core Fcitx5Module Fcitx5Utils pangocairo cairo-xcb xcb wayland-client
WARN = -Wall -Wextra -Wno-unused-parameter
FLAGS = -O2 -g1 -fPIC -fvisibility=hidden $(WARN) -Iengine/include -Ipanel -Ifcitx -I$(B) $(shell pkg-config --cflags $(PKGS))
DEFS = -DKOTOHA_DATA='"$(DATADIR)/kotoha"' -DKOTOHA_LIBEXEC='"$(LIBDIR)/kotoha"'

PROTO = viewporter fractional-scale-v1 input-method-unstable-v2
VPATH = tests/e2e:/usr/share/wayland-protocols/stable/viewporter:/usr/share/wayland-protocols/staging/fractional-scale:fcitx/third_party
HEADERS = $(PROTO:%=$(B)/%-client-protocol.h)
OBJS = $(B)/kotoha.o $(B)/panel.o $(B)/wayland.o $(B)/x11.o $(PROTO:%=$(B)/%.o)
RUST = $(wildcard engine/src/*.rs engine/asm/* engine/csrc/* blood/*.blood) engine/build.rs engine/Cargo.toml

all: $(B)/kotoha.so target/release/kotoha target/kotoha.dict

# The addon's copy of the engine leaves llama.cpp to the separate process.
$(B)/release/libkotoha.a: $(RUST)
	cargo build --release --lib --no-default-features --target-dir $(B)

target/release/kotoha: $(RUST)
	cargo build --release

target/kotoha.dict: target/release/kotoha
	test -e $@ || target/release/kotoha build $(DATA) $@

$(B)/%-client-protocol.h: %.xml
	@mkdir -p $(B)
	wayland-scanner client-header $< $@

$(B)/%.c: %.xml
	@mkdir -p $(B)
	wayland-scanner private-code $< $@

$(PROTO:%=$(B)/%.o): $(B)/%.o: $(B)/%.c
	$(CC) $(FLAGS) -c $< -o $@

$(B)/%.o: panel/%.c panel/panel.h engine/include/kotoha.h $(HEADERS)
	$(CC) $(FLAGS) -c $< -o $@

$(B)/kotoha.o: fcitx/kotoha.cpp panel/panel.h engine/include/kotoha.h $(HEADERS)
	$(CXX) -std=c++20 $(FLAGS) $(DEFS) -c $< -o $@

$(B)/kotoha.so: $(OBJS) $(B)/release/libkotoha.a
	$(CXX) -shared -o $@ $^ -Wl,--exclude-libs,ALL -Wl,--no-undefined -Wl,--gc-sections \
	    $(shell pkg-config --libs $(PKGS)) -lm -lpthread -ldl

$(B)/preview: panel/preview.c panel/panel.c panel/panel.h $(B)/release/libkotoha.a
	$(CC) $(FLAGS) panel/preview.c panel/panel.c $(B)/release/libkotoha.a -o $@ $(shell pkg-config --libs pangocairo) -lm -lpthread -ldl

$(B)/vkbd: tests/e2e/vkbd.c $(B)/virtual-keyboard-unstable-v1.c $(B)/virtual-keyboard-unstable-v1-client-protocol.h
	$(CC) $(FLAGS) $< $(B)/virtual-keyboard-unstable-v1.c -o $@ -lwayland-client -lxkbcommon

$(B)/xim: tests/e2e/xim.c
	$(CC) -O1 $< -o $@ -lX11

test: target/kotoha.dict
	cargo test --release
	cd blood && $${BLOOD:-$$HOME/.blood/bin/blood} test

e2e: all $(B)/vkbd $(B)/xim
	python3 tests/e2e/run.py $${TMPDIR:-/tmp}/kotoha-e2e labwc

install:
	install -Dm755 $(B)/kotoha.so $(DESTDIR)$(LIBDIR)/fcitx5/kotoha.so
	install -Dm755 target/release/kotoha $(DESTDIR)$(LIBDIR)/kotoha/kotoha
	install -Dm644 target/kotoha.dict $(DESTDIR)$(DATADIR)/kotoha/kotoha.dict
	install -Dm644 fcitx/addon.conf $(DESTDIR)$(DATADIR)/fcitx5/addon/kotoha.conf
	install -Dm644 fcitx/inputmethod.conf $(DESTDIR)$(DATADIR)/fcitx5/inputmethod/kotoha.conf
	install -Dm644 fcitx/kotoha.svg $(DESTDIR)$(DATADIR)/icons/hicolor/scalable/apps/fcitx-kotoha.svg
	install -Dm755 packaging/switch $(DESTDIR)$(LIBDIR)/kotoha/switch
	install -Dm755 packaging/import-history $(DESTDIR)$(LIBDIR)/kotoha/import-history
	install -d $(DESTDIR)$(DATADIR)/fcitx5/themes/kotoha-dark
	install -m644 fcitx/theme/kotoha-dark/* $(DESTDIR)$(DATADIR)/fcitx5/themes/kotoha-dark
	install -Dm644 LICENSE $(DESTDIR)$(DATADIR)/licenses/kotoha-ime/LICENSE
	install -Dm644 data/overlays/THIRD_PARTY_NOTICES.md $(DESTDIR)$(DATADIR)/licenses/kotoha-ime/THIRD_PARTY_NOTICES.md

.PHONY: all test e2e install
.SECONDARY:
