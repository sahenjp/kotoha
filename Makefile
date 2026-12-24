PREFIX ?= /usr
LIBDIR ?= $(PREFIX)/lib
DATADIR ?= $(PREFIX)/share
DATA ?= data
CC = clang
B = target/front

PKGS = pangocairo cairo-xcb xcb xcb-imdkit xkbcommon xkbcommon-x11 wayland-client libsystemd
WARN = -Wall -Wextra -Wno-unused-parameter
FLAGS = -std=gnu17 -O2 -g1 $(WARN) $(DEFS) -Iengine/include -Ipanel -Ifront -I$(B) $(shell pkg-config --cflags $(PKGS))
DEFS = -DKOTOHA_DATA='"$(DATADIR)/kotoha"' -DKOTOHA_LIBEXEC='"$(LIBDIR)/kotoha"'

PROTO = viewporter fractional-scale-v1 input-method-unstable-v2 virtual-keyboard-unstable-v1 text-input-unstable-v3
VPATH = /usr/share/wayland-protocols/stable/viewporter:/usr/share/wayland-protocols/staging/fractional-scale:/usr/share/wayland-protocols/unstable/text-input:front/protocols
HEADERS = $(PROTO:%=$(B)/%-client-protocol.h)
OBJS = $(B)/main.o $(B)/settings.o $(B)/xim.o $(B)/panel.o $(B)/canvas_cairo.o $(B)/wayland.o $(B)/x11.o $(PROTO:%=$(B)/%.o)
RUST = $(wildcard engine/src/* engine/asm/* engine/csrc/*) engine/build.rs engine/Cargo.toml

all: $(B)/kotoha-ime target/release/kotoha target/kotoha.dict

# The front end's copy of the engine leaves llama.cpp to the separate process.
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

$(B)/%.o: panel/%.c panel/panel.h panel/canvas.h engine/include/kotoha.h $(HEADERS)
	$(CC) $(FLAGS) -c $< -o $@

$(B)/%.o: front/%.c front/app.h front/settings.h panel/panel.h engine/include/kotoha.h $(HEADERS)
	$(CC) $(FLAGS) -c $< -o $@

$(B)/kotoha-ime: $(OBJS) $(B)/release/libkotoha.a
	$(CC) -o $@ $^ -Wl,--gc-sections $(shell pkg-config --libs $(PKGS)) -lm -lpthread -ldl

$(B)/preview: panel/preview.c panel/panel.c panel/canvas_cairo.c panel/panel.h $(B)/release/libkotoha.a
	$(CC) $(FLAGS) panel/preview.c panel/panel.c panel/canvas_cairo.c $(B)/release/libkotoha.a -o $@ $(shell pkg-config --libs pangocairo) -lm -lpthread -ldl

$(B)/vkbd: tests/e2e/vkbd.c $(B)/virtual-keyboard-unstable-v1.c $(B)/virtual-keyboard-unstable-v1-client-protocol.h
	$(CC) $(FLAGS) $< $(B)/virtual-keyboard-unstable-v1.c -o $@ -lwayland-client -lxkbcommon

$(B)/xim-client: tests/e2e/xim.c
	$(CC) -O1 $< -o $@ -lX11

test: target/kotoha.dict
	cargo test --release

e2e: all $(B)/vkbd $(B)/xim-client
	python3 tests/e2e/run.py $${TMPDIR:-/tmp}/kotoha-e2e labwc

install:
	install -Dm755 $(B)/kotoha-ime $(DESTDIR)$(PREFIX)/bin/kotoha-ime
	install -Dm755 target/release/kotoha $(DESTDIR)$(LIBDIR)/kotoha/kotoha
	install -Dm755 packaging/import-history $(DESTDIR)$(LIBDIR)/kotoha/import-history
	install -Dm644 target/kotoha.dict $(DESTDIR)$(DATADIR)/kotoha/kotoha.dict
	install -Dm644 packaging/kotoha.conf $(DESTDIR)$(DATADIR)/kotoha/kotoha.conf.example
	install -Dm644 LICENSE $(DESTDIR)$(DATADIR)/licenses/kotoha-ime/LICENSE
	install -Dm644 data/overlays/THIRD_PARTY_NOTICES.md $(DESTDIR)$(DATADIR)/licenses/kotoha-ime/THIRD_PARTY_NOTICES.md

.PHONY: all test e2e install
.SECONDARY:
