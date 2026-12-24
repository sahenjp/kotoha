// Types on a virtual keyboard. Reads commands from standard input:
//   t TEXT     type ASCII text        k [S-|C-]NAME   press one key
//   h MS NAME  hold a key
//   w MS       wait                   r MS TEXT       type with MS between keys
#define _GNU_SOURCE
#include <linux/input-event-codes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon.h>

#include "virtual-keyboard-unstable-v1-client-protocol.h"

static struct wl_seat *seat;
static struct zwp_virtual_keyboard_manager_v1 *manager;
static struct zwp_virtual_keyboard_v1 *keyboard;
static struct wl_display *display;

static void global(void *d, struct wl_registry *r, uint32_t name, const char *iface, uint32_t v) {
    if (!strcmp(iface, wl_seat_interface.name)) seat = wl_registry_bind(r, name, &wl_seat_interface, 1);
    if (!strcmp(iface, zwp_virtual_keyboard_manager_v1_interface.name))
        manager = wl_registry_bind(r, name, &zwp_virtual_keyboard_manager_v1_interface, 1);
}
static void gone(void *d, struct wl_registry *r, uint32_t name) {}
static const struct wl_registry_listener listener = {global, gone};

static void nap(int ms) { usleep(ms * 1000); }

static uint32_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void press(int code, int mods, int gap) {
    if (mods) zwp_virtual_keyboard_v1_modifiers(keyboard, mods, 0, 0, 0);
    zwp_virtual_keyboard_v1_key(keyboard, now(), code, 1);
    wl_display_roundtrip(display);
    zwp_virtual_keyboard_v1_key(keyboard, now(), code, 0);
    if (mods) zwp_virtual_keyboard_v1_modifiers(keyboard, 0, 0, 0, 0);
    wl_display_roundtrip(display);
    nap(gap);
}

static void type(struct xkb_keymap *map, const char *text, int gap) {
    for (; *text; text++) {
        for (int level = 0; level < 2; level++)
            for (xkb_keycode_t k = 9; k < 120; k++) {
                const xkb_keysym_t *syms;
                if (xkb_keymap_key_get_syms_by_level(map, k, 0, level, &syms) == 1 && syms[0] == (unsigned char)*text) {
                    press(k - 8, level, gap);
                    goto next;
                }
            }
    next:;
    }
}

int main(void) {
    display = wl_display_connect(NULL);
    if (!display) return 1;
    wl_registry_add_listener(wl_display_get_registry(display), &listener, NULL);
    wl_display_roundtrip(display);
    if (!manager || !seat) return 2;
    struct xkb_context *ctx = xkb_context_new(0);
    struct xkb_rule_names names = {.layout = "us"};
    struct xkb_keymap *map = xkb_keymap_new_from_names(ctx, &names, 0);
    char *text = xkb_keymap_get_as_string(map, XKB_KEYMAP_FORMAT_TEXT_V1);
    size_t size = strlen(text) + 1;
    int fd = memfd_create("keymap", 0);
    if (write(fd, text, size) != (ssize_t)size) return 3;
    keyboard = zwp_virtual_keyboard_manager_v1_create_virtual_keyboard(manager, seat);
    zwp_virtual_keyboard_v1_keymap(keyboard, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, fd, size);
    wl_display_roundtrip(display);

    static const struct {
        const char *name;
        int code;
    } keys[] = {{"space", KEY_SPACE}, {"enter", KEY_ENTER}, {"esc", KEY_ESC},     {"bs", KEY_BACKSPACE},
                {"tab", KEY_TAB},     {"left", KEY_LEFT},   {"right", KEY_RIGHT}, {"up", KEY_UP},
                {"down", KEY_DOWN},   {"F6", KEY_F6},       {"F7", KEY_F7},       {"F10", KEY_F10}};
    char line[512];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        char *arg = line + 2;
        if (line[0] == 't') type(map, arg, 12);
        if (line[0] == 'w') nap(atoi(arg));
        if (line[0] == 'r') {
            char *rest;
            int gap = strtol(arg, &rest, 10);
            type(map, rest + 1, gap);
        }
        if (line[0] == 'h') {
            char *name;
            int ms = strtol(arg, &name, 10);
            for (unsigned i = 0; i < sizeof keys / sizeof *keys; i++)
                if (!strcmp(keys[i].name, name + 1)) {
                    zwp_virtual_keyboard_v1_key(keyboard, now(), keys[i].code, 1);
                    wl_display_roundtrip(display);
                    nap(ms);
                    zwp_virtual_keyboard_v1_key(keyboard, now(), keys[i].code, 0);
                    wl_display_roundtrip(display);
                }
        }
        if (line[0] == 'k') {
            int mods = strstr(arg, "S-") ? 1 : strstr(arg, "C-") ? 4 : 0;
            char *name = mods ? arg + 2 : arg;
            for (unsigned i = 0; i < sizeof keys / sizeof *keys; i++)
                if (!strcmp(keys[i].name, name)) press(keys[i].code, mods, 30);
        }
        printf("ok\n");
        fflush(stdout);
    }
    return 0;
}
