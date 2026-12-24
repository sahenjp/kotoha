// kotoha-ime: input method for compositors with input-method-v2.
#define _GNU_SOURCE
#include "app.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <systemd/sd-bus.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon-keysyms.h>
#include <xkbcommon/xkbcommon.h>

#include "input-method-unstable-v2-client-protocol.h"
#include "text-input-unstable-v3-client-protocol.h"
#include "virtual-keyboard-unstable-v1-client-protocol.h"

#define MAX_KEYS 768
#define BADGE_MS 650

// Something to tell the compositor. The queue keeps text and keys in order.
typedef struct Item {
    struct Item *next;
    bool key;
    uint32_t time, code, state;
    char *commit, *preedit;
    int erase, caret;  // In bytes.
} Item;

static struct {
    struct wl_display *display;
    struct wl_seat *seat;
    struct zwp_input_method_manager_v2 *methods;
    struct zwp_virtual_keyboard_manager_v1 *keyboards;
    struct zwp_input_method_v2 *im;
    struct zwp_virtual_keyboard_v1 *out;
    struct zwp_input_method_keyboard_grab_v2 *grab;
    bool hyprland, wlroots;

    // Double-buffered until `done`.
    struct {
        bool enter, leave;
        char *text;
        uint32_t cursor, hint, purpose;
    } next;
    bool active;
    char *text;  // Around the cursor; NULL when the application keeps quiet.
    uint32_t cursor, hint, purpose;
    uint32_t serial;

    Item *head, *tail;
    bool blocked;  // A state is on its way and may yet turn out stale.
    uint32_t sent_serial;

    struct xkb_context *xkb;
    struct xkb_keymap *keymap;
    struct xkb_state *keys;
    bool passed[MAX_KEYS], used[MAX_KEYS];
    int32_t rate, delay;
    uint32_t repeat;
    int64_t repeat_at;

    KtSession *session;
    int64_t tick_at, badge_until;
    PanelWayland *panel;
} w = {.rate = 25, .delay = 600};

App app;
static char font[128] = "Noto Sans CJK JP";
static enum { AUTO, LIGHT, DARK } theme;

int64_t now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000ll + t.tv_nsec / 1000000;
}

bool is_modifier(uint32_t sym) {
    return (sym >= XKB_KEY_Shift_L && sym <= XKB_KEY_Hyper_R) || sym == XKB_KEY_Mode_switch || sym == XKB_KEY_Num_Lock ||
           (sym >= XKB_KEY_ISO_Lock && sym <= XKB_KEY_ISO_Last_Group_Lock);
}

bool is_toggle(uint32_t sym, uint32_t mods) {
    bool ctrl = mods & 4, other = mods & (1 | 8 | 64);
    return (sym == XKB_KEY_Zenkaku_Hankaku && !other) || (sym == XKB_KEY_space && ctrl && !other);
}

// Sending

static void pump(void);

static void item_free(Item *i) {
    free(i->commit);
    free(i->preedit);
    free(i);
}

static void push(Item item) {
    Item *i = malloc(sizeof *i);
    if (!i) return;
    *i = item;
    i->next = NULL;
    if (w.tail) w.tail->next = i;
    else w.head = i;
    w.tail = i;
    pump();
}

static void pop(void) {
    Item *i = w.head;
    w.head = i->next;
    if (!w.head) w.tail = NULL;
    item_free(i);
}

static void on_sync(void *data, struct wl_callback *cb, uint32_t time) {
    wl_callback_destroy(cb);
    w.blocked = false;
    // wlroots drops a commit that crossed a `done`, so send it again. Hyprland
    // applies it regardless, and a second copy would double the text.
    bool lost = w.wlroots && !w.hyprland && w.active && w.serial != w.sent_serial;
    if (w.head && !lost) pop();
    pump();
}

static const struct wl_callback_listener sync_listener = {.done = on_sync};

static void pump(void) {
    while (w.head && !w.blocked) {
        Item *i = w.head;
        if (i->key) {
            if (w.out && w.keymap) zwp_virtual_keyboard_v1_key(w.out, i->time, i->code, i->state);
            pop();
            continue;
        }
        if (!w.active) {
            pop();
            continue;
        }
        if (i->erase) zwp_input_method_v2_delete_surrounding_text(w.im, i->erase, 0);
        if (i->commit) zwp_input_method_v2_commit_string(w.im, i->commit);
        if (i->preedit) zwp_input_method_v2_set_preedit_string(w.im, i->preedit, i->caret, i->caret);
        zwp_input_method_v2_commit(w.im, w.serial);
        w.sent_serial = w.serial;
        w.blocked = true;
        wl_callback_add_listener(wl_display_sync(w.display), &sync_listener, NULL);
    }
}

static void forward(uint32_t time, uint32_t code, uint32_t state) {
    if (code < MAX_KEYS) w.passed[code] = state == WL_KEYBOARD_KEY_STATE_PRESSED;
    push((Item){.key = true, .time = time, .code = code, .state = state});
}

// Showing

static void hide(void) {
    w.badge_until = 0;
    if (w.panel) panel_wayland_hide(w.panel);
}

static int erase_bytes(int chars) {
    if (!w.text) return 0;
    uint32_t at = w.cursor;
    while (chars > 0 && at > 0) {
        do at--;
        while (at > 0 && (w.text[at] & 0xc0) == 0x80);
        chars--;
    }
    return w.cursor - at;
}

static void show(void) {
    const KtView *v = kt_session_view(app.engine, w.session);
    size_t len = 0;
    for (int i = 0; i < v->n_spans; i++) len += strlen(v->spans[i].text);
    Item item = {.erase = erase_bytes(v->delete_before), .caret = v->caret};
    if (*v->commit) item.commit = strdup(v->commit);
    if (len && (item.preedit = calloc(1, len + 1)))
        for (int i = 0; i < v->n_spans; i++) strcat(item.preedit, v->spans[i].text);
    push(item);
    w.badge_until = 0;
    if (!w.panel) return;
    if (panel_wanted(v, &app.style)) panel_wayland_show(w.panel, w.im, v, &app.style);
    else hide();
}

static void badge(void) {
    static KtCand cand = {.note = ""};
    static const KtView view = {.commit = "", .cands = &cand, .n_cands = 1, .pick = -1, .total = 1};
    cand.text = app.on ? "あ" : "A";
    if (w.panel && panel_wayland_show(w.panel, w.im, &view, &app.style)) w.badge_until = now_ms() + BADGE_MS;
}

static void arm(void) {
    int wait = kt_session_wait(w.session);
    w.tick_at = wait > 0 ? now_ms() + wait : 0;
}

static void on_click(void *data, int row) {
    if (w.badge_until) return;
    kt_session_pick(app.engine, w.session, row);
    show();
    arm();
}

// Keys

static bool secret(void) {
    return w.purpose == ZWP_TEXT_INPUT_V3_CONTENT_PURPOSE_PASSWORD || w.purpose == ZWP_TEXT_INPUT_V3_CONTENT_PURPOSE_PIN ||
           w.hint & ZWP_TEXT_INPUT_V3_CONTENT_HINT_HIDDEN_TEXT;
}

// Returns whether the input method used the key.
static bool press(uint32_t code) {
    if (!w.keys || !w.active || secret()) return false;
    uint32_t sym = xkb_state_key_get_one_sym(w.keys, code + 8);
    uint32_t mods = xkb_state_serialize_mods(w.keys, XKB_STATE_MODS_EFFECTIVE);
    if (is_modifier(sym)) return false;
    // A held commit goes first; this key may belong to the application.
    if (kt_session_release(app.engine, w.session)) show();
    if (is_toggle(sym, mods)) {
        if (kt_session_active(w.session)) {
            kt_session_flush(app.engine, w.session);
            show();
        }
        app.on = !app.on;
        w.tick_at = 0;
        badge();
        return true;
    }
    if (!app.on) return false;
    if (!kt_session_active(w.session)) {
        kt_session_private(w.session, w.hint & ZWP_TEXT_INPUT_V3_CONTENT_HINT_SENSITIVE_DATA);
        if (w.text) {
            char *before = strndup(w.text, w.cursor);
            kt_session_context(w.session, before ? before : "");
            free(before);
        }
    }
    bool used = kt_session_key(app.engine, w.session, sym, mods);
    if (used) show();
    arm();
    return used;
}

static void on_key(void *data, struct zwp_input_method_keyboard_grab_v2 *g, uint32_t serial, uint32_t time,
                   uint32_t code, uint32_t state) {
    if (code >= MAX_KEYS) return;
    if (state != WL_KEYBOARD_KEY_STATE_PRESSED) {
        if (w.repeat_at && w.repeat == code) w.repeat_at = 0;
        // Keys pressed before the grab are unknown here, and their owner waits.
        if (!w.used[code]) forward(time, code, state);
        w.used[code] = false;
        return;
    }
    w.repeat_at = 0;
    w.used[code] = press(code);
    if (!w.used[code]) {
        forward(time, code, state);
    } else if (w.rate > 0 && xkb_keymap_key_repeats(w.keymap, code + 8)) {
        w.repeat = code;
        w.repeat_at = now_ms() + w.delay;
    }
}

static void repeat(void) {
    w.repeat_at = now_ms() + 1000 / w.rate;
    if (press(w.repeat)) return;
    // The application takes over, including the rest of the repetition.
    w.repeat_at = 0;
    w.used[w.repeat] = false;
    forward((uint32_t)now_ms(), w.repeat, WL_KEYBOARD_KEY_STATE_PRESSED);
}

static void on_keymap(void *data, struct zwp_input_method_keyboard_grab_v2 *g, uint32_t format, int32_t fd,
                      uint32_t size) {
    char *text = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (format == WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1 && text != MAP_FAILED) {
        struct xkb_keymap *map = xkb_keymap_new_from_buffer(w.xkb, text, strnlen(text, size), XKB_KEYMAP_FORMAT_TEXT_V1,
                                                            XKB_KEYMAP_COMPILE_NO_FLAGS);
        if (map) {
            xkb_state_unref(w.keys);
            xkb_keymap_unref(w.keymap);
            w.keymap = map;
            w.keys = xkb_state_new(map);
            zwp_virtual_keyboard_v1_keymap(w.out, format, fd, size);
        }
    }
    if (text != MAP_FAILED) munmap(text, size);
    close(fd);
}

static void on_modifiers(void *data, struct zwp_input_method_keyboard_grab_v2 *g, uint32_t serial, uint32_t depressed,
                         uint32_t latched, uint32_t locked, uint32_t group) {
    if (!w.keys) return;
    xkb_state_update_mask(w.keys, depressed, latched, locked, 0, 0, group);
    zwp_virtual_keyboard_v1_modifiers(w.out, depressed, latched, locked, group);
}

static void on_repeat_info(void *data, struct zwp_input_method_keyboard_grab_v2 *g, int32_t rate, int32_t delay) {
    w.rate = rate;
    w.delay = delay;
}

static const struct zwp_input_method_keyboard_grab_v2_listener grab_listener = {
    .keymap = on_keymap, .key = on_key, .modifiers = on_modifiers, .repeat_info = on_repeat_info};

// Focus

static void leave(void) {
    w.active = false;
    w.repeat_at = w.tick_at = 0;
    kt_session_reset(w.session);
    kt_session_context(w.session, NULL);
    hide();
    pump();
    for (uint32_t k = 0; k < MAX_KEYS; k++)
        if (w.passed[k]) forward((uint32_t)now_ms(), k, WL_KEYBOARD_KEY_STATE_RELEASED);
    memset(w.used, 0, sizeof w.used);
    if (w.grab) zwp_input_method_keyboard_grab_v2_release(w.grab);
    w.grab = NULL;
}

static void on_activate(void *data, struct zwp_input_method_v2 *im) {
    w.next.enter = true;
    // A fresh activation starts from defaults.
    free(w.next.text);
    w.next.text = NULL;
    w.next.cursor = w.next.hint = w.next.purpose = 0;
}

static void on_deactivate(void *data, struct zwp_input_method_v2 *im) {
    w.next.leave = true;
    w.next.enter = false;
}

static void on_surrounding(void *data, struct zwp_input_method_v2 *im, const char *text, uint32_t cursor,
                           uint32_t anchor) {
    free(w.next.text);
    w.next.text = strdup(text);
    w.next.cursor = cursor <= strlen(text) ? cursor : 0;
}

static void on_cause(void *data, struct zwp_input_method_v2 *im, uint32_t cause) {}

static void on_content(void *data, struct zwp_input_method_v2 *im, uint32_t hint, uint32_t purpose) {
    w.next.hint = hint;
    w.next.purpose = purpose;
}

static void on_done(void *data, struct zwp_input_method_v2 *im) {
    w.serial++;
    if (w.next.leave && w.active) leave();
    free(w.text);
    w.text = w.next.text ? strdup(w.next.text) : NULL;
    w.cursor = w.next.cursor;
    w.hint = w.next.hint;
    w.purpose = w.next.purpose;
    if (w.next.enter && !w.active) {
        w.active = true;
        w.grab = zwp_input_method_v2_grab_keyboard(w.im);
        zwp_input_method_keyboard_grab_v2_add_listener(w.grab, &grab_listener, NULL);
    }
    w.next.enter = w.next.leave = false;
}

static void on_unavailable(void *data, struct zwp_input_method_v2 *im) {
    fputs("kotoha-ime: another input method is running; take over with --replace\n", stderr);
    exit(1);
}

static const struct zwp_input_method_v2_listener im_listener = {
    .activate = on_activate,
    .deactivate = on_deactivate,
    .surrounding_text = on_surrounding,
    .text_change_cause = on_cause,
    .content_type = on_content,
    .done = on_done,
    .unavailable = on_unavailable,
};

static void on_global(void *data, struct wl_registry *r, uint32_t name, const char *iface, uint32_t version) {
    if (!strcmp(iface, wl_seat_interface.name) && !w.seat)
        w.seat = wl_registry_bind(r, name, &wl_seat_interface, 1);
    else if (!strcmp(iface, zwp_input_method_manager_v2_interface.name))
        w.methods = wl_registry_bind(r, name, &zwp_input_method_manager_v2_interface, 1);
    else if (!strcmp(iface, zwp_virtual_keyboard_manager_v1_interface.name))
        w.keyboards = wl_registry_bind(r, name, &zwp_virtual_keyboard_manager_v1_interface, 1);
    else if (!strncmp(iface, "hyprland_", 9))
        w.hyprland = true;
    else if (!strcmp(iface, "zwlr_export_dmabuf_manager_v1"))
        w.wlroots = true;
}

static void on_global_remove(void *data, struct wl_registry *r, uint32_t name) {}

static const struct wl_registry_listener registry_listener = {.global = on_global, .global_remove = on_global_remove};

// Settings

static void data_dir(char *out, size_t cap) {
    const char *base = getenv("XDG_DATA_HOME"), *home = getenv("HOME");
    if (base && *base) snprintf(out, cap, "%s/kotoha", base);
    else snprintf(out, cap, "%s/.local/share/kotoha", home ? home : "");
}

// The user's own copy wins over the packaged file.
static bool locate(const char *variable, const char *const *names, char *out, size_t cap) {
    const char *v = getenv(variable);
    if (v && *v) return snprintf(out, cap, "%s", v), true;
    char dir[2][512];
    data_dir(dir[0], sizeof dir[0]);
    snprintf(dir[1], sizeof dir[1], "%s", KOTOHA_DATA);
    for (int d = 0; d < 2; d++)
        for (int i = 0; names[i]; i++) {
            snprintf(out, cap, "%s/%s", dir[d], names[i]);
            if (!access(out, R_OK)) return true;
        }
    return false;
}

static bool yes(const char *v) { return !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcmp(v, "1"); }

static int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static void configure(KtConfig *c, bool *gpu) {
    *c = (KtConfig){.live = true, .predict = true, .learn = true, .neural = true, .page = 9};
    app.style = (PanelStyle){.dark = true, .font = 14, .family = font, .motion = true};
    char path[600];
    const char *base = getenv("XDG_CONFIG_HOME"), *home = getenv("HOME");
    if (base && *base) snprintf(path, sizeof path, "%s/kotoha/kotoha.conf", base);
    else snprintf(path, sizeof path, "%s/.config/kotoha/kotoha.conf", home ? home : "");
    FILE *f = fopen(path, "re");
    char line[256], key[32], v[128];
    while (f && fgets(line, sizeof line, f)) {
        if (*line == '#' || sscanf(line, " %31[A-Za-z] = %127[^\n]", key, v) != 2) continue;
        for (size_t n = strlen(v); n && strchr(" \t\r", v[n - 1]);) v[--n] = 0;
        if (!strcmp(key, "Active")) app.on = yes(v);
        else if (!strcmp(key, "Live")) c->live = yes(v);
        else if (!strcmp(key, "Predict")) c->predict = yes(v);
        else if (!strcmp(key, "Learn")) c->learn = yes(v);
        else if (!strcmp(key, "Neural")) c->neural = yes(v);
        else if (!strcmp(key, "WideSpace")) c->wide_space = yes(v);
        else if (!strcmp(key, "Gpu")) *gpu = yes(v);
        else if (!strcmp(key, "Motion")) app.style.motion = yes(v);
        else if (!strcmp(key, "PageSize")) c->page = clamp(atoi(v), 3, 9);
        else if (!strcmp(key, "FontSize")) app.style.font = clamp(atoi(v), 10, 32);
        else if (!strcmp(key, "Font")) snprintf(font, sizeof font, "%s", v);
        else if (!strcmp(key, "Theme")) theme = !strcasecmp(v, "light") ? LIGHT : !strcasecmp(v, "dark") ? DARK : AUTO;
        else fprintf(stderr, "kotoha-ime: unknown setting %s\n", key);
    }
    if (f) fclose(f);
    if (theme != AUTO) app.style.dark = theme == DARK;
}

static void open_engine(const KtConfig *c, bool gpu) {
    char dict[600], model[600], memory[600], dir[512];
    const char *program = getenv("KOTOHA_PROGRAM");
    if (!locate("KOTOHA_DICT", (const char *[]){"kotoha.dict", NULL}, dict, sizeof dict)) {
        fputs("kotoha-ime: kotoha.dict is missing\n", stderr);
        exit(1);
    }
    bool found = locate("KOTOHA_MODEL",
                        (const char *[]){"kotoha-ultra-90m-v1-Q8_0.gguf", "kotoha-ultra-90m-v1-Q4_K_M.gguf", NULL}, model,
                        sizeof model);
    data_dir(dir, sizeof dir);
    mkdir(dir, 0700);
    snprintf(memory, sizeof memory, "%s/memory.tsv", dir);
    app.engine = kt_engine_new(dict, memory, program ? program : KOTOHA_LIBEXEC "/kotoha",
                               found && c->neural ? model : NULL, gpu);
    if (!app.engine) {
        fprintf(stderr, "kotoha-ime: cannot read %s\n", dict);
        exit(1);
    }
    kt_engine_config(app.engine, c);
}

// Desktop

#define PORTAL "org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop", "org.freedesktop.portal.Settings"

static void take_scheme(sd_bus_message *m) {
    uint32_t v;
    if (theme == AUTO && sd_bus_message_read(m, "v", "u", &v) >= 0) app.style.dark = v == 1;
}

static int on_setting(sd_bus_message *m, void *data, sd_bus_error *e) {
    const char *space, *key;
    if (sd_bus_message_read(m, "ss", &space, &key) >= 0 && !strcmp(space, "org.freedesktop.appearance") &&
        !strcmp(key, "color-scheme"))
        take_scheme(m);
    return 0;
}

static int on_scheme(sd_bus_message *m, void *data, sd_bus_error *e) {
    if (!sd_bus_message_is_method_error(m, NULL)) take_scheme(m);
    return 0;
}

static void follow_scheme(sd_bus *bus) {
    sd_bus_match_signal_async(bus, NULL, PORTAL, "SettingChanged", on_setting, NULL, NULL);
    sd_bus_call_method_async(bus, NULL, PORTAL, "ReadOne", on_scheme, NULL, "ss", "org.freedesktop.appearance",
                             "color-scheme");
}

static void stop_fcitx(sd_bus *bus) {
    static const char name[] = "org.fcitx.Fcitx5";
    if (sd_bus_call_method(bus, name, "/controller", "org.fcitx.Fcitx.Controller1", "Exit", NULL, NULL, NULL) < 0) return;
    for (int i = 0; i < 60; i++) {
        sd_bus_message *m = NULL;
        int owned = 0;
        int r = sd_bus_call_method(bus, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                                   "NameHasOwner", NULL, &m, "s", name);
        if (r >= 0) sd_bus_message_read(m, "b", &owned);
        sd_bus_message_unref(m);
        if (!owned) break;
        usleep(50000);
    }
    // The name goes first; the compositor notices the closed socket right after.
    usleep(200000);
}

// Keeps one instance per session. The descriptor stays open for the lock.
static void claim(bool replace) {
    char path[600];
    const char *run = getenv("XDG_RUNTIME_DIR"), *display = getenv("WAYLAND_DISPLAY");
    snprintf(path, sizeof path, "%s/kotoha-ime-%s.pid", run ? run : "/tmp", display && !strchr(display, '/') ? display : "0");
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) return;
    char text[16] = "";
    if (flock(fd, LOCK_EX | LOCK_NB)) {
        pid_t pid = read(fd, text, sizeof text - 1) > 0 ? atoi(text) : 0;
        if (!replace || pid <= 1) {
            fputs("kotoha-ime: already running\n", stderr);
            exit(1);
        }
        kill(pid, SIGTERM);
        flock(fd, LOCK_EX);
        usleep(100000);
    }
    int n = snprintf(text, sizeof text, "%d\n", getpid());
    if (ftruncate(fd, 0) || pwrite(fd, text, n, 0) != n) perror("kotoha-ime");
}

static void sooner(int64_t *at, int64_t other) {
    if (other && (!*at || other < *at)) *at = other;
}

int main(int argc, char **argv) {
    bool replace = argc == 2 && !strcmp(argv[1], "--replace");
    if (argc > 1 && !replace) {
        puts("usage: kotoha-ime [--replace]\n\n--replace stops Fcitx5 or a running copy first.\n"
             "Settings: ~/.config/kotoha/kotoha.conf");
        return strcmp(argv[1], "--help") ? 2 : 0;
    }
    signal(SIGPIPE, SIG_IGN);
    w.display = wl_display_connect(NULL);
    if (!w.display) {
        fputs("kotoha-ime: no Wayland session\n", stderr);
        return 1;
    }
    sd_bus *bus = NULL;
    if (sd_bus_open_user(&bus) < 0) bus = NULL;
    claim(replace);
    if (replace && bus) stop_fcitx(bus);

    wl_registry_add_listener(wl_display_get_registry(w.display), &registry_listener, NULL);
    wl_display_roundtrip(w.display);
    if (!w.seat || !w.methods || !w.keyboards) {
        fputs("kotoha-ime: this compositor does not support input-method-v2\n", stderr);
        return 1;
    }
    KtConfig config;
    bool gpu = true;
    configure(&config, &gpu);
    w.xkb = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
    w.im = zwp_input_method_manager_v2_get_input_method(w.methods, w.seat);
    zwp_input_method_v2_add_listener(w.im, &im_listener, NULL);
    w.session = kt_session_new();
    w.out = zwp_virtual_keyboard_manager_v1_create_virtual_keyboard(w.keyboards, w.seat);
    // Learns about a rival before the model is loaded for nothing.
    wl_display_roundtrip(w.display);
    open_engine(&config, gpu);
    if (bus) follow_scheme(bus);
    w.panel = panel_wayland_new(w.display, on_click, NULL);
    Xim *xim = xim_new();

    for (;;) {
        // Earlier replies can leave events buffered where poll cannot see them.
        if (xim) xim_dispatch(xim);
        while (bus && sd_bus_process(bus, NULL) > 0) {}
        if (bus) sd_bus_flush(bus);
        while (wl_display_prepare_read(w.display)) wl_display_dispatch_pending(w.display);
        if (wl_display_flush(w.display) < 0 && errno != EAGAIN) return 1;
        int64_t at = 0;
        sooner(&at, w.repeat_at);
        sooner(&at, w.tick_at);
        sooner(&at, w.badge_until);
        if (xim) sooner(&at, xim_deadline(xim));
        int64_t left = at ? at - now_ms() : -1;
        if (at && left < 0) left = 0;
        struct pollfd fds[] = {
            {wl_display_get_fd(w.display), POLLIN, 0},
            {kt_engine_event(app.engine), POLLIN, 0},
            {bus ? sd_bus_get_fd(bus) : -1, POLLIN, 0},
            {xim ? xim_fd(xim) : -1, POLLIN, 0},
        };
        poll(fds, 4, (int)left);
        if (fds[0].revents & POLLIN) wl_display_read_events(w.display);
        else wl_display_cancel_read(w.display);
        if (fds[0].revents & (POLLERR | POLLHUP)) return 0;
        if (wl_display_dispatch_pending(w.display) < 0) return 1;

        if (fds[1].revents & POLLIN) {
            kt_engine_drain(app.engine);
            if (w.active && kt_session_poll(app.engine, w.session)) {
                show();
                arm();
            }
            if (xim) xim_poll(xim);
        }
        int64_t now = now_ms();
        if (w.repeat_at && now >= w.repeat_at) repeat();
        if (w.tick_at && now >= w.tick_at) {
            w.tick_at = 0;
            if (kt_session_tick(app.engine, w.session)) show();
        }
        if (w.badge_until && now >= w.badge_until) hide();
        if (xim && xim_deadline(xim) && now >= xim_deadline(xim)) xim_tick(xim);
    }
}
