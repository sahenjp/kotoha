// XIM server for X11 clients, including those under Xwayland.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xcb-imdkit/encoding.h>
#include <xcb-imdkit/imdkit.h>
#include <xkbcommon/xkbcommon-x11.h>

#include "app.h"

struct Xim {
    xcb_connection_t *conn;
    int screen;
    xcb_window_t root;
    xcb_im_t *im;
    struct xkb_state *keys;
    PanelX11 *panel;
    xcb_im_input_context_t *focus;
    int64_t deadline;
};

static void session_free(void *data) { kt_session_free(data); }

static KtSession *session(xcb_im_input_context_t *ic) { return xcb_im_input_context_get_data(ic); }

static void hide(Xim *x) {
    if (x->panel) panel_x11_hide(x->panel);
}

static void show(Xim *x) {
    const KtView *v = kt_session_view(app.engine, session(x->focus));
    if (*v->commit) {
        size_t len;
        char *text = xcb_utf8_to_compound_text(v->commit, strlen(v->commit), &len);
        if (text) xcb_im_commit_string(x->im, x->focus, XCB_XIM_LOOKUP_CHARS, text, len, 0);
        free(text);
    }
    PanelStyle style = app.style;
    style.compose = true;
    if (!x->panel || !panel_wanted(v, &style)) {
        hide(x);
        return;
    }
    xcb_window_t w = xcb_im_input_context_get_focus_window(x->focus);
    if (!w) w = xcb_im_input_context_get_client_window(x->focus);
    const xcb_im_preedit_attr_t *a = xcb_im_input_context_get_preedit_attr(x->focus);
    xcb_translate_coordinates_cookie_t c =
        xcb_translate_coordinates(x->conn, w, x->root, a->spot_location.x, a->spot_location.y);
    xcb_translate_coordinates_reply_t *r = xcb_translate_coordinates_reply(x->conn, c, NULL);
    if (r) panel_x11_show(x->panel, r->dst_x, r->dst_y, 4, 1, v, &style);
    free(r);
}

static void arm(Xim *x) {
    int wait = x->focus ? kt_session_wait(session(x->focus)) : 0;
    x->deadline = wait > 0 ? now_ms() + wait : 0;
}

static bool on_key(Xim *x, xcb_im_input_context_t *ic, const xcb_key_press_event_t *e) {
    if ((e->response_type & 0x7f) != XCB_KEY_PRESS || !x->keys) return false;
    KtSession *s = session(ic);
    x->focus = ic;
    xkb_state_update_mask(x->keys, e->state & 0xff, 0, 0, 0, 0, e->state >> 13 & 3);
    uint32_t sym = xkb_state_key_get_one_sym(x->keys, e->detail), mods = e->state & 0xff;
    if (is_modifier(sym)) return false;
    // A held commit goes first; this key may belong to the application.
    if (kt_session_release(app.engine, s)) show(x);
    bool used = is_toggle(sym, mods);
    if (used) {
        kt_session_flush(app.engine, s);
        app.on = !app.on;
        show(x);
    } else if (app.on && kt_session_key(app.engine, s, sym, mods)) {
        used = true;
        show(x);
    }
    arm(x);
    return used;
}

static void on_event(xcb_im_t *im, xcb_im_client_t *client, xcb_im_input_context_t *ic,
                     const xcb_im_packet_header_fr_t *hdr, void *frame, void *arg, void *data) {
    (void)client, (void)frame;
    Xim *x = data;
    if (!ic) return;
    switch (hdr->major_opcode) {
        case XCB_XIM_CREATE_IC: {
            KtSession *s = kt_session_new();
            kt_session_context(s, NULL);
            xcb_im_input_context_set_data(ic, s, session_free);
            break;
        }
        case XCB_XIM_FORWARD_EVENT:
            if (!on_key(x, ic, arg)) xcb_im_forward_event(im, ic, arg);
            break;
        case XCB_XIM_SET_IC_FOCUS:
            x->focus = ic;
            break;
        case XCB_XIM_UNSET_IC_FOCUS:
        case XCB_XIM_RESET_IC:
        case XCB_XIM_DESTROY_IC:
            if (session(ic)) kt_session_reset(session(ic));
            if (x->focus == ic) {
                hide(x);
                x->deadline = 0;
                if (hdr->major_opcode != XCB_XIM_RESET_IC) x->focus = NULL;
            }
            break;
        default:
            break;
    }
}

// Clients look for the server that XMODIFIERS names.
static void server_name(char *out, size_t cap) {
    const char *at = getenv("XMODIFIERS");
    at = at ? strstr(at, "@im=") : NULL;
    snprintf(out, cap, "%s", at && at[4] ? at + 4 : "kotoha");
    out[strcspn(out, "@")] = 0;
}

Xim *xim_new(void) {
    if (!getenv("DISPLAY")) return NULL;
    Xim *x = calloc(1, sizeof *x);
    if (!x) return NULL;
    x->conn = xcb_connect(NULL, &x->screen);
    if (xcb_connection_has_error(x->conn)) goto fail;
    xcb_screen_iterator_t it = xcb_setup_roots_iterator(xcb_get_setup(x->conn));
    for (int i = 0; i < x->screen && it.rem > 1; i++) xcb_screen_next(&it);
    x->root = it.data->root;

    struct xkb_context *ctx = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
    if (ctx && xkb_x11_setup_xkb_extension(x->conn, XKB_X11_MIN_MAJOR_XKB_VERSION, XKB_X11_MIN_MINOR_XKB_VERSION,
                                           XKB_X11_SETUP_XKB_EXTENSION_NO_FLAGS, NULL, NULL, NULL, NULL)) {
        int32_t dev = xkb_x11_get_core_keyboard_device_id(x->conn);
        struct xkb_keymap *map = xkb_x11_keymap_new_from_device(ctx, x->conn, dev, XKB_KEYMAP_COMPILE_NO_FLAGS);
        if (map) x->keys = xkb_state_new(map);
        xkb_keymap_unref(map);
    }
    xkb_context_unref(ctx);

    static uint32_t list[] = {
        XCB_IM_PreeditCallbacks | XCB_IM_StatusNothing, XCB_IM_PreeditPosition | XCB_IM_StatusNothing,
        XCB_IM_PreeditNothing | XCB_IM_StatusNothing,   XCB_IM_PreeditCallbacks | XCB_IM_StatusNone,
        XCB_IM_PreeditPosition | XCB_IM_StatusNone,     XCB_IM_PreeditNothing | XCB_IM_StatusNone,
    };
    static char *names[] = {"COMPOUND_TEXT"};
    const xcb_im_styles_t styles = {sizeof list / sizeof *list, list};
    const xcb_im_encodings_t encodings = {1, names};
    char name[64];
    server_name(name, sizeof name);
    xcb_compound_text_init();
    xcb_window_t w = xcb_generate_id(x->conn);
    xcb_create_window(x->conn, XCB_COPY_FROM_PARENT, w, x->root, 0, 0, 1, 1, 0, XCB_WINDOW_CLASS_INPUT_OUTPUT,
                      it.data->root_visual, 0, NULL);
    x->im = xcb_im_create(x->conn, x->screen, w, name, XCB_IM_ALL_LOCALES, &styles, NULL, NULL, &encodings, 0,
                          on_event, x);
    if (!x->im || !xcb_im_open_im(x->im)) {
        fprintf(stderr, "kotoha-ime: X11 input is off; another server is called %s\n", name);
        goto fail;
    }
    x->panel = panel_x11_new(x->conn, x->screen);
    xcb_flush(x->conn);
    return x;
fail:
    if (x->im) xcb_im_destroy(x->im);
    if (x->keys) xkb_state_unref(x->keys);
    xcb_disconnect(x->conn);
    free(x);
    return NULL;
}

int xim_fd(const Xim *x) { return xcb_connection_has_error(x->conn) ? -1 : xcb_get_file_descriptor(x->conn); }

void xim_dispatch(Xim *x) {
    xcb_generic_event_t *e;
    while ((e = xcb_poll_for_event(x->conn))) {
        xcb_im_filter_event(x->im, e);
        free(e);
    }
    xcb_flush(x->conn);
}

void xim_poll(Xim *x) {
    if (!x->focus || !kt_session_poll(app.engine, session(x->focus))) return;
    show(x);
    arm(x);
}

int64_t xim_deadline(const Xim *x) { return x->deadline; }

void xim_tick(Xim *x) {
    x->deadline = 0;
    if (x->focus && kt_session_tick(app.engine, session(x->focus))) show(x);
}
