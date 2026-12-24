// Candidate window as an input-method-v2 popup, placed by the compositor.
#define _GNU_SOURCE
#include <cairo.h>
#include <linux/input-event-codes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <wayland-client.h>

#include "fractional-scale-v1-client-protocol.h"
#include "input-method-unstable-v2-client-protocol.h"
#include "panel.h"
#include "viewporter-client-protocol.h"

typedef struct {
    struct wl_buffer *buffer;
    void *data;
    size_t size;
    int w, h;
    bool busy;
    PanelWayland *owner;
} Buffer;

struct PanelWayland {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_compositor *compositor;
    struct wl_shm *shm;
    struct wl_seat *seat;
    struct wl_pointer *pointer;
    struct wp_viewporter *viewporter;
    struct wp_fractional_scale_manager_v1 *scaler;

    struct wl_surface *surface;
    struct wp_viewport *viewport;
    struct wp_fractional_scale_v1 *fraction;
    struct zwp_input_popup_surface_v2 *popup;
    struct zwp_input_method_v2 *owner;
    Buffer buffers[3];
    struct wl_callback *frame;
    PanelMotion motion;
    double clock;
    int total;  // Size of the list last shown, to spot a new one.

    double scale;
    bool stale;  // The view changed but no buffer was free to draw it.
    // The view stays valid until the session changes, which redraws or hides.
    const KtView *view;
    PanelStyle style;
    bool over;
    double x, y;
    PanelClick click;
    void *data;
};

static void draw(PanelWayland *p);

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void on_frame(void *data, struct wl_callback *callback, uint32_t time) {
    (void)time;
    PanelWayland *p = data;
    wl_callback_destroy(callback);
    p->frame = NULL;
    draw(p);
}

static const struct wl_callback_listener frame_listener = {.done = on_frame};

static void buffer_free(Buffer *b) {
    if (b->buffer) wl_buffer_destroy(b->buffer);
    if (b->data) munmap(b->data, b->size);
    memset(b, 0, sizeof *b);
}

static void on_release(void *data, struct wl_buffer *buffer) {
    (void)buffer;
    Buffer *b = data;
    b->busy = false;
    if (b->owner->stale) draw(b->owner);
}

static const struct wl_buffer_listener buffer_listener = {.release = on_release};

static Buffer *buffer_get(PanelWayland *p, int w, int h) {
    Buffer *b = NULL;
    for (int i = 0; i < 3 && !b; i++)
        if (!p->buffers[i].busy) b = &p->buffers[i];
    if (!b) return NULL;
    if (b->buffer && b->w == w && b->h == h) return b;
    buffer_free(b);
    size_t size = (size_t)w * h * 4;
    int fd = memfd_create("kotoha-panel", MFD_CLOEXEC);
    if (fd < 0) return NULL;
    void *data = ftruncate(fd, size) ? MAP_FAILED : mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (data == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    struct wl_shm_pool *pool = wl_shm_create_pool(p->shm, fd, size);
    *b = (Buffer){.data = data, .size = size, .w = w, .h = h, .owner = p};
    b->buffer = wl_shm_pool_create_buffer(pool, 0, w, h, w * 4, WL_SHM_FORMAT_ARGB8888);
    wl_buffer_add_listener(b->buffer, &buffer_listener, b);
    wl_shm_pool_destroy(pool);
    close(fd);
    return b;
}

static void on_scale(void *data, struct wp_fractional_scale_v1 *f, uint32_t scale) {
    (void)f;
    PanelWayland *p = data;
    if (scale / 120.0 != p->scale) {
        p->scale = scale / 120.0;
        draw(p);
    }
}

static const struct wp_fractional_scale_v1_listener scale_listener = {.preferred_scale = on_scale};

static void on_rect(void *data, struct zwp_input_popup_surface_v2 *popup, int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)data, (void)popup, (void)x, (void)y, (void)w, (void)h;
}

static const struct zwp_input_popup_surface_v2_listener popup_listener = {.text_input_rectangle = on_rect};

static void on_enter(void *data, struct wl_pointer *w, uint32_t serial, struct wl_surface *s, wl_fixed_t x, wl_fixed_t y) {
    (void)w, (void)serial;
    PanelWayland *p = data;
    p->over = s && s == p->surface;
    p->x = wl_fixed_to_double(x);
    p->y = wl_fixed_to_double(y);
}

static void on_leave(void *data, struct wl_pointer *w, uint32_t serial, struct wl_surface *s) {
    (void)w, (void)serial, (void)s;
    ((PanelWayland *)data)->over = false;
}

static void on_motion(void *data, struct wl_pointer *w, uint32_t time, wl_fixed_t x, wl_fixed_t y) {
    (void)w, (void)time;
    PanelWayland *p = data;
    p->x = wl_fixed_to_double(x);
    p->y = wl_fixed_to_double(y);
}

static void on_button(void *data, struct wl_pointer *w, uint32_t serial, uint32_t time, uint32_t button, uint32_t state) {
    (void)w, (void)serial, (void)time;
    PanelWayland *p = data;
    if (!p->over || !p->view || p->stale || button != BTN_LEFT || state != WL_POINTER_BUTTON_STATE_PRESSED) return;
    int row = panel_row_at(p->view, &p->style, p->x, p->y);
    if (row >= 0) p->click(p->data, row);
}

static void on_axis(void *data, struct wl_pointer *w, uint32_t time, uint32_t axis, wl_fixed_t value) {
    (void)data, (void)w, (void)time, (void)axis, (void)value;
}

// The seat is bound at version 1, so later events never arrive.
static const struct wl_pointer_listener pointer_listener = {
    .enter = on_enter, .leave = on_leave, .motion = on_motion, .button = on_button, .axis = on_axis};

static void on_caps(void *data, struct wl_seat *seat, uint32_t caps) {
    PanelWayland *p = data;
    if ((caps & WL_SEAT_CAPABILITY_POINTER) && !p->pointer) {
        p->pointer = wl_seat_get_pointer(seat);
        wl_pointer_add_listener(p->pointer, &pointer_listener, p);
    } else if (!(caps & WL_SEAT_CAPABILITY_POINTER) && p->pointer) {
        wl_pointer_destroy(p->pointer);
        p->pointer = NULL;
        p->over = false;
    }
}

static const struct wl_seat_listener seat_listener = {.capabilities = on_caps};

static void *bind(struct wl_registry *r, uint32_t name, const struct wl_interface *iface, uint32_t version) {
    struct wl_proxy *proxy = wl_registry_bind(r, name, iface, version);
    // Leave the private queue before the server can answer, or events get lost.
    if (proxy) wl_proxy_set_queue(proxy, NULL);
    return proxy;
}

static void on_global(void *data, struct wl_registry *r, uint32_t name, const char *iface, uint32_t version) {
    PanelWayland *p = data;
    if (!strcmp(iface, wl_compositor_interface.name) && !p->compositor)
        p->compositor = bind(r, name, &wl_compositor_interface, version < 4 ? version : 4);
    else if (!strcmp(iface, wl_shm_interface.name) && !p->shm)
        p->shm = bind(r, name, &wl_shm_interface, 1);
    else if (!strcmp(iface, wl_seat_interface.name) && !p->seat) {
        p->seat = bind(r, name, &wl_seat_interface, 1);
        if (p->seat) wl_seat_add_listener(p->seat, &seat_listener, p);
    } else if (!strcmp(iface, wp_viewporter_interface.name) && !p->viewporter)
        p->viewporter = bind(r, name, &wp_viewporter_interface, 1);
    else if (!strcmp(iface, wp_fractional_scale_manager_v1_interface.name) && !p->scaler)
        p->scaler = bind(r, name, &wp_fractional_scale_manager_v1_interface, 1);
}

static void on_global_remove(void *data, struct wl_registry *r, uint32_t name) { (void)data, (void)r, (void)name; }

static const struct wl_registry_listener registry_listener = {.global = on_global, .global_remove = on_global_remove};

PanelWayland *panel_wayland_new(struct wl_display *display, PanelClick click, void *data) {
    PanelWayland *p = calloc(1, sizeof *p);
    if (!p) return NULL;
    p->display = display;
    p->click = click;
    p->data = data;
    p->scale = 1;
    // Collect globals on a private queue; the host dispatches everything later.
    struct wl_event_queue *queue = wl_display_create_queue(display);
    struct wl_display *wrapped = wl_proxy_create_wrapper(display);
    wl_proxy_set_queue((struct wl_proxy *)wrapped, queue);
    p->registry = wl_display_get_registry(wrapped);
    wl_proxy_wrapper_destroy(wrapped);
    wl_registry_add_listener(p->registry, &registry_listener, p);
    wl_display_roundtrip_queue(display, queue);
    wl_proxy_set_queue((struct wl_proxy *)p->registry, NULL);
    wl_event_queue_destroy(queue);
    if (!p->compositor || !p->shm) {
        panel_wayland_free(p);
        return NULL;
    }
    return p;
}

void panel_wayland_hide(PanelWayland *p) {
    p->view = NULL;
    p->stale = false;
    p->over = false;
    p->owner = NULL;
    p->motion = (PanelMotion){0};
    if (p->frame) wl_callback_destroy(p->frame);
    p->frame = NULL;
    if (p->popup && p->surface) {
        // Unmap first, so the compositor repaints what the window covered.
        wl_surface_attach(p->surface, NULL, 0, 0);
        wl_surface_commit(p->surface);
    }
    if (p->popup) zwp_input_popup_surface_v2_destroy(p->popup);
    if (p->fraction) wp_fractional_scale_v1_destroy(p->fraction);
    if (p->viewport) wp_viewport_destroy(p->viewport);
    if (p->surface) wl_surface_destroy(p->surface);
    p->popup = NULL;
    p->fraction = NULL;
    p->viewport = NULL;
    p->surface = NULL;
    for (int i = 0; i < 3; i++) buffer_free(&p->buffers[i]);
    wl_display_flush(p->display);
}

void panel_wayland_free(PanelWayland *p) {
    if (!p) return;
    panel_wayland_hide(p);
    if (p->pointer) wl_pointer_destroy(p->pointer);
    if (p->seat) wl_seat_destroy(p->seat);
    if (p->viewporter) wp_viewporter_destroy(p->viewporter);
    if (p->scaler) wp_fractional_scale_manager_v1_destroy(p->scaler);
    if (p->shm) wl_shm_destroy(p->shm);
    if (p->compositor) wl_compositor_destroy(p->compositor);
    if (p->registry) wl_registry_destroy(p->registry);
    free(p);
}

static void draw(PanelWayland *p) {
    if (!p->view || !p->surface) return;
    double now = seconds();
    bool moving = panel_motion_step(&p->motion, now - p->clock);
    p->clock = now;
    int w, h;
    panel_measure(p->view, &p->style, &w, &h);
    double scale = p->viewport ? p->scale : 1;
    Buffer *b = buffer_get(p, (int)round(w * scale), (int)round(h * scale));
    p->stale = !b;
    if (!b) return;
    cairo_surface_t *img = cairo_image_surface_create_for_data(b->data, CAIRO_FORMAT_ARGB32, b->w, b->h, b->w * 4);
    cairo_t *cr = cairo_create(img);
    cairo_scale(cr, (double)b->w / w, (double)b->h / h);
    panel_draw(cr, p->view, &p->style, &p->motion);
    cairo_destroy(cr);
    cairo_surface_destroy(img);
    if (p->viewport) wp_viewport_set_destination(p->viewport, w, h);
    b->busy = true;
    wl_surface_attach(p->surface, b->buffer, 0, 0);
    wl_surface_damage(p->surface, 0, 0, w, h);
    if (moving && !p->frame) {
        p->frame = wl_surface_frame(p->surface);
        wl_callback_add_listener(p->frame, &frame_listener, p);
    }
    wl_surface_commit(p->surface);
    wl_display_flush(p->display);
}

bool panel_wayland_show(PanelWayland *p, struct zwp_input_method_v2 *im, const KtView *view, const PanelStyle *style) {
    if (p->owner != im) panel_wayland_hide(p);
    if (!p->surface) {
        p->surface = wl_compositor_create_surface(p->compositor);
        p->popup = zwp_input_method_v2_get_input_popup_surface(im, p->surface);
        if (!p->surface || !p->popup) {
            panel_wayland_hide(p);
            return false;
        }
        p->owner = im;
        zwp_input_popup_surface_v2_add_listener(p->popup, &popup_listener, p);
        if (p->viewporter && p->scaler) {
            p->viewport = wp_viewporter_get_viewport(p->viewporter, p->surface);
            p->fraction = wp_fractional_scale_manager_v1_get_fractional_scale(p->scaler, p->surface);
            wp_fractional_scale_v1_add_listener(p->fraction, &scale_listener, p);
        }
    }
    // A new list of another phrase starts afresh; paging lets the bar sweep.
    if (view->total != p->total && view->offset == 0 && view->pick == 0) p->motion.live = false;
    p->total = view->total;
    p->view = view;
    p->style = *style;
    if (!p->frame) p->clock = seconds() - 1.0 / 120;
    panel_motion_aim(&p->motion, view, style->motion);
    draw(p);
    return true;
}
