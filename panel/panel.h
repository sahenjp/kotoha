// Candidate window: layout and drawing, independent of the window system.
#ifndef KOTOHA_PANEL_H
#define KOTOHA_PANEL_H

#include <stdbool.h>

#include "kotoha.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
typedef struct Canvas Canvas;
#elif defined(__APPLE__)
typedef struct CGContext Canvas;  // What CGContextRef points to.
#else
typedef struct _cairo Canvas;  // The same type as cairo_t.
#endif

typedef struct {
    bool dark;
    double font;  // Candidate size in pixels.
    const char *family;
    bool compose;  // The app cannot show the preedit, so the window does.
    bool motion;
} PanelStyle;

// Where the selection is on its way to `to`, in rows. Zero-initialise it.
typedef struct {
    bool live;
    double to;
    double head, head_v, tail, tail_v;
    double open, open_v;
} PanelMotion;

// Points the motion at the current choice; a fresh one starts by unrolling.
void panel_motion_aim(PanelMotion *motion, const KtView *view, bool animate);
// Advances by `dt` seconds. Returns whether another frame is needed.
bool panel_motion_step(PanelMotion *motion, double dt);

// Transparent border that separates the window from the text line.
#define PANEL_MARGIN 4

// Whether `view` has anything to show.
bool panel_wanted(const KtView *view, const PanelStyle *style);
// Outer size in logical pixels, margin included.
void panel_measure(const KtView *view, const PanelStyle *style, int *width, int *height);
// `motion` may be NULL to draw the state at rest.
void panel_draw(Canvas *cr, const KtView *view, const PanelStyle *style, const PanelMotion *motion);
// Row under a point, or -1.
int panel_row_at(const KtView *view, const PanelStyle *style, double x, double y);

struct wl_display;
struct zwp_input_method_v2;
struct xcb_connection_t;

typedef struct PanelWayland PanelWayland;
typedef void (*PanelClick)(void *data, int row);

PanelWayland *panel_wayland_new(struct wl_display *display, PanelClick click, void *data);
void panel_wayland_free(PanelWayland *p);
// Returns false when the compositor cannot show the window.
bool panel_wayland_show(PanelWayland *p, struct zwp_input_method_v2 *im, const KtView *view, const PanelStyle *style);
void panel_wayland_hide(PanelWayland *p);

typedef struct PanelX11 PanelX11;

PanelX11 *panel_x11_new(struct xcb_connection_t *conn, int screen);
void panel_x11_free(PanelX11 *p);
// `x`, `y`, `h` locate the text cursor on the root window.
bool panel_x11_show(PanelX11 *p, int x, int y, int h, double scale, const KtView *view, const PanelStyle *style);
void panel_x11_hide(PanelX11 *p);

#ifdef __cplusplus
}
#endif
#endif
