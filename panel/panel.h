// Candidate window: layout and drawing, independent of the window system.
#ifndef KOTOHA_PANEL_H
#define KOTOHA_PANEL_H

#include <cairo.h>
#include <stdbool.h>

#include "kotoha.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    bool dark;
    double font;  // Candidate size in pixels.
    const char *family;
    bool compose;  // The app cannot show the preedit, so the window does.
} PanelStyle;

// Transparent border around the window that holds its shadow.
#define PANEL_MARGIN 12

// Whether `view` has anything to show.
bool panel_wanted(const KtView *view, const PanelStyle *style);
// Outer size in logical pixels, margin included.
void panel_measure(const KtView *view, const PanelStyle *style, int *width, int *height);
void panel_draw(cairo_t *cr, const KtView *view, const PanelStyle *style);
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
