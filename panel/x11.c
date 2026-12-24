// Candidate window for X11 clients, including those under XWayland.
#include <cairo-xcb.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <xcb/xcb.h>

#include "panel.h"

struct PanelX11 {
    xcb_connection_t *conn;
    xcb_screen_t *screen;
    xcb_visualtype_t *visual;
    xcb_colormap_t colormap;
    xcb_window_t window;
    cairo_surface_t *surface;
    bool mapped;
};

static xcb_visualtype_t *argb_visual(xcb_screen_t *screen) {
    xcb_depth_iterator_t d = xcb_screen_allowed_depths_iterator(screen);
    for (; d.rem; xcb_depth_next(&d)) {
        if (d.data->depth != 32) continue;
        xcb_visualtype_iterator_t v = xcb_depth_visuals_iterator(d.data);
        for (; v.rem; xcb_visualtype_next(&v))
            if (v.data->_class == XCB_VISUAL_CLASS_TRUE_COLOR) return v.data;
    }
    return NULL;
}

PanelX11 *panel_x11_new(xcb_connection_t *conn, int screen) {
    xcb_screen_iterator_t it = xcb_setup_roots_iterator(xcb_get_setup(conn));
    while (it.rem > 1 && screen-- > 0) xcb_screen_next(&it);
    xcb_visualtype_t *visual = argb_visual(it.data);
    PanelX11 *p = visual ? calloc(1, sizeof *p) : NULL;
    if (!p) return NULL;
    p->conn = conn;
    p->screen = it.data;
    p->visual = visual;
    p->colormap = xcb_generate_id(conn);
    xcb_create_colormap(conn, XCB_COLORMAP_ALLOC_NONE, p->colormap, it.data->root, visual->visual_id);
    p->window = xcb_generate_id(conn);
    uint32_t mask = XCB_CW_BACK_PIXEL | XCB_CW_BORDER_PIXEL | XCB_CW_OVERRIDE_REDIRECT | XCB_CW_COLORMAP;
    uint32_t values[] = {0, 0, 1, p->colormap};
    xcb_create_window(conn, 32, p->window, it.data->root, 0, 0, 1, 1, 0, XCB_WINDOW_CLASS_INPUT_OUTPUT,
                      visual->visual_id, mask, values);
    static const char name[] = "kotoha\0kotoha";
    xcb_change_property(conn, XCB_PROP_MODE_REPLACE, p->window, XCB_ATOM_WM_CLASS, XCB_ATOM_STRING, 8, sizeof name, name);
    p->surface = cairo_xcb_surface_create(conn, p->window, visual, 1, 1);
    return p;
}

void panel_x11_hide(PanelX11 *p) {
    if (!p->mapped) return;
    xcb_unmap_window(p->conn, p->window);
    xcb_flush(p->conn);
    p->mapped = false;
}

void panel_x11_free(PanelX11 *p) {
    if (!p) return;
    cairo_surface_finish(p->surface);
    cairo_surface_destroy(p->surface);
    xcb_destroy_window(p->conn, p->window);
    xcb_free_colormap(p->conn, p->colormap);
    xcb_flush(p->conn);
    free(p);
}

bool panel_x11_show(PanelX11 *p, int x, int y, int h, double scale, const KtView *view, const PanelStyle *style) {
    int lw, lh;
    panel_measure(view, style, &lw, &lh);
    int w = (int)ceil(lw * scale), ph = (int)ceil(lh * scale), m = (int)(PANEL_MARGIN * scale);
    int sw = p->screen->width_in_pixels, sh = p->screen->height_in_pixels;
    int px = x - m, py = y + h - m / 2;
    if (px + w - m > sw) px = sw - w + m;
    if (px < -m) px = -m;
    // Flip above the line when there is no room below it.
    if (py + ph - m > sh && y - ph + m > 0) py = y - ph + m / 2;
    uint32_t values[] = {(uint32_t)px, (uint32_t)py, (uint32_t)w, (uint32_t)ph, XCB_STACK_MODE_ABOVE};
    xcb_configure_window(p->conn, p->window,
                         XCB_CONFIG_WINDOW_X | XCB_CONFIG_WINDOW_Y | XCB_CONFIG_WINDOW_WIDTH |
                             XCB_CONFIG_WINDOW_HEIGHT | XCB_CONFIG_WINDOW_STACK_MODE,
                         values);
    if (!p->mapped) xcb_map_window(p->conn, p->window);
    p->mapped = true;
    cairo_xcb_surface_set_size(p->surface, w, ph);
    // Compose off screen so the window never shows a cleared frame.
    cairo_t *cr = cairo_create(p->surface);
    cairo_push_group(cr);
    cairo_scale(cr, scale, scale);
    panel_draw(cr, view, style, NULL);
    cairo_pop_group_to_source(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_SOURCE);
    cairo_paint(cr);
    cairo_destroy(cr);
    cairo_surface_flush(p->surface);
    xcb_flush(p->conn);
    return true;
}
