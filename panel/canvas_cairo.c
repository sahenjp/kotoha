#include <cairo.h>
#include <math.h>
#include <pango/pangocairo.h>

#include "canvas.h"

static PangoContext *context(void) {
    static PangoContext *ctx;
    if (!ctx) {
        ctx = pango_font_map_create_context(pango_cairo_font_map_get_default());
        pango_context_set_language(ctx, pango_language_from_string("ja"));
        cairo_font_options_t *o = cairo_font_options_create();
        cairo_font_options_set_antialias(o, CAIRO_ANTIALIAS_GRAY);
        cairo_font_options_set_hint_metrics(o, CAIRO_HINT_METRICS_OFF);
        cairo_font_options_set_hint_style(o, CAIRO_HINT_STYLE_NONE);
        pango_cairo_context_set_font_options(ctx, o);
        cairo_font_options_destroy(o);
    }
    return ctx;
}

static PangoLayout *shape(const char *text, const PanelStyle *s, double size, double limit) {
    PangoLayout *l = pango_layout_new(context());
    PangoFontDescription *d = pango_font_description_from_string(s->family);
    pango_font_description_set_absolute_size(d, size * PANGO_SCALE);
    pango_font_description_set_weight(d, PANGO_WEIGHT_MEDIUM);
    pango_layout_set_font_description(l, d);
    pango_font_description_free(d);
    pango_layout_set_single_paragraph_mode(l, true);
    pango_layout_set_text(l, text, -1);
    if (limit > 0) {
        pango_layout_set_ellipsize(l, PANGO_ELLIPSIZE_MIDDLE);
        int w;
        pango_layout_get_size(l, &w, NULL);
        if (w > limit * PANGO_SCALE) pango_layout_set_width(l, limit * PANGO_SCALE);
    }
    return l;
}

double canvas_width(const char *text, const PanelStyle *s, double size, double limit) {
    PangoLayout *l = shape(text, s, size, limit);
    int w;
    pango_layout_get_size(l, &w, NULL);
    g_object_unref(l);
    return (double)w / PANGO_SCALE;
}

double canvas_text(Canvas *c, const char *text, const PanelStyle *s, double size, double limit, double ink,
                   double alpha, double x, double y, bool right) {
    PangoLayout *l = shape(text, s, size, limit);
    int w, h;
    pango_layout_get_size(l, &w, &h);
    double width = (double)w / PANGO_SCALE;
    cairo_set_source_rgba(c, ink, ink, ink, alpha);
    cairo_move_to(c, right ? x - width : x, y - (double)h / PANGO_SCALE / 2);
    pango_cairo_show_layout(c, l);
    g_object_unref(l);
    return width;
}

static void path(Canvas *c, double x, double y, double w, double h, double r) {
    cairo_new_sub_path(c);
    cairo_arc(c, x + w - r, y + r, r, -M_PI / 2, 0);
    cairo_arc(c, x + w - r, y + h - r, r, 0, M_PI / 2);
    cairo_arc(c, x + r, y + h - r, r, M_PI / 2, M_PI);
    cairo_arc(c, x + r, y + r, r, M_PI, M_PI * 1.5);
    cairo_close_path(c);
}

void canvas_round(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha) {
    path(c, x, y, w, h, r);
    cairo_set_source_rgba(c, ink, ink, ink, alpha);
    cairo_fill(c);
}

void canvas_outline(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha) {
    path(c, x, y, w, h, r);
    cairo_set_source_rgba(c, ink, ink, ink, alpha);
    cairo_set_line_width(c, 1);
    cairo_stroke(c);
}

void canvas_clip(Canvas *c, double x, double y, double w, double h) {
    cairo_rectangle(c, x, y, w, h);
    cairo_clip(c);
}

void canvas_begin(Canvas *c, double x, double y) {
    cairo_save(c);
    cairo_set_operator(c, CAIRO_OPERATOR_CLEAR);
    cairo_paint(c);
    cairo_set_operator(c, CAIRO_OPERATOR_OVER);
    cairo_translate(c, x, y);
}

void canvas_end(Canvas *c) { cairo_restore(c); }
