#include "panel.h"

#include <math.h>
#include <pango/pangocairo.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    double r, g, b, a;
} Color;

typedef struct {
    Color back, edge, text, dim, pick, on_pick, dim_on_pick, key;
} Palette;

#define RGB(h, a) {((h) >> 16 & 255) / 255.0, ((h) >> 8 & 255) / 255.0, ((h) & 255) / 255.0, a}

// Ink and paper, with indigo for the selection.
static const Palette LIGHT = {
    .back = RGB(0xfcfcfa, 1),
    .edge = RGB(0x1b2430, 0.13),
    .text = RGB(0x1b2430, 1),
    .dim = RGB(0x6d7684, 1),
    .pick = RGB(0x29527a, 1),
    .on_pick = RGB(0xffffff, 1),
    .dim_on_pick = RGB(0xc3d5e6, 1),
    .key = RGB(0x1b2430, 0.07),
};
static const Palette DARK = {
    .back = RGB(0x1b1e24, 1),
    .edge = RGB(0xffffff, 0.13),
    .text = RGB(0xe9ebee, 1),
    .dim = RGB(0x969eab, 1),
    .pick = RGB(0x3d6c9b, 1),
    .on_pick = RGB(0xffffff, 1),
    .dim_on_pick = RGB(0xcfe0f0, 1),
    .key = RGB(0xffffff, 0.10),
};

#define MAX_ROWS 9
#define MAX_TEXT 420.0

typedef struct {
    double unit;  // One pixel at the default font size.
    double row, pad, label, gap, note, width, height, foot, head;
    int focus;
    bool list;
} Layout;

static PangoContext *context(void) {
    static PangoContext *ctx;
    if (!ctx) {
        ctx = pango_font_map_create_context(pango_cairo_font_map_get_default());
        pango_context_set_language(ctx, pango_language_from_string("ja"));
        cairo_font_options_t *o = cairo_font_options_create();
        // Popups move between scales, so whole-pixel hinting would jitter.
        cairo_font_options_set_antialias(o, CAIRO_ANTIALIAS_GRAY);
        cairo_font_options_set_hint_metrics(o, CAIRO_HINT_METRICS_OFF);
        cairo_font_options_set_hint_style(o, CAIRO_HINT_STYLE_NONE);
        pango_cairo_context_set_font_options(ctx, o);
        cairo_font_options_destroy(o);
    }
    return ctx;
}

static PangoLayout *shape(const char *text, const PanelStyle *s, double size, int weight, double limit) {
    PangoLayout *l = pango_layout_new(context());
    PangoFontDescription *d = pango_font_description_from_string(s->family);
    pango_font_description_set_absolute_size(d, size * PANGO_SCALE);
    pango_font_description_set_weight(d, weight);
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

static double width_of(const char *text, const PanelStyle *s, double size, double limit) {
    PangoLayout *l = shape(text, s, size, PANGO_WEIGHT_NORMAL, limit);
    int w;
    pango_layout_get_size(l, &w, NULL);
    g_object_unref(l);
    return (double)w / PANGO_SCALE;
}

// Draws text centred on `y`; `right` aligns its end to `x`.
static void put(cairo_t *cr, const char *text, const PanelStyle *s, double size, int weight, double limit, Color c,
                double x, double y, bool right) {
    PangoLayout *l = shape(text, s, size, weight, limit);
    int w, h;
    pango_layout_get_size(l, &w, &h);
    if (right) x -= (double)w / PANGO_SCALE;
    cairo_set_source_rgba(cr, c.r, c.g, c.b, c.a);
    cairo_move_to(cr, x, y - (double)h / PANGO_SCALE / 2);
    pango_cairo_show_layout(cr, l);
    g_object_unref(l);
}

static void box(cairo_t *cr, double x, double y, double w, double h, double r) {
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - r, y + r, r, -M_PI / 2, 0);
    cairo_arc(cr, x + w - r, y + h - r, r, 0, M_PI / 2);
    cairo_arc(cr, x + r, y + h - r, r, M_PI / 2, M_PI);
    cairo_arc(cr, x + r, y + r, r, M_PI, M_PI * 1.5);
    cairo_close_path(cr);
}

static void fill(cairo_t *cr, Color c) {
    cairo_set_source_rgba(cr, c.r, c.g, c.b, c.a);
    cairo_fill(cr);
}

bool panel_wanted(const KtView *v, const PanelStyle *s) {
    return v && (v->n_cands > 0 || (v->hint && *v->hint) || (s->compose && v->n_spans > 0));
}

// Up to `n` characters at the start or end of a string.
static void clip(const char *text, int n, bool tail, char *out, size_t cap) {
    glong len = g_utf8_strlen(text, -1);
    const char *from = tail && len > n ? g_utf8_offset_to_pointer(text, len - n) : text;
    const char *to = g_utf8_offset_to_pointer(from, len < n ? len : n);
    snprintf(out, cap, "%.*s", (int)(to - from), from);
}

#define NEAR 7
#define WIDE 28
#define NEAR_BYTES 256

// Neighbours of the focused phrase, for apps that draw no highlight themselves.
static void around(const KtView *v, int focus, int near, char *left, char *right, size_t cap) {
    char joined[2][1024] = {"", ""};
    for (int i = 0; i < v->n_spans; i++) {
        if (i == focus) continue;
        char *j = joined[i > focus];
        size_t used = strlen(j);
        if (used + strlen(v->spans[i].text) < sizeof joined[0]) strcpy(j + used, v->spans[i].text);
    }
    clip(joined[0], near, true, left, cap);
    clip(joined[1], near, false, right, cap);
}

// The end of the preedit before the caret and the start of what follows it.
static void preedit(const KtView *v, char *left, char *right, size_t cap) {
    char all[2048] = "";
    size_t used = 0;
    for (int i = 0; i < v->n_spans; i++) {
        size_t n = strlen(v->spans[i].text);
        if (used + n >= sizeof all) break;
        memcpy(all + used, v->spans[i].text, n + 1);
        used += n;
    }
    size_t at = (size_t)v->caret < used ? (size_t)v->caret : used;
    clip(all + at, WIDE, false, right, cap);
    all[at] = 0;
    clip(all, WIDE, true, left, cap);
}

static Layout arrange(const KtView *v, const PanelStyle *s) {
    double u = s->font / 16;
    Layout l = {.unit = u, .row = 30 * u, .pad = 5 * u, .label = 27 * u, .gap = 22 * u, .list = v->n_cands > 0, .focus = -1};
    if (!l.list) {
        l.row = 28 * u;
        l.label = width_of("Tab", s, s->font * 0.69, 0) + 27 * u;
        bool hint = v->hint && *v->hint;
        if (s->compose) {
            char left[NEAR_BYTES], right[NEAR_BYTES];
            preedit(v, left, right, sizeof left);
            l.row = 32 * u;
            l.note = width_of(left, s, s->font, 0) + width_of(right, s, s->font, 0) + (hint ? 16 : 24) * u;
        }
        l.width = l.note + (hint ? l.label + width_of(v->hint, s, s->font * 0.94, MAX_TEXT * u) + 14 * u : 0);
        l.height = l.row;
        return l;
    }
    double text = 0;
    int rows = v->n_cands < MAX_ROWS ? v->n_cands : MAX_ROWS;
    for (int i = 0; i < rows; i++) {
        text = fmax(text, width_of(v->cands[i].text, s, s->font, MAX_TEXT * u));
        l.note = fmax(l.note, width_of(v->cands[i].note, s, s->font * 0.72, 0));
    }
    if (v->total > rows) l.foot = 21 * u;
    for (int i = 0; i < v->n_spans && (v->n_spans > 1 || s->compose); i++)
        if (v->spans[i].style == KT_FOCUS) l.focus = i;
    l.width = l.pad * 2 + l.label + text + (l.note > 0 ? l.gap + l.note : 0) + 14 * u;
    l.width = fmax(l.width, 128 * u);
    if (l.focus >= 0) {
        char left[NEAR_BYTES], right[NEAR_BYTES];
        around(v, l.focus, s->compose ? WIDE : NEAR, left, right, sizeof left);
        double size = s->font * 0.78;
        l.head = 27 * u;
        l.width = fmax(l.width, width_of(left, s, size, 0) + width_of(v->spans[l.focus].text, s, size, MAX_TEXT * u) +
                                    width_of(right, s, size, 0) + 38 * u);
    }
    l.height = l.pad * 2 + rows * l.row + l.foot + l.head;
    return l;
}

void panel_measure(const KtView *v, const PanelStyle *s, int *w, int *h) {
    Layout l = arrange(v, s);
    *w = (int)ceil(l.width) + PANEL_MARGIN * 2;
    *h = (int)ceil(l.height) + PANEL_MARGIN * 2;
}

int panel_row_at(const KtView *v, const PanelStyle *s, double x, double y) {
    Layout l = arrange(v, s);
    x -= PANEL_MARGIN;
    y -= PANEL_MARGIN + l.pad + l.head;
    if (!l.list || x < 0 || x > l.width || y < 0) return -1;
    int row = (int)(y / l.row);
    return row < v->n_cands ? row : -1;
}

static void shadow(cairo_t *cr, const Layout *l, double r, bool dark) {
    // Stacked outlines fall off smoothly without a blur pass.
    for (int i = PANEL_MARGIN - 2; i > 0; i--) {
        double t = 1 - (double)i / PANEL_MARGIN;
        box(cr, -i, -i + 3, l->width + 2 * i, l->height + 2 * i - 1, r + i);
        fill(cr, (Color){0, 0, 0, (dark ? 0.075 : 0.028) * t * t});
    }
}

void panel_draw(cairo_t *cr, const KtView *v, const PanelStyle *s) {
    const Palette *p = s->dark ? &DARK : &LIGHT;
    Layout l = arrange(v, s);
    double u = l.unit, r = (l.list ? 9 : 8) * u;
    cairo_save(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR);
    cairo_paint(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_OVER);
    cairo_translate(cr, PANEL_MARGIN, PANEL_MARGIN);
    shadow(cr, &l, r, s->dark);
    box(cr, 0, 0, l.width, l.height, r);
    fill(cr, p->back);
    box(cr, 0.5, 0.5, l.width - 1, l.height - 1, r - 0.5);
    cairo_set_source_rgba(cr, p->edge.r, p->edge.g, p->edge.b, p->edge.a);
    cairo_set_line_width(cr, 1);
    cairo_stroke(cr);

    if (!l.list) {
        double y = l.height / 2, w = l.label - 16 * u;
        if (s->compose) {
            char left[NEAR_BYTES], right[NEAR_BYTES];
            preedit(v, left, right, sizeof left);
            double x = 12 * u, caret = x + width_of(left, s, s->font, 0);
            put(cr, left, s, s->font, PANGO_WEIGHT_NORMAL, 0, p->text, x, y, false);
            put(cr, right, s, s->font, PANGO_WEIGHT_NORMAL, 0, p->text, caret, y, false);
            box(cr, caret + 0.5 * u, y - 9 * u, 1.5 * u, 18 * u, 0.7 * u);
            fill(cr, p->pick);
        }
        cairo_translate(cr, l.note, 0);
        if (!v->hint || !*v->hint) {
            cairo_restore(cr);
            return;
        }
        box(cr, 8 * u, y - 8.5 * u, w, 17 * u, 4 * u);
        fill(cr, p->key);
        put(cr, "Tab", s, s->font * 0.69, PANGO_WEIGHT_MEDIUM, 0, p->dim, 13.5 * u, y, false);
        put(cr, v->hint, s, s->font * 0.94, PANGO_WEIGHT_NORMAL, MAX_TEXT * u, p->text, l.label, y, false);
        cairo_restore(cr);
        return;
    }
    if (l.head > 0) {
        char left[NEAR_BYTES], right[NEAR_BYTES];
        around(v, l.focus, s->compose ? WIDE : NEAR, left, right, sizeof left);
        const char *now = v->spans[l.focus].text;
        double size = s->font * 0.78, y = l.head / 2 + 1 * u, x = 14 * u;
        put(cr, left, s, size, PANGO_WEIGHT_NORMAL, 0, p->dim, x, y, false);
        x += width_of(left, s, size, 0) + 5 * u;
        double w = width_of(now, s, size, MAX_TEXT * u);
        box(cr, x - 4 * u, y - 9.5 * u, w + 8 * u, 19 * u, 4 * u);
        fill(cr, p->key);
        put(cr, now, s, size, PANGO_WEIGHT_NORMAL, MAX_TEXT * u, p->text, x, y, false);
        put(cr, right, s, size, PANGO_WEIGHT_NORMAL, 0, p->dim, x + w + 5 * u, y, false);
        cairo_rectangle(cr, 1, l.head, l.width - 2, 1);
        fill(cr, (Color){p->edge.r, p->edge.g, p->edge.b, p->edge.a * 0.6});
    }
    for (int i = 0; i < v->n_cands && i < MAX_ROWS; i++) {
        bool on = i == v->pick;
        double top = l.head + l.pad + i * l.row, y = top + l.row / 2;
        if (on) {
            box(cr, l.pad, top, l.width - l.pad * 2, l.row, 5.5 * u);
            fill(cr, p->pick);
        }
        char num[12];
        snprintf(num, sizeof num, "%d", i + 1);
        put(cr, num, s, s->font * 0.72, PANGO_WEIGHT_MEDIUM, 0, on ? p->dim_on_pick : p->dim, l.pad + 17 * u, y, true);
        put(cr, v->cands[i].text, s, s->font, PANGO_WEIGHT_NORMAL, MAX_TEXT * u, on ? p->on_pick : p->text,
            l.pad + l.label, y, false);
        put(cr, v->cands[i].note, s, s->font * 0.72, PANGO_WEIGHT_NORMAL, 0, on ? p->dim_on_pick : p->dim,
            l.width - l.pad - 10 * u, y, true);
    }
    if (l.foot > 0) {
        double y = l.height - l.pad - l.foot / 2 + 1.5 * u, x0 = l.pad + 10 * u, x1 = l.width - l.pad - 10 * u;
        char pos[32];
        snprintf(pos, sizeof pos, "%d / %d", v->offset + v->pick + 1, v->total);
        double w = width_of(pos, s, s->font * 0.69, 0);
        put(cr, pos, s, s->font * 0.69, PANGO_WEIGHT_NORMAL, 0, p->dim, x1, y, true);
        // The bar shows which part of the list this page covers.
        double len = x1 - w - 12 * u - x0, h = 2.5 * u;
        box(cr, x0, y - h / 2, len, h, h / 2);
        fill(cr, p->key);
        double part = fmax(len * v->n_cands / v->total, 6 * u);
        double at = v->total > v->n_cands ? (double)v->offset / (v->total - v->n_cands) : 0;
        box(cr, x0 + (len - part) * at, y - h / 2, part, h, h / 2);
        fill(cr, p->dim);
    }
    cairo_restore(cr);
}
