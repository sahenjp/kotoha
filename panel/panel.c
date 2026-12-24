#include "panel.h"

#include <math.h>
#include <pango/pangocairo.h>
#include <stdio.h>
#include <string.h>

// Black or white glass. Emphasis comes from size and contrast, never from hue.
typedef struct {
    double back, back_alpha, ink, edge;
} Tone;

static const Tone LIGHT = {.back = 0.985, .back_alpha = 0.90, .ink = 0.04, .edge = 0.16};
static const Tone DARK = {.back = 0.115, .back_alpha = 0.93, .ink = 1.0, .edge = 0.30};

#define MAX_ROWS 9
#define MAX_TEXT 420.0
#define WIDE 28
#define NEAR_BYTES 256

typedef struct {
    double unit;  // One pixel at the default font size.
    double row, tall, pad, text, width, height, head, lead;
    int rows, focus;
} Layout;

// Motion

static bool spring(double *x, double *v, double to, double stiffness, double damping, double dt) {
    for (int i = 0; i < 4; i++) {
        *v += (stiffness * (to - *x) - damping * *v) * dt / 4;
        *x += *v * dt / 4;
    }
    if (fabs(to - *x) > 0.002 || fabs(*v) > 0.02) return true;
    *x = to;
    *v = 0;
    return false;
}

void panel_motion_aim(PanelMotion *m, const KtView *v, bool animate) {
    m->to = v->pick < 0 ? 0 : v->pick;
    // A list that accompanies typing changes on every key and must sit still.
    if (v->pick < 0) animate = m->live = false;
    if (!animate || !m->live) {
        m->head = m->tail = m->to;
        m->head_v = m->tail_v = 0;
        m->open = animate ? 0 : 1;
        m->open_v = 0;
    }
    m->live = v->pick >= 0;
}

bool panel_motion_step(PanelMotion *m, double dt) {
    dt = fmin(dt, 1.0 / 30);
    // The leading edge arrives fast and overshoots a hair; the tail catches up.
    bool a = spring(&m->head, &m->head_v, m->to, 1500, 58, dt);
    bool b = spring(&m->tail, &m->tail_v, m->to, 520, 42, dt);
    bool c = spring(&m->open, &m->open_v, 1, 900, 50, dt);
    return a | b | c;
}

// Text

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

static double width_of(const char *text, const PanelStyle *s, double size, double limit) {
    PangoLayout *l = shape(text, s, size, limit);
    int w;
    pango_layout_get_size(l, &w, NULL);
    g_object_unref(l);
    return (double)w / PANGO_SCALE;
}

// Draws text centred on `y` and returns its width. `right` aligns its end to `x`.
static double put(cairo_t *cr, const char *text, const PanelStyle *s, double size, double limit, double ink,
                  double alpha, double x, double y, bool right) {
    PangoLayout *l = shape(text, s, size, limit);
    int w, h;
    pango_layout_get_size(l, &w, &h);
    double width = (double)w / PANGO_SCALE;
    cairo_set_source_rgba(cr, ink, ink, ink, alpha);
    cairo_move_to(cr, right ? x - width : x, y - (double)h / PANGO_SCALE / 2);
    pango_cairo_show_layout(cr, l);
    g_object_unref(l);
    return width;
}

static void box(cairo_t *cr, double x, double y, double w, double h, double r) {
    cairo_new_sub_path(cr);
    cairo_arc(cr, x + w - r, y + r, r, -M_PI / 2, 0);
    cairo_arc(cr, x + w - r, y + h - r, r, 0, M_PI / 2);
    cairo_arc(cr, x + r, y + h - r, r, M_PI / 2, M_PI);
    cairo_arc(cr, x + r, y + r, r, M_PI, M_PI * 1.5);
    cairo_close_path(cr);
}

// Up to `n` characters at the start or end of a string.
static void clip(const char *text, int n, bool tail, char *out, size_t cap) {
    glong len = g_utf8_strlen(text, -1);
    const char *from = tail && len > n ? g_utf8_offset_to_pointer(text, len - n) : text;
    const char *to = g_utf8_offset_to_pointer(from, len < n ? len : n);
    snprintf(out, cap, "%.*s", (int)(to - from), from);
}

// The preedit on either side of span `focus`, or of the caret when it is -1.
static void around(const KtView *v, int focus, char *left, char *right, size_t cap) {
    char joined[2][1024] = {"", ""};
    size_t at = 0;
    for (int i = 0; i < v->n_spans; i++) {
        const char *t = v->spans[i].text;
        size_t n = strlen(t);
        if (i != focus) {
            size_t cut = focus >= 0 ? (i < focus ? n : 0) : (size_t)v->caret > at ? (size_t)v->caret - at : 0;
            if (cut > n) cut = n;
            size_t a = strlen(joined[0]), b = strlen(joined[1]);
            if (a + n < sizeof joined[0] && b + n < sizeof joined[1]) {
                memcpy(joined[0] + a, t, cut);
                joined[0][a + cut] = 0;
                memcpy(joined[1] + b, t + cut, n - cut + 1);
            }
        }
        at += n;
    }
    clip(joined[0], WIDE, true, left, cap);
    clip(joined[1], WIDE, false, right, cap);
}

// How much larger a chosen candidate is set. Long ones grow less, so that a
// date does not double the width of the window.
static double growth(const char *text, const PanelStyle *s) {
    double room = s->font * 11 / fmax(width_of(text, s, s->font, 0), 1) - 1;
    return fmin(fmax(room, 0.14), 0.5);
}

// Layout

bool panel_wanted(const KtView *v, const PanelStyle *s) {
    return v && (v->n_cands > 0 || (s->compose && v->n_spans > 0));
}

static Layout arrange(const KtView *v, const PanelStyle *s) {
    double u = s->font / 14;
    Layout l = {.unit = u, .row = 21 * u, .tall = 12 * u, .pad = 5 * u, .lead = 22 * u, .focus = -1};
    char left[NEAR_BYTES], right[NEAR_BYTES];
    if (v->n_cands == 0) {
        l.height = 26 * u;
        l.width = 11 * u;
        if (s->compose) {
            around(v, -1, left, right, sizeof left);
            l.text = width_of(left, s, s->font, 0) + width_of(right, s, s->font, 0);
            l.width += l.text + 11 * u;
        }
        return l;
    }
    l.rows = v->n_cands < MAX_ROWS ? v->n_cands : MAX_ROWS;
    if (v->pick < 0) {
        l.tall = 0;
        l.lead = 11 * u;
        for (int i = 0; i < l.rows; i++) l.text = fmax(l.text, width_of(v->cands[i].text, s, s->font, MAX_TEXT * u));
        l.width = l.lead + l.text + (l.rows > 1 ? 40 : 11) * u;
    }
    for (int i = 0; i < l.rows && v->pick >= 0; i++) {
        double w = width_of(v->cands[i].text, s, s->font * (1 + growth(v->cands[i].text, s)), MAX_TEXT * u);
        if (*v->cands[i].note) w += 10 * u + width_of(v->cands[i].note, s, s->font * 0.72, 0);
        l.text = fmax(l.text, w);
    }
    for (int i = 0; i < v->n_spans && s->compose && v->pick >= 0; i++)
        if (v->spans[i].style == KT_FOCUS) l.focus = i;
    if (v->pick >= 0) l.width = fmax(l.lead + l.text + 15 * u, 84 * u);
    if (s->compose && v->pick < 0) {
        around(v, -1, left, right, sizeof left);
        l.head = 25 * u;
        l.width = fmax(l.width, width_of(left, s, s->font, 0) + width_of(right, s, s->font, 0) + 22 * u);
    }
    if (l.focus >= 0) {
        around(v, l.focus, left, right, sizeof left);
        l.head = 24 * u;
        l.width = fmax(l.width, width_of(left, s, s->font * 0.86, 0) + width_of(right, s, s->font * 0.86, 0) +
                                    width_of(v->spans[l.focus].text, s, s->font * 0.86, MAX_TEXT * u) + 24 * u);
    }
    l.height = l.head + l.pad * 2 + l.rows * l.row + l.tall;
    return l;
}

// Share of the extra height row `i` holds while the choice sits at `at`. The
// shares add up to one, so the window keeps its size during motion.
static double swell(double at, int i, int rows) {
    return fmax(0, 1 - fabs(fmin(fmax(at, 0), rows - 1) - i));
}

// Top edge of a fractional row position.
static double top_of(const Layout *l, double at, double row) {
    double y = l->head + l->pad;
    for (int i = 0; i < l->rows; i++) {
        double part = fmin(fmax(row - i, 0), 1);
        y += part * (l->row + l->tall * swell(at, i, l->rows));
    }
    return y;
}

void panel_measure(const KtView *v, const PanelStyle *s, int *w, int *h) {
    Layout l = arrange(v, s);
    *w = (int)ceil(l.width) + PANEL_MARGIN * 2;
    *h = (int)ceil(l.height) + PANEL_MARGIN * 2;
}

int panel_row_at(const KtView *v, const PanelStyle *s, double x, double y) {
    Layout l = arrange(v, s);
    x -= PANEL_MARGIN;
    y -= PANEL_MARGIN;
    if (x < 0 || x > l.width || y < l.head + l.pad) return -1;
    for (int i = 0; i < l.rows; i++)
        if (y < top_of(&l, fmax(v->pick, 0), i + 1)) return i;
    return -1;
}

// Drawing

static void beam(cairo_t *cr, double ink, double x, double y0, double y1, double w) {
    box(cr, x, y0, w, fmax(y1 - y0, w), w / 2);
    cairo_set_source_rgba(cr, ink, ink, ink, 1);
    cairo_fill(cr);
}

static void draw_line(cairo_t *cr, const KtView *v, const PanelStyle *s, const Layout *l, const Tone *t, double y) {
    char left[NEAR_BYTES], right[NEAR_BYTES];
    around(v, -1, left, right, sizeof left);
    double u = l->unit, x = 11 * u, caret = x + put(cr, left, s, s->font, 0, t->ink, 1, x, y, false);
    put(cr, right, s, s->font, 0, t->ink, 1, caret, y, false);
    beam(cr, t->ink, caret + 0.5 * u, y - 8.5 * u, y + 8.5 * u, 2 * u);
}

void panel_draw(cairo_t *cr, const KtView *v, const PanelStyle *s, const PanelMotion *m) {
    const Tone *t = s->dark ? &DARK : &LIGHT;
    const PanelMotion rest = {.to = v->pick, .head = v->pick, .tail = v->pick, .open = 1};
    if (!m) m = &rest;
    Layout l = arrange(v, s);
    double u = l.unit, r = 6 * u, open = fmin(fmax(m->open, 0), 1);
    cairo_save(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_CLEAR);
    cairo_paint(cr);
    cairo_set_operator(cr, CAIRO_OPERATOR_OVER);
    cairo_translate(cr, PANEL_MARGIN, PANEL_MARGIN);

    // The list unrolls from the text; the chosen row is there from frame one.
    double first = l.rows ? top_of(&l, m->head, m->to + 1) + l.pad : l.height;
    double height = l.rows ? first + (l.height - first) * open : l.height;
    box(cr, 0, 0, l.width, height, r);
    cairo_set_source_rgba(cr, t->back, t->back, t->back, t->back_alpha);
    cairo_fill(cr);
    box(cr, 0.5, 0.5, l.width - 1, height - 1, r - 0.5);
    cairo_set_source_rgba(cr, t->ink, t->ink, t->ink, t->edge);
    cairo_set_line_width(cr, 1);
    cairo_stroke(cr);
    box(cr, 0, 0, l.width, height, r);
    cairo_clip(cr);

    if (!l.rows) {
        draw_line(cr, v, s, &l, t, l.height / 2);
        cairo_restore(cr);
        return;
    }
    if (v->pick < 0) {
        if (l.head > 0) draw_line(cr, v, s, &l, t, l.head / 2 + 1 * u);
        for (int i = 0; i < l.rows; i++) {
            double y = l.head + l.pad + (i + 0.5) * l.row;
            put(cr, v->cands[i].text, s, s->font, MAX_TEXT * u, t->ink, i ? 0.62 : 1, l.lead, y, false);
            if (i == 1) put(cr, "Tab", s, s->font * 0.72, 0, t->ink, 0.42, l.width - 9 * u, y, true);
        }
        cairo_restore(cr);
        return;
    }
    if (l.head > 0) {
        char left[NEAR_BYTES], right[NEAR_BYTES];
        around(v, l.focus, left, right, sizeof left);
        double size = s->font * 0.86, x = 10 * u, y = l.head / 2 + 2 * u;
        x += put(cr, left, s, size, 0, t->ink, 0.45, x, y, false);
        double w = put(cr, v->spans[l.focus].text, s, size, MAX_TEXT * u, t->ink, 1, x, y, false);
        cairo_rectangle(cr, x, y + size * 0.72, w, 1);
        cairo_fill(cr);
        put(cr, right, s, size, 0, t->ink, 0.45, x + w, y, false);
    }
    for (int i = 0; i < l.rows; i++) {
        double grow = swell(m->head, i, l.rows);
        double y = (top_of(&l, m->head, i) + top_of(&l, m->head, i + 1)) / 2;
        double alpha = 0.62 + 0.38 * grow;
        char num[12];
        snprintf(num, sizeof num, "%d", i + 1);
        put(cr, num, s, s->font * 0.72, 0, t->ink, 0.42 * (1 - fmin(grow * 2, 1)), 14 * u, y, true);
        double x = l.lead, size = s->font * (1 + growth(v->cands[i].text, s) * grow);
        x += put(cr, v->cands[i].text, s, size, MAX_TEXT * u, t->ink, alpha, x, y, false);
        if (grow > 0.5) {
            put(cr, v->cands[i].note, s, s->font * 0.72, 0, t->ink, 0.6 * (grow * 2 - 1), x + 10 * u, y + 2 * u, false);
        }
    }
    // One bar marks the choice. It stretches between its two edges in flight.
    double a = fmin(m->head, m->tail), b = fmax(m->head, m->tail);
    double y0 = top_of(&l, m->head, a) + 7 * u, y1 = top_of(&l, m->head, b + 1) - 7 * u;
    beam(cr, t->ink, 9 * u, y0, y1, 2.5 * u);
    if (v->total > v->n_cands) {
        double span = l.height - l.head - l.pad * 4, len = fmax(span * v->n_cands / v->total, 8 * u);
        double at = fmin((double)v->offset / (v->total - v->n_cands), 1);
        double y = l.head + l.pad * 2 + (span - len) * at;
        box(cr, l.width - 4 * u, y, 1.5 * u, len, 0.75 * u);
        cairo_set_source_rgba(cr, t->ink, t->ink, t->ink, 0.3);
        cairo_fill(cr);
    }
    cairo_restore(cr);
}
