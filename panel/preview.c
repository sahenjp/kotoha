// Renders real candidate windows: panel_preview DICT OUTDIR
// Writes stills for README and testing plus numbered frames of the motion.
#include <cairo.h>
#include <stdio.h>
#include <string.h>

#include "panel.h"

static void type(KtEngine *e, KtSession *s, const char *keys) {
    for (; *keys; keys++) kt_session_key(e, s, *keys == '\n' ? 0xff0d : (unsigned char)*keys, 0);
    kt_session_tick(e, s);
}

// `w` and `h` fix the canvas; zero fits it to the window.
static void render(const KtView *v, PanelStyle style, const PanelMotion *m, int w, int h, const char *path) {
    int pw, ph;
    panel_measure(v, &style, &pw, &ph);
    if (!w) w = pw, h = ph;
    cairo_surface_t *img = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, w * 2, h * 2);
    cairo_t *cr = cairo_create(img);
    cairo_scale(cr, 2, 2);
    if (panel_wanted(v, &style)) panel_draw(cr, v, &style, m);
    cairo_set_operator(cr, CAIRO_OPERATOR_DEST_OVER);
    double g = style.dark ? 0.20 : 0.88;
    cairo_set_source_rgb(cr, g, g, g);
    cairo_paint(cr);
    cairo_destroy(cr);
    cairo_surface_write_to_png(img, path);
    cairo_surface_destroy(img);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    KtEngine *e = kt_engine_new(argv[1], NULL, NULL, NULL, false);
    if (!e) return 1;
    KtSession *s = kt_session_new();
    type(e, s, "otsukaresamadesu\notsukaresamadesu\n");
    kt_session_free(s);
    char path[512];
    const char *cases[] = {"kisha  ", "kikan    ", "kyou  ", "arigatou", "otsuka", "kishanokishahakisha "};
    for (int i = 0; i < 6; i++)
        for (int dark = 0; dark < 2; dark++) {
            s = kt_session_new();
            type(e, s, cases[i]);
            PanelStyle style = {.dark = dark, .font = 14, .family = "Noto Sans CJK JP", .compose = i >= 4};
            snprintf(path, sizeof path, "%s/%d%s.png", argv[2], i, dark ? "d" : "l");
            render(kt_session_view(e, s), style, NULL, 0, 0, path);
            kt_session_free(s);
        }

    // Space at a natural pace, then a burst, then back: one frame per 1/60 s.
    static const int beats[] = {0, 34, 58, 64, 70, 76, 82, 106, 112, 118};
    s = kt_session_new();
    type(e, s, "kisha");
    PanelStyle style = {.dark = true, .font = 14, .family = "Noto Sans CJK JP", .motion = true};
    PanelMotion m = {0};
    int w = 0, h = 0;
    for (int f = 0, b = 0; f < 160; f++) {
        while (b < 10 && beats[b] == f) kt_session_key(e, s, ' ', b++ < 7 ? 0 : 1);
        const KtView *v = kt_session_view(e, s);
        panel_motion_aim(&m, v, true);
        panel_motion_step(&m, 1.0 / 60);
        if (!w) panel_measure(v, &style, &w, &h);
        snprintf(path, sizeof path, "%s/f%03d.png", argv[2], f);
        render(v, style, &m, w, h, path);
    }
    kt_session_free(s);
    kt_engine_free(e);
    return 0;
}
