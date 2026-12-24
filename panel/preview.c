// Renders real candidate windows to PNG: panel_preview DICT OUTDIR
#include <stdio.h>
#include <string.h>

#include "panel.h"

static void type(KtEngine *e, KtSession *s, const char *keys) {
    for (; *keys; keys++) {
        unsigned sym = *keys == '\t' ? 0xff09 : *keys == '\n' ? 0xff0d : (unsigned char)*keys;
        kt_session_key(e, s, sym, 0);
    }
}

static void render(KtEngine *e, const char *keys, bool dark, bool compose, const char *path) {
    KtSession *s = kt_session_new();
    type(e, s, keys);
    const KtView *v = kt_session_view(e, s);
    PanelStyle style = {.dark = dark, .font = 16, .family = "Noto Sans CJK JP", .compose = compose};
    int w, h;
    panel_measure(v, &style, &w, &h);
    cairo_surface_t *img = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, w * 2, h * 2);
    cairo_t *cr = cairo_create(img);
    cairo_scale(cr, 2, 2);
    if (panel_wanted(v, &style)) panel_draw(cr, v, &style);
    cairo_set_operator(cr, CAIRO_OPERATOR_DEST_OVER);
    cairo_set_source_rgb(cr, dark ? 0.16 : 0.93, dark ? 0.17 : 0.93, dark ? 0.19 : 0.94);
    cairo_paint(cr);
    cairo_destroy(cr);
    cairo_surface_write_to_png(img, path);
    cairo_surface_destroy(img);
    kt_session_free(s);
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    KtEngine *e = kt_engine_new(argv[1], NULL, NULL, NULL, false);
    if (!e) return 1;
    KtSession *s = kt_session_new();
    type(e, s, "otsukaresamadesu\notsukaresamadesu\n");
    kt_session_free(s);
    const char *cases[] = {"kisha ", "kikan   ", "kyou ", "sanbyakuen ", "kishanokishahakishadekishashita ", "otsukare",
                           "kyouhaiitenkidesun", "kyouhaiitenkidesune "};
    for (int i = 0; i < 8; i++)
        for (int dark = 0; dark < 2; dark++) {
            char path[512];
            snprintf(path, sizeof path, "%s/%d%s.png", argv[2], i, dark ? "d" : "l");
            render(e, cases[i], dark, i >= 5, path);
        }
    kt_engine_free(e);
    return 0;
}
