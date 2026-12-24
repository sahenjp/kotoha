// Candidate window drawing on GDI+, through its flat C interface.
#include "canvas_gdip.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct Canvas {
    GpGraphics *g;
    GpGraphics *measure;  // Lives on, because layout runs without a surface.
    GpFontFamily *family;
    GpStringFormat *format;
    char name[128];
};

// Text is measured before there is anything to draw on.
static Canvas shared;

static ARGB color(double ink, double alpha) {
    BYTE v = (BYTE)lround(ink * 255);
    return (ARGB)((DWORD)lround(alpha * 255) << 24 | v << 16 | v << 8 | v);
}

static void setup(GpGraphics *g) {
    GdipSetSmoothingMode(g, SmoothingModeAntiAlias);
    // The panel is opaque on Windows, so ClearType has a background to blend with.
    GdipSetTextRenderingHint(g, TextRenderingHintClearTypeGridFit);
    GdipSetPageUnit(g, UnitPixel);
}

static void prepare(const PanelStyle *s) {
    if (!shared.measure) {
        static GpBitmap *pixel;
        GdipCreateBitmapFromScan0(1, 1, 0, PixelFormat32bppPARGB, NULL, &pixel);
        GdipGetImageGraphicsContext((GpImage *)pixel, &shared.measure);
        setup(shared.measure);
        GpStringFormat *generic;
        GdipStringFormatGetGenericTypographic(&generic);
        GdipCloneStringFormat(generic, &shared.format);
        GdipSetStringFormatFlags(shared.format, StringFormatFlagsNoWrap | StringFormatFlagsMeasureTrailingSpaces |
                                                    StringFormatFlagsNoClip | StringFormatFlagsNoFitBlackBox);
    }
    if (shared.family && !strcmp(shared.name, s->family)) return;
    if (shared.family) GdipDeleteFontFamily(shared.family);
    shared.family = NULL;
    snprintf(shared.name, sizeof shared.name, "%s", s->family);
    WCHAR name[128];
    MultiByteToWideChar(CP_UTF8, 0, s->family, -1, name, 128);
    const WCHAR *tries[] = {name, L"Yu Gothic UI", L"Meiryo UI", L"MS UI Gothic"};
    for (int i = 0; i < 4 && !shared.family; i++)
        if (GdipCreateFontFamilyFromName(tries[i], NULL, &shared.family) != Ok) shared.family = NULL;
    if (!shared.family) GdipGetGenericFontFamilySansSerif(&shared.family);
}

static double measure(const WCHAR *text, int len, GpFont *font) {
    RectF space = {0, 0, 10000, 1000}, box = {0, 0, 0, 0};
    GdipMeasureString(shared.measure, text, len, font, &space, shared.format, &box, NULL, NULL);
    return box.Width;
}

// Converts text and shortens it in the middle until it fits.
static double shape(const char *text, GpFont *font, double limit, WCHAR *out, int cap) {
    int n = MultiByteToWideChar(CP_UTF8, 0, text, -1, out, cap);
    n = n > 0 ? n - 1 : 0;
    double w = n ? measure(out, n, font) : 0;
    while (limit > 0 && w > limit && n > 4) {
        int mid = n / 2, cut = out[mid] == L'…' ? 1 : 0;
        // Drop one unit on each side of the ellipsis.
        memmove(out + mid, out + mid + 1 + cut, (n - mid - cut) * sizeof *out);
        n -= 1 + cut;
        mid = n / 2;
        out[mid] = L'…';
        w = measure(out, n, font);
    }
    out[n] = 0;
    return w;
}

static GpFont *font_of(const PanelStyle *s, double size) {
    GpFont *f = NULL;
    prepare(s);
    GdipCreateFont(shared.family, (REAL)size, FontStyleRegular, UnitPixel, &f);
    return f;
}

double canvas_width(const char *text, const PanelStyle *s, double size, double limit) {
    WCHAR buffer[1024];
    GpFont *f = font_of(s, size);
    double w = shape(text, f, limit, buffer, 1024);
    GdipDeleteFont(f);
    return w;
}

double canvas_text(Canvas *c, const char *text, const PanelStyle *s, double size, double limit, double ink,
                   double alpha, double x, double y, bool right) {
    WCHAR buffer[1024];
    GpFont *f = font_of(s, size);
    double w = shape(text, f, limit, buffer, 1024);
    UINT16 ascent = 0, descent = 0, em = 1;
    GdipGetCellAscent(shared.family, FontStyleRegular, &ascent);
    GdipGetCellDescent(shared.family, FontStyleRegular, &descent);
    GdipGetEmHeight(shared.family, FontStyleRegular, &em);
    double height = size * (ascent + descent) / (em ? em : 1);
    RectF at = {(REAL)(right ? x - w : x), (REAL)round(y - height / 2), 10000, (REAL)height * 2};
    GpSolidFill *fill;
    GdipCreateSolidFill(color(ink, alpha), &fill);
    GdipDrawString(c->g, buffer, -1, f, &at, shared.format, (GpBrush *)fill);
    GdipDeleteBrush((GpBrush *)fill);
    GdipDeleteFont(f);
    return w;
}

static GpPath *path(double x, double y, double w, double h, double r) {
    GpPath *p;
    REAL d = (REAL)(r * 2), l = (REAL)x, t = (REAL)y, right = (REAL)(x + w) - d, bottom = (REAL)(y + h) - d;
    GdipCreatePath(FillModeAlternate, &p);
    if (r <= 0) {
        GdipAddPathRectangle(p, l, t, (REAL)w, (REAL)h);
        return p;
    }
    GdipAddPathArc(p, right, t, d, d, 270, 90);
    GdipAddPathArc(p, right, bottom, d, d, 0, 90);
    GdipAddPathArc(p, l, bottom, d, d, 90, 90);
    GdipAddPathArc(p, l, t, d, d, 180, 90);
    GdipClosePathFigure(p);
    return p;
}

void canvas_round(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha) {
    GpPath *p = path(x, y, w, h, r);
    GpSolidFill *fill;
    GdipCreateSolidFill(color(ink, alpha), &fill);
    GdipFillPath(c->g, (GpBrush *)fill, p);
    GdipDeleteBrush((GpBrush *)fill);
    GdipDeletePath(p);
}

void canvas_outline(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha) {
    GpPath *p = path(x, y, w, h, r);
    GpPen *pen;
    GdipCreatePen1(color(ink, alpha), 1, UnitPixel, &pen);
    GdipDrawPath(c->g, pen, p);
    GdipDeletePen(pen);
    GdipDeletePath(p);
}

void canvas_clip(Canvas *c, double x, double y, double w, double h) {
    GdipSetClipRect(c->g, (REAL)x, (REAL)y, (REAL)w, (REAL)h, CombineModeReplace);
}

void canvas_begin(Canvas *c, double x, double y) {
    GdipGraphicsClear(c->g, 0);
    GdipTranslateWorldTransform(c->g, (REAL)x, (REAL)y, MatrixOrderPrepend);
}

void canvas_end(Canvas *c) { GdipResetClip(c->g); }

Canvas *canvas_open(HDC dc, double scale) {
    if (GdipCreateFromHDC(dc, &shared.g) != Ok) return NULL;
    setup(shared.g);
    GdipScaleWorldTransform(shared.g, (REAL)scale, (REAL)scale, MatrixOrderPrepend);
    return &shared;
}

void canvas_close(Canvas *c) {
    GdipDeleteGraphics(c->g);
    c->g = NULL;
}
