// Candidate window drawing on Core Graphics and Core Text.
#include <CoreText/CoreText.h>
#include <math.h>

#include "canvas.h"

static CTLineRef shape(const char *text, const PanelStyle *s, double size, double limit) {
    CFStringRef name = CFStringCreateWithCString(NULL, s->family, kCFStringEncodingUTF8);
    CTFontRef font = CTFontCreateWithName(name ? name : CFSTR("HiraginoSans-W4"), size, NULL);
    // The language picks Japanese shapes for characters the font lacks.
    const void *keys[] = {kCTFontAttributeName, kCTLanguageAttributeName, kCTForegroundColorFromContextAttributeName};
    const void *values[] = {font, CFSTR("ja"), kCFBooleanTrue};
    CFDictionaryRef look = CFDictionaryCreate(NULL, keys, values, 3, &kCFTypeDictionaryKeyCallBacks,
                                              &kCFTypeDictionaryValueCallBacks);
    CFStringRef string = CFStringCreateWithCString(NULL, text, kCFStringEncodingUTF8);
    CFAttributedStringRef styled = CFAttributedStringCreate(NULL, string ? string : CFSTR(""), look);
    CTLineRef line = CTLineCreateWithAttributedString(styled);
    if (limit > 0 && CTLineGetTypographicBounds(line, NULL, NULL, NULL) > limit) {
        CFAttributedStringRef dots = CFAttributedStringCreate(NULL, CFSTR("…"), look);
        CTLineRef token = CTLineCreateWithAttributedString(dots);
        CTLineRef cut = CTLineCreateTruncatedLine(line, limit, kCTLineTruncationMiddle, token);
        if (cut) {
            CFRelease(line);
            line = cut;
        }
        CFRelease(token);
        CFRelease(dots);
    }
    CFRelease(styled);
    if (string) CFRelease(string);
    CFRelease(look);
    CFRelease(font);
    if (name) CFRelease(name);
    return line;
}

double canvas_width(const char *text, const PanelStyle *s, double size, double limit) {
    CTLineRef line = shape(text, s, size, limit);
    double width = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    CFRelease(line);
    return width;
}

double canvas_text(Canvas *c, const char *text, const PanelStyle *s, double size, double limit, double ink,
                   double alpha, double x, double y, bool right) {
    CTLineRef line = shape(text, s, size, limit);
    CGFloat ascent, descent;
    double width = CTLineGetTypographicBounds(line, &ascent, &descent, NULL);
    CGContextSetGrayFillColor(c, ink, alpha);
    // The canvas has y pointing down; glyphs expect it to point up.
    CGContextSetTextMatrix(c, CGAffineTransformMakeScale(1, -1));
    CGContextSetTextPosition(c, right ? x - width : x, y + (ascent - descent) / 2);
    CTLineDraw(line, c);
    CFRelease(line);
    return width;
}

static void path(Canvas *c, double x, double y, double w, double h, double r) {
    // Core Graphics aborts when the corners do not fit.
    r = fmax(fmin(r, fmin(w, h) / 2), 0);
    CGPathRef p = CGPathCreateWithRoundedRect(CGRectMake(x, y, fmax(w, 0), fmax(h, 0)), r, r, NULL);
    CGContextBeginPath(c);
    CGContextAddPath(c, p);
    CGPathRelease(p);
}

void canvas_round(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha) {
    path(c, x, y, w, h, r);
    CGContextSetGrayFillColor(c, ink, alpha);
    CGContextFillPath(c);
}

void canvas_outline(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha) {
    path(c, x, y, w, h, r);
    CGContextSetGrayStrokeColor(c, ink, alpha);
    CGContextSetLineWidth(c, 1);
    CGContextStrokePath(c);
}

void canvas_clip(Canvas *c, double x, double y, double w, double h) { CGContextClipToRect(c, CGRectMake(x, y, w, h)); }

void canvas_begin(Canvas *c, double x, double y) {
    CGContextSaveGState(c);
    CGContextClearRect(c, CGContextGetClipBoundingBox(c));
    CGContextTranslateCTM(c, x, y);
}

void canvas_end(Canvas *c) { CGContextRestoreGState(c); }
