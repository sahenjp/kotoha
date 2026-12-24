// The few drawing operations the candidate window needs. Coordinates are
// logical pixels; colours are a grey level and an opacity.
#ifndef KOTOHA_CANVAS_H
#define KOTOHA_CANVAS_H

#include "panel.h"

// Clears the surface and moves the origin.
void canvas_begin(Canvas *c, double x, double y);
void canvas_end(Canvas *c);
void canvas_clip(Canvas *c, double x, double y, double w, double h);
void canvas_round(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha);
void canvas_outline(Canvas *c, double x, double y, double w, double h, double r, double ink, double alpha);
// `limit` shortens long text in the middle; 0 leaves it alone.
double canvas_width(const char *text, const PanelStyle *s, double size, double limit);
// Draws text centred on `y` and returns its width. `right` aligns its end to `x`.
double canvas_text(Canvas *c, const char *text, const PanelStyle *s, double size, double limit, double ink,
                   double alpha, double x, double y, bool right);

#endif
