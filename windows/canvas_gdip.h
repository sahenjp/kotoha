#ifndef KOTOHA_CANVAS_GDIP_H
#define KOTOHA_CANVAS_GDIP_H

#include <stdio.h>
#include <windows.h>

#include <propidl.h>

#include <gdiplus.h>

#include "canvas.h"

// Draws into a device context that holds a premultiplied 32-bit bitmap. One
// canvas is open at a time.
Canvas *canvas_open(HDC dc, double scale);
void canvas_close(Canvas *c);

#endif
