// State shared by the Wayland and X11 sides of the input method.
#ifndef KOTOHA_APP_H
#define KOTOHA_APP_H

#include <stdbool.h>
#include <stdint.h>

#include "kotoha.h"
#include "panel.h"

typedef struct {
    KtEngine *engine;
    PanelStyle style;
    bool on;  // Japanese input, as opposed to passing keys through.
} App;

extern App app;

// Milliseconds on the monotonic clock.
int64_t now_ms(void);
bool is_modifier(uint32_t sym);
// Handles the on/off key. The caller commits what is being composed first.
bool is_toggle(uint32_t sym, uint32_t mods);

typedef struct Xim Xim;

// Returns NULL without an X server.
Xim *xim_new(void);
int xim_fd(const Xim *x);
void xim_dispatch(Xim *x);
// Called when a model reply is in.
void xim_poll(Xim *x);
// Time of the next `xim_tick`, or 0.
int64_t xim_deadline(const Xim *x);
void xim_tick(Xim *x);

#endif
