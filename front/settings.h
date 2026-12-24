// Settings file shared by all front ends.
#ifndef KOTOHA_SETTINGS_H
#define KOTOHA_SETTINGS_H

#include "kotoha.h"
#include "panel.h"

typedef struct {
    KtConfig engine;
    bool active, gpu, motion;
    enum { THEME_AUTO, THEME_LIGHT, THEME_DARK } theme;
    int size;
    char font[128];  // Set the platform's default before loading.
} Settings;

// Fills in defaults, then whatever the file sets. A missing file is fine.
void settings_load(Settings *s, const char *path);
// `dark` is the desktop's preference. The style points into `s`.
PanelStyle settings_style(const Settings *s, bool dark);

#endif
