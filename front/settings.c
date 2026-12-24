#include "settings.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static bool yes(const char *v) { return !strcasecmp(v, "true") || !strcasecmp(v, "yes") || !strcmp(v, "1"); }

static int clamp(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

void settings_load(Settings *s, const char *path) {
    KtConfig *c = &s->engine;
    *c = (KtConfig){.live = true, .predict = true, .learn = true, .neural = true, .page = 9};
    s->active = false;
    s->gpu = s->motion = true;
    s->theme = THEME_AUTO;
    s->size = 14;
    FILE *f = fopen(path, "r");
    if (!f) return;
    char line[256], key[32], v[128];
    while (fgets(line, sizeof line, f)) {
        // Notepad used to put a byte order mark in front.
        const char *at = strncmp(line, "\xef\xbb\xbf", 3) ? line : line + 3;
        if (*at == '#' || sscanf(at, " %31[A-Za-z] = %127[^\n]", key, v) != 2) continue;
        for (size_t n = strlen(v); n && strchr(" \t\r", v[n - 1]);) v[--n] = 0;
        if (!strcmp(key, "Active")) s->active = yes(v);
        else if (!strcmp(key, "Live")) c->live = yes(v);
        else if (!strcmp(key, "Predict")) c->predict = yes(v);
        else if (!strcmp(key, "Learn")) c->learn = yes(v);
        else if (!strcmp(key, "Neural")) c->neural = yes(v);
        else if (!strcmp(key, "WideSpace")) c->wide_space = yes(v);
        else if (!strcmp(key, "Gpu")) s->gpu = yes(v);
        else if (!strcmp(key, "Motion")) s->motion = yes(v);
        else if (!strcmp(key, "PageSize")) c->page = clamp(atoi(v), 3, 9);
        else if (!strcmp(key, "FontSize")) s->size = clamp(atoi(v), 10, 32);
        else if (!strcmp(key, "Font")) snprintf(s->font, sizeof s->font, "%s", v);
        else if (!strcmp(key, "Theme"))
            s->theme = !strcasecmp(v, "light") ? THEME_LIGHT : !strcasecmp(v, "dark") ? THEME_DARK : THEME_AUTO;
        else fprintf(stderr, "kotoha: unknown setting %s\n", key);
    }
    fclose(f);
}

PanelStyle settings_style(const Settings *s, bool dark) {
    return (PanelStyle){
        .dark = s->theme == THEME_AUTO ? dark : s->theme == THEME_DARK,
        .font = s->size,
        .family = s->font,
        .motion = s->motion,
    };
}
