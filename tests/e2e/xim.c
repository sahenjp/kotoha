// Minimal X11 client that takes text through XIM with over-the-spot preedit.
// Prints each committed string on its own line.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <locale.h>
#include <stdio.h>

static void none(XIC ic, XPointer a, XPointer b) {}

int main(void) {
    setlocale(LC_ALL, "");
    XSetLocaleModifiers("");
    Display *d = XOpenDisplay(NULL);
    if (!d) return 1;
    Window w = XCreateSimpleWindow(d, DefaultRootWindow(d), 0, 0, 700, 500, 0, 0, 0xf4f5f7);
    XStoreName(d, w, "xim");
    XIM im = XOpenIM(d, NULL, NULL, NULL);
    if (!im) return 2;
    XPoint spot = {120, 100};
    XIMCallback cb = {NULL, (XIMProc)none};
    XVaNestedList list = XVaCreateNestedList(0, XNSpotLocation, &spot, XNPreeditStartCallback, &cb, XNPreeditDoneCallback,
                                             &cb, XNPreeditDrawCallback, &cb, XNPreeditCaretCallback, &cb, NULL);
    XIC ic = XCreateIC(im, XNInputStyle, XIMPreeditCallbacks | XIMStatusNothing, XNClientWindow, w, XNFocusWindow, w,
                       XNPreeditAttributes, list, NULL);
    if (!ic) return 3;
    XSelectInput(d, w, KeyPressMask | FocusChangeMask | ExposureMask | StructureNotifyMask);
    XMapWindow(d, w);
    XSetICFocus(ic);
    puts("ready");
    fflush(stdout);
    for (;;) {
        XEvent e;
        XNextEvent(d, &e);
        if (XFilterEvent(&e, None) || e.type != KeyPress) continue;
        char text[512];
        KeySym sym;
        Status st;
        int n = Xutf8LookupString(ic, &e.xkey, text, sizeof text - 1, &sym, &st);
        if (n > 0 && (unsigned char)text[0] >= 32) {
            text[n] = 0;
            puts(text);
            fflush(stdout);
        }
    }
}
