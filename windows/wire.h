// Messages between the text service in each application and kotoha-ime.exe.
//
// The pipe is in message mode. The text service writes one Request and reads
// one Reply; the server never writes on its own. When a view changes later, the
// server posts the registered window message KT_NOTICE to Request.window, and
// the text service answers with KT_POLL.
#ifndef KOTOHA_WIRE_H
#define KOTOHA_WIRE_H

#include <stdint.h>

#define KT_WIRE_VERSION 1
#define KT_PIPE_FORMAT L"\\\\.\\pipe\\kotoha-ime-%lu"  // Terminal session id.
#define KT_NOTICE L"KotohaImeNotice"

enum {
    KT_HELLO,  // First message on a connection; `value` is KT_WIRE_VERSION.
    KT_KEY,    // `sym` is an X keysym, `mods` an X modifier mask.
    KT_POLL,   // Asks for the current view.
    KT_PLACE,  // `left`, `top`, `bottom`: the text cursor in physical pixels.
    KT_FLUSH,  // Commits what is shown.
    KT_RESET,  // Drops the composition, as when focus is lost.
    KT_BADGE,  // Shows the input mode for a moment; `value` is 1 when on.
};

enum {
    KT_PRIVATE = 1,      // The field is sensitive: no learning, no prediction.
    KT_HAS_CONTEXT = 2,  // `text` holds what precedes the cursor.
};

typedef struct {
    uint32_t op, value;
    uint32_t sym, mods, flags;
    int32_t left, top, bottom;
    uint64_t window;
    char text[256];  // UTF-8, NUL-terminated.
} KtRequest;

enum {
    KT_USED = 1,       // The key belongs to the input method.
    KT_COMPOSING = 2,  // A composition is still open.
    KT_OPEN = 4,       // Configured to start with Japanese input on.
};

#define KT_MAX_SPANS 32

typedef struct {
    uint32_t flags;
    int32_t erase;   // UTF-16 units to delete before the cursor, ahead of the commit.
    int32_t caret;   // UTF-16 units into the preedit.
    int32_t commit;  // UTF-16 units of `text` to commit; the preedit follows.
    int32_t spans;
    struct {
        int32_t length;  // UTF-16 units.
        int32_t focus;
    } span[KT_MAX_SPANS];
    wchar_t text[4096];  // Not NUL-terminated beyond the lengths above.
} KtReply;

#endif
