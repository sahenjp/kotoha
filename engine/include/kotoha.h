// C interface to the Kotoha engine. Call everything from one thread.
#ifndef KOTOHA_H
#define KOTOHA_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtEngine KtEngine;
typedef struct KtSession KtSession;

typedef enum { KT_PLAIN, KT_FOCUS, KT_PENDING } KtStyle;

typedef struct {
    const char *text;
    int32_t style;
} KtSpan;

typedef struct {
    const char *text;
    const char *note;
} KtCand;

// Valid until the next call that takes the same session.
typedef struct {
    const char *commit;
    int32_t delete_before;  // Characters to delete ahead of `commit`.
    int32_t caret;          // In bytes from the start of the preedit.
    const KtSpan *spans;
    int32_t n_spans;
    const KtCand *cands;  // The visible page only.
    int32_t n_cands;
    int32_t pick;  // -1 while the list only accompanies typing.
    int32_t offset;
    int32_t total;
} KtView;

typedef struct {
    bool live;
    bool predict;
    bool learn;
    bool neural;
    bool wide_space;
    int32_t page;
} KtConfig;

// `program` runs the model process; NULL `model` leaves it off.
KtEngine *kt_engine_new(const char *dict, const char *memory, const char *program, const char *model, bool gpu);
void kt_engine_free(KtEngine *engine);
void kt_engine_config(KtEngine *engine, const KtConfig *config);
// Descriptor (Unix) or event handle (Windows) that wakes when a model reply is
// waiting; -1 when unavailable.
intptr_t kt_engine_event(const KtEngine *engine);
void kt_engine_drain(KtEngine *engine);

KtSession *kt_session_new(void);
void kt_session_free(KtSession *session);
// `sym` is an X keysym and `state` an X modifier mask. Returns whether it was consumed.
bool kt_session_key(KtEngine *engine, KtSession *session, uint32_t sym, uint32_t state);
// Picks a row of the visible page, as a click does.
void kt_session_pick(KtEngine *engine, KtSession *session, int row);
bool kt_session_poll(KtEngine *engine, KtSession *session);
// Milliseconds to wait after a key before calling `kt_session_tick`, or 0.
// A new key restarts the wait. Tick returns whether the view changed.
int32_t kt_session_wait(const KtSession *session);
bool kt_session_tick(KtEngine *engine, KtSession *session);
// Carries out an Enter or Space that waits for the model. Call it before
// handing over the next key; returns whether the view changed.
bool kt_session_release(KtEngine *engine, KtSession *session);
// Commits what is shown; read the text from the view.
void kt_session_flush(KtEngine *engine, KtSession *session);
void kt_session_reset(KtSession *session);
bool kt_session_active(const KtSession *session);
// `before` is the text left of the cursor, or NULL when unknown.
void kt_session_context(KtSession *session, const char *before);
void kt_session_private(KtSession *session, bool on);
const KtView *kt_session_view(KtEngine *engine, KtSession *session);

#ifdef __cplusplus
}
#endif
#endif
