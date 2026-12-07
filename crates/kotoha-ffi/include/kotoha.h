#ifndef KOTOHA_H
#define KOTOHA_H

/*
 * Kotoha C ABI, version 1.
 *
 * All returned char* values are owned by the caller and must be released with
 * kotoha_string_free(). Session JSON views extend kotoha-core's SessionView
 * with passthrough, composing, is_password_field, and candidate_index fields.
 *
 * Threading contract
 * ------------------
 * KotohaEngine is thread-safe (Send + Sync): one engine may be shared by any
 * number of threads and sessions, and kotoha_engine_free() must not run while
 * another thread is inside kotoha_session_new() with the same engine.
 *
 * KotohaSession is single-threaded: a session owns mutable composition state
 * and internally borrows the engine's dictionary and history, so all calls on
 * the same KotohaSession* must be serialized by the caller. Two threads must
 * never enter the same session concurrently, and no call may overlap
 * kotoha_session_free() for that session. Distinct sessions may run on
 * distinct threads in parallel; they share only the engine's read-only
 * dictionary and its internal mutex, never mutable composition state.
 */

#define KOTOHA_FFI_ABI_VERSION 1u

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif

typedef struct KotohaEngine KotohaEngine;
typedef struct KotohaSession KotohaSession;

uint32_t kotoha_abi_version(void);

/*
 * Opens a compiled .kdict. On failure returns NULL and, when out_err is
 * non-NULL, stores a newly allocated error string in *out_err.
 */
KotohaEngine *kotoha_engine_new(const char *kdict_path, char **out_err);
void kotoha_engine_free(KotohaEngine *engine);

KotohaSession *kotoha_session_new(const KotohaEngine *engine);
void kotoha_session_free(KotohaSession *session);

/* NULL strings are treated as empty strings. */
void kotoha_session_set_context(KotohaSession *session,
                                const char *app_program,
                                const char *surrounding_left,
                                bool is_password);

/* All session view functions return newly allocated JSON, or NULL on error. */
char *kotoha_session_key_ascii(KotohaSession *session, uint8_t ch);
char *kotoha_session_backspace(KotohaSession *session);
char *kotoha_session_convert(KotohaSession *session);
char *kotoha_session_next_candidate(KotohaSession *session);
char *kotoha_session_prev_candidate(KotohaSession *session);
char *kotoha_session_select_candidate(KotohaSession *session, size_t index);
char *kotoha_session_next_segment(KotohaSession *session);
char *kotoha_session_prev_segment(KotohaSession *session);
char *kotoha_session_resize_segment(KotohaSession *session, int32_t delta_chars);

/* script_kind: 0=Hiragana/F6, 1=Katakana/F7, 2=HalfKana/F8,
 * 3=FullAlnum/F9, 4=HalfAlnum/F10. */
char *kotoha_session_convert_script(KotohaSession *session, uint8_t script_kind);

/* Returns {"text":"...","reading":"...","was_corrected":bool}. */
char *kotoha_session_commit(KotohaSession *session);
char *kotoha_session_reset(KotohaSession *session);
bool kotoha_session_is_composing(const KotohaSession *session);

void kotoha_string_free(char *s);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KOTOHA_H */
