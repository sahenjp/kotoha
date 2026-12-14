#ifndef KOTOHA_H
#define KOTOHA_H

/*
 * Kotoha C ABI, version 1.
 *
 * All returned char* values are owned by the caller and must be released with
 * kotoha_string_free(). Session JSON views extend kotoha-core's SessionView
 * with passthrough, composing, is_password_field, candidate_index, and
 * runtime_prefs fields.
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
 * Resolves the compiled dictionary for the frontends: KOTOHA_DICT_PATH, then
 * dict_path from the platform configuration file, then the per-user data
 * directory, then the platform installation location. The returned path may
 * not exist; the caller checks. Release it with kotoha_string_free().
 */
char *kotoha_default_dict_path(void);

/*
 * Opens a compiled .kdict. On failure returns NULL and, when out_err is
 * non-NULL, stores a newly allocated error string in *out_err.
 *
 * The optional neural rescorer is configured by the platform configuration
 * file and the explicit KOTOHA_* environment variables; a missing or unusable
 * model degrades to pure Rust-Mozc conversion.
 */
KotohaEngine *kotoha_engine_new(const char *kdict_path, char **out_err);
void kotoha_engine_free(KotohaEngine *engine);

/* True when a GGUF model is loaded and the async split can be used. */
bool kotoha_engine_has_neural(const KotohaEngine *engine);

/*
 * Resolves the live configuration file: KOTOHA_CONFIG_PATH, then the
 * platform-specific user config location. Release with kotoha_string_free().
 */
char *kotoha_default_config_path(void);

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
char *kotoha_session_move_cursor(KotohaSession *session, int32_t delta_chars);
char *kotoha_session_cursor_home(KotohaSession *session);
char *kotoha_session_cursor_end(KotohaSession *session);
char *kotoha_session_delete(KotohaSession *session);
/* Selects tab_completion or cycles an active selection. NULL leaves Tab to the application. */
char *kotoha_session_tab_complete(KotohaSession *session);
char *kotoha_session_convert(KotohaSession *session);
/*
 * Conversion without the blocking neural verifier. Call it from the UI thread,
 * then kotoha_session_prepare_neural() and hand the request to a worker thread
 * running kotoha_engine_infer_neural().
 */
char *kotoha_session_convert_fast(KotohaSession *session);
char *kotoha_session_next_candidate(KotohaSession *session);
/* Moves backward through candidates, wrapping from the first to the last. */
char *kotoha_session_prev_candidate(KotohaSession *session);
char *kotoha_session_select_candidate(KotohaSession *session, size_t index);
char *kotoha_session_next_segment(KotohaSession *session);
char *kotoha_session_prev_segment(KotohaSession *session);
char *kotoha_session_resize_segment(KotohaSession *session, int32_t delta_chars);

/*
 * Escape: from Selecting returns to the live preedit keeping the typed text,
 * otherwise clears the composition.
 */
char *kotoha_session_escape(KotohaSession *session);

/* script_kind: 0=Hiragana/F6, 1=Katakana/F7, 2=HalfKana/F8,
 * 3=FullAlnum/F9, 4=HalfAlnum/F10. */
char *kotoha_session_convert_script(KotohaSession *session, uint8_t script_kind);

/* Returns {"text":"...","reading":"...","was_corrected":bool}. */
char *kotoha_session_commit(KotohaSession *session);
/* End this focus, clearing the composition and transient context. Stored history is retained. */
char *kotoha_session_reset(KotohaSession *session);
bool kotoha_session_is_composing(const KotohaSession *session);

/*
 * Forces the session's config.json reload and returns the updated session
 * view JSON. Mutating session calls also reload automatically at most once
 * every 500 ms when the file's mtime changes.
 */
char *kotoha_session_reload_config(KotohaSession *session);

/*
 * Async neural split.
 *
 * UI thread      : kotoha_session_prepare_neural() -> request JSON
 *                  {"revision":u64,"reading":"...","context":"...",
 *                   "app_domain":"...","rag":"..."}
 * Worker thread  : kotoha_engine_infer_neural() -> {"revision":u64,
 *                   "surface":"..."} (thread-safe, engine only)
 * UI thread      : kotoha_session_apply_neural() -> updated SessionView JSON
 *
 * The JSON "revision" is a monotonically increasing request ID for the
 * session. Preparing a newer request or editing the composition invalidates
 * the previous request. prepare and infer return NULL when they produce no
 * request or result, respectively. apply returns NULL unless it adopts the
 * result for the pending request.
 */
char *kotoha_session_prepare_neural(KotohaSession *session);
char *kotoha_engine_infer_neural(const KotohaEngine *engine,
                                 const char *request_json);
char *kotoha_session_apply_neural(KotohaSession *session, uint64_t revision,
                                  const char *surface);

void kotoha_string_free(char *s);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KOTOHA_H */
