use std::ffi::{c_char, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct KotohaLlamaVerifyResultRaw {
    pub matched_all: i32,
    pub mismatch_idx: i32,
    pub correction_token: i32,
    pub eos_after_draft: i32,
    pub sum_logprob: f32,
    pub evaluated_tokens: i32,
    pub cached_prefix_tokens: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TokenAlternative {
    pub token: i32,
    pub logit_gap: f32,
}

unsafe extern "C" {
    pub fn kotoha_llama_init_backend();
    pub fn kotoha_llama_open(
        model_path: *const c_char,
        n_ctx: i32,
        n_gpu_layers: i32,
        n_threads: i32,
    ) -> *mut c_void;
    pub fn kotoha_llama_close(ctx: *mut c_void);

    pub fn kotoha_llama_tokenize(
        ctx: *mut c_void,
        text: *const c_char,
        len: i32,
        add_bos: bool,
        parse_special: bool,
        out_tokens: *mut i32,
        max_tokens: i32,
    ) -> i32;
    pub fn kotoha_llama_detokenize(
        ctx: *mut c_void,
        tokens: *const i32,
        n_tokens: i32,
        out_buf: *mut c_char,
        max_buf: i32,
    ) -> i32;
    pub fn kotoha_llama_token_piece(
        ctx: *mut c_void,
        token: i32,
        out_buf: *mut c_char,
        max_buf: i32,
    ) -> i32;
    pub fn kotoha_llama_eos_token(ctx: *mut c_void) -> i32;
    pub fn kotoha_llama_vocab_size(ctx: *mut c_void) -> i32;
    pub fn kotoha_llama_prompt_snapshot_hits(ctx: *const c_void) -> u64;

    pub fn kotoha_llama_verify_draft(
        ctx: *mut c_void,
        prompt_tokens: *const i32,
        n_prompt: i32,
        draft_tokens: *const i32,
        n_draft: i32,
        stop_tokens: *const i32,
        n_stop: i32,
        out_result: *mut KotohaLlamaVerifyResultRaw,
    ) -> i32;

    pub fn kotoha_llama_score_candidate(
        ctx: *mut c_void,
        prompt_tokens: *const i32,
        n_prompt: i32,
        cand_tokens: *const i32,
        n_cand: i32,
        out_sum_logprob: *mut f32,
    ) -> i32;

    pub fn kotoha_llama_score_candidate_no_eos(
        ctx: *mut c_void,
        prompt_tokens: *const i32,
        n_prompt: i32,
        cand_tokens: *const i32,
        n_cand: i32,
        out_sum_logprob: *mut f32,
    ) -> i32;

    pub fn kotoha_llama_score_candidate_with_alternatives(
        ctx: *mut c_void,
        prompt_tokens: *const i32,
        n_prompt: i32,
        cand_tokens: *const i32,
        n_cand: i32,
        out_sum_logprob: *mut f32,
        out_alternatives: *mut TokenAlternative,
    ) -> i32;

    pub fn kotoha_llama_generate_greedy(
        ctx: *mut c_void,
        prompt_tokens: *const i32,
        n_prompt: i32,
        max_new_tokens: i32,
        stop_tokens: *const i32,
        n_stop: i32,
        out_tokens: *mut i32,
        out_len: *mut i32,
    ) -> i32;
}
