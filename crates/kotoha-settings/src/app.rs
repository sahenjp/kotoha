use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, SystemTime};

use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Key, Layout, Margin, RichText, Stroke, TextEdit,
    TextStyle, Ui, Vec2,
};
use kotoha_config::{CompositionStyle, KotohaConfig, PromptFormatSetting, ThemeMode};
use kotoha_context::{
    AppDomain, ContextManager, LearnedEntry, ModelAliasRegistry, ModelAliasSnapshot, UserDict,
    UserDictEntry, refresh_from_openrouter,
};
use kotoha_dict::CompiledDict;
use kotoha_settings::{
    MODEL_ALIAS_FAMILIES, SandboxResult, can_save_user_dict, configured_dict_path,
    detect_system_dark_fallback, discovered_dicts, discovered_models,
    evaluate_sandbox_with_context, format_unix_jst, load_model_alias_state, load_user_dict_for,
    open_configured_dict, resolve_ai_models_cache_path, resolve_history_path,
    resolve_user_dict_path, sync_context_options, try_load_config_file,
};

use crate::ui::{
    Palette, PathStatus, apply_theme, danger_button, group_title, hairline, install_japanese_font,
    metric_row, nav_button, note, number_row, path_row, path_status, quick_pick_row, segment_chip,
    segmented_row, toggle_row, truncate_preview, warning_banner,
};

const POS_CHOICES: &[&str] = &["名詞", "固有名詞", "短縮よみ", "顔文字", "定型文"];
const SANDBOX_SAMPLES: &[&str] = &[
    "kyouhaiitenkidesu",
    "kyouhaAPIwotsukau",
    "gitdePRwodasu",
    "jon/sumisu",
    "Rust/Go",
    "=12*34",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Input,
    Prediction,
    AutoCommit,
    Neural,
    UserDict,
    History,
    SpecialDict,
    Sandbox,
}

impl Tab {
    const ALL: [Self; 8] = [
        Self::Input,
        Self::Prediction,
        Self::AutoCommit,
        Self::Neural,
        Self::UserDict,
        Self::History,
        Self::SpecialDict,
        Self::Sandbox,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Input => "入力・誤字補正",
            Self::Prediction => "予測・Tab 補完",
            Self::AutoCommit => "自動確定",
            Self::Neural => "AI 変換・最新モデル",
            Self::UserDict => "ユーザー辞書",
            Self::History => "自動学習・履歴",
            Self::SpecialDict => "便利変換・ネタ辞書",
            Self::Sandbox => "試打テスト・外観",
        }
    }
}

mod catalog {
    use super::Tab;
    use crate::ui::Setting;

    macro_rules! settings {
        ($($tab:ident, $key:ident, $title:literal, $hint:literal;)*) => {
            $(pub const $key: Setting = Setting { title: $title, hint: $hint };)*
            pub const ALL: &[(Tab, Setting)] = &[$((Tab::$tab, $key)),*];
        }
    }

    settings! {
        Input, STYLE, "変換スタイル", "";
        Input, COMPOSITION_STYLE, "変換表示", "ライブ変換か、Mozc 風ひらがな表示かを選びます。";
        Input, ROMAJI, "ローマ字と誤字補正", "";
        Input, ENABLE_TYPO_CORRECTION, "誤字耐性変換", "ローマ字の打ち間違い・濁点や小書きの抜け・隣接キーの入れ替えを補正します。";
        Input, ROMAJI_NUMERIC_PUNCTUATION, "数字の句読点を保持", "3.14 や 1,000 の . と , を半角数字の一部として保持します。";
        Input, ROMAJI_WWW_LITERAL, "www を字面どおり入力", "笑いの w 連打をローマ字変換せず、そのまま残します。";
        Input, ROMAJI_MB_MP_N, "mb/mp を ん として変換", "namba や sempai の m を b/p の前で ん に変換します。";
        Input, AUTO_ENGLISH_MIX, "英単語混じり入力", "VSCode のような英語・コード片を自動判定して保持します。";
        Input, EDIT, "編集操作", "";
        Input, HIRAGANA_BACKSPACE, "ひらがな単位で削除", "Backspace をローマ字 1 文字ではなく、かな 1 文字単位で扱います。";
        Input, SHIFT_SPACE_FULLWIDTH, "Shift+Space で全角スペース", "入力中でないとき Shift+Space を全角スペースにします。";
        Prediction, PREDICTIONS, "予測・Tab 補完", "";
        Prediction, ENABLE_PREDICTIONS, "入力予測", "読みの途中で前方一致する語句・定型表現を予測候補として表示します。";
        Prediction, ENABLE_EMBEDDING_PREDICTION, "内蔵 Embedding 次単語推測", "ローカルの内蔵 Embedding により、入力文脈に合う次単語を推測します。";
        Prediction, ENABLE_TAB_COMPLETION, "Tab キーで予測補完を確定", "予測候補が表示されているときに Tab キーで補完を確定します。";
        Prediction, CANDIDATES, "文節・候補表示", "";
        Prediction, ENABLE_DATETIME_CANDIDATES, "日付・時刻候補", "きょう、いま、ことしなどにローカルな日付表記を追加します。";
        Prediction, ENABLE_KOTOTOK_SEGMENTATION, "kototok 文節推定", "統計的な文節境界を辞書の品詞規則に併用します。";
        Prediction, MAX_CANDIDATES, "候補数", "候補窓に並べる件数上限です（3〜18）。9 以上のときは選択中にページ送りでさらに多くの候補を表示できます。";
        AutoCommit, TIMING, "確定タイミング", "";
        AutoCommit, AUTO_COMMIT_ON_CANDIDATE_PICK, "候補選択で確定", "最後の文節で候補を選んだとき、そのまま確定します。";
        AutoCommit, AUTO_COMMIT_ON_SENTENCE_END, "文末の次の入力で確定", "、 や 。 などの入力時に前の文節を即時確定、または次の本文入力時に確定します。";
        AutoCommit, AUTO_COMMIT_ON_FOCUS_OUT, "フォーカス移動で確定", "入力欄や IME のフォーカスが外れたとき、未確定文字列を確定します。";
        Neural, LOCAL_MODEL, "ローカル AI 変換 (GGUF)", "";
        Neural, ENABLE_NEURAL, "AI 変換を使う", "ローカル GGUF モデルで候補を検証します。モデル設定は IME 再起動後に反映されます。";
        Neural, MODEL_TEXT, "モデル", "GGUF ファイルのパスです。";
        Neural, PROMPT_FORMAT, "プロンプト形式", "自動設定では、モデルのファイル名から形式を判定します。";
        Neural, NGL, "GPU レイヤ数", "0 は CPU のみ、99 は可能な範囲で GPU に載せます。";
        Neural, THREADS, "スレッド数", "変換に使う CPU スレッド数です。";
        Neural, NEURAL_MAX_CONTEXT_CHARS, "周辺テキスト上限", "AI に渡す周辺テキストの文字数です。0 で無効、最大 128（保存直後に反映）。";
        Neural, ALIASES, "AI モデル名エイリアス", "";
        Neural, ENABLE_AI_MODEL_ALIASES, "モデルエイリアス変換", "sol / opus / hydrogen などの読みを最新の正式モデル名へ変換します。";
        Neural, AUTO_FETCH_AI_MODELS, "24時間ごとに最新モデル名を自動取得", "OpenRouter 公開カタログから新しいモデル名をバックグラウンドで定期取得します。";
        Neural, MODELS, "最新モデル一覧", "OpenRouter 取得 エイリアス 更新";
        UserDict, ADD_WORD, "単語を追加", "読み 単語 品詞 コメント";
        UserDict, ENTRIES, "登録済みエントリ", "Mozc TSV インポート エクスポート";
        UserDict, DICT_FILES, "辞書ファイルの場所", "";
        UserDict, USER_DICT_TEXT, "ユーザー辞書ファイル", "空なら設定ファイルと同じフォルダの user_dict.json を使用します。";
        UserDict, DICT_TEXT, "システム辞書 (.kdict)", "コンパイル済み .kdict のパスです。空なら標準場所を探します。";
        History, PRIVACY, "自動学習とプライバシー", "";
        History, ENABLE_HISTORY, "変換履歴を参照・記録する", "確定した語をローカル履歴に記録し、以後の変換で優先します。";
        History, ENABLE_AUTO_LEARNING, "確定語句を自動学習する", "変換確定や修正操作から新しい読み・表記の組を自動学習します。";
        History, HISTORY_TEXT, "履歴データベース", "空なら標準場所、:memory: なら RAM のみに保持します。";
        History, ENABLE_CLIPBOARD_RAG, "クリップボード語彙", "明示的に有効化した場合だけ、RAM 内で最近のクリップボード語彙を参照します。";
        History, LEARNED, "学習済み履歴エントリ", "履歴 削除 消去";
        SpecialDict, TOOLS, "便利変換", "";
        SpecialDict, ENABLE_CONVENIENCE_CONVERSIONS, "便利変換を有効にする", "「なう」→ なう(2026/12/11 20:58:36)、日時、UUID、「=12*34」電卓を有効にします。";
        SpecialDict, SPECIAL, "ネタ・専門辞書", "";
        SpecialDict, ENABLE_SEIYUU_ALIASES, "声優愛称辞書", "声優の愛称・あだ名から本名へ変換します（例: どやこんが → 水瀬いのり、あやねる → 佐倉綾音）。";
        SpecialDict, ENABLE_SLANG_CONVERSIONS, "スラング・コピペ変換", "「弱者男性」⇔「ふにゃオス」の双方向変換や「るいずこぴぺ」（ルイズコピペ内蔵）を有効にします。";
        SpecialDict, ENABLE_OTAKU_CORRECTION, "オタク文章の自動補正", "wktk → わくわく、kwsk → 詳しく 等、ネットスラングを含む文章の読みやすい候補を提案します。";
        SpecialDict, EXAMPLES, "変換例", "";
        Sandbox, APPEARANCE, "外観", "";
        Sandbox, UI_THEME, "テーマ", "設定画面の配色です。変更はすぐこの画面に反映されます。";
        Sandbox, OUTPUT, "変換結果", "候補一覧 出力 文節";
        Sandbox, TEST, "試打テスト", "格子変換・ユーザー辞書・履歴・便利変換・モデルエイリアスを評価します（GGUF 推論は対象外）。";
    }
}

#[derive(PartialEq, Eq)]
struct SandboxKey {
    input: String,
    config: KotohaConfig,
    dict: Option<(PathBuf, Option<(SystemTime, u64)>)>,
    user_dict_rev: u64,
    history_rev: u64,
    model_fetched_at: u64,
}

pub struct SettingsApp {
    config: KotohaConfig,
    saved_config: KotohaConfig,
    config_path: PathBuf,
    config_existed: bool,
    load_error: Option<String>,
    saved_config_fingerprint: Option<(SystemTime, u64)>,
    external_change_detected: bool,
    env_override_keys: Vec<&'static str>,
    overwrite_armed: bool,
    undo: Option<KotohaConfig>,
    edit_baseline: Option<KotohaConfig>,
    pending_save_at: Option<f64>,
    confirm_reset: bool,
    search: String,
    tab: Tab,
    status: String,
    status_is_error: bool,
    font_missing: bool,
    linux_system_dark: Option<bool>,

    // Path text buffers and discovered local assets.
    model_text: String,
    dict_text: String,
    user_dict_text: String,
    history_text: String,
    models: Vec<PathBuf>,
    dicts: Vec<PathBuf>,

    // Context engine shared across UserDict, History, Model Aliases, and Sandbox.
    context: ContextManager,
    loaded_history_path: Option<PathBuf>,
    history_file_exists: bool,
    history_error: Option<String>,
    history_fallback: bool,

    // Tab 4: AI Model Aliases.
    model_cache_path: PathBuf,
    model_registry: ModelAliasRegistry,
    model_fetched_at: u64,
    model_refresh_rx: Option<mpsc::Receiver<Result<ModelAliasSnapshot, String>>>,
    model_refresh_status: String,
    model_refresh_error: bool,

    // Tab 5: User Dict.
    user_dict: UserDict,
    user_dict_path: Option<PathBuf>,
    user_dict_error: Option<String>,
    user_dict_read_only: bool,
    user_dict_search: String,
    new_dict_reading: String,
    new_dict_surface: String,
    new_dict_pos: String,
    new_dict_comment: String,
    tsv_drawer_open: bool,
    tsv_text: String,
    tsv_file_path: String,
    tsv_overwrite_path: Option<PathBuf>,
    user_dict_rev: u64,

    // Tab 6: History.
    history_search: String,
    history_entries: Vec<LearnedEntry>,
    history_total_count: i64,
    clear_history_armed: bool,
    history_rev: u64,

    // Tab 8: Sandbox & Theme.
    sandbox_input: String,
    sandbox_dict_key: Option<(PathBuf, Option<(SystemTime, u64)>)>,
    sandbox_dict: Option<(PathBuf, CompiledDict)>,
    sandbox_cache: Option<(SandboxKey, SandboxResult)>,
    applied_dark: Option<bool>,
}

impl SettingsApp {
    pub fn new(cc: &eframe::CreationContext<'_>, explicit_config: Option<PathBuf>) -> Self {
        let font_missing = install_japanese_font(&cc.egui_ctx).is_none();
        if font_missing {
            eprintln!("kotoha-settings: warning: no Japanese fallback font found on system");
        }
        let (config, resolved, existed, load_error) =
            try_load_config_file(explicit_config.as_deref());
        let config_path = resolved.unwrap_or_else(|| PathBuf::from("config.json"));
        let saved_config_fingerprint = file_fingerprint(&config_path);
        let env_override_keys = KotohaConfig::active_env_override_keys(kotoha_config::env_lookup);
        let linux_system_dark = detect_system_dark_fallback();

        let model_cache_path = resolve_ai_models_cache_path();
        let (model_registry, model_fetched_at) = load_model_alias_state(&model_cache_path);
        let (user_dict, user_dict_path, user_dict_error) =
            load_user_dict_for(&config, &config_path);
        let user_dict_read_only = user_dict_error.is_some();

        let (mut context, loaded_history_path, history_file_exists, history_error) =
            open_context_for_config(&config);
        let history_fallback = history_error.is_some();
        configure_context_all(
            &mut context,
            &config,
            &config_path,
            &model_cache_path,
            user_dict_path.as_deref(),
        );

        let mut app = Self {
            model_text: path_to_string(config.model_path.as_ref()),
            dict_text: path_to_string(config.dict_path.as_ref()),
            user_dict_text: path_to_string(config.user_dict_path.as_ref()),
            history_text: config.history_db_path.clone().unwrap_or_default(),
            saved_config: config.clone(),
            config,
            config_path,
            config_existed: existed,
            load_error,
            saved_config_fingerprint,
            external_change_detected: false,
            env_override_keys,
            overwrite_armed: false,
            undo: None,
            edit_baseline: None,
            pending_save_at: None,
            confirm_reset: false,
            search: String::new(),
            tab: Tab::Input,
            status: String::new(),
            status_is_error: false,
            font_missing,
            linux_system_dark,
            models: discovered_models(),
            dicts: discovered_dicts(),

            context,
            loaded_history_path,
            history_file_exists,
            history_error,
            history_fallback,
            model_cache_path,
            model_registry,
            model_fetched_at,
            model_refresh_rx: None,
            model_refresh_status: String::new(),
            model_refresh_error: false,
            user_dict,
            user_dict_path,
            user_dict_error,
            user_dict_read_only,
            user_dict_search: String::new(),
            new_dict_reading: String::new(),
            new_dict_surface: String::new(),
            new_dict_pos: "名詞".to_owned(),
            new_dict_comment: String::new(),
            tsv_drawer_open: false,
            tsv_text: String::new(),
            tsv_file_path: String::new(),
            tsv_overwrite_path: None,
            user_dict_rev: 0,
            history_search: String::new(),
            history_entries: Vec::new(),
            history_total_count: 0,
            clear_history_armed: false,
            history_rev: 0,
            sandbox_input: "kyouhaiitenkidesu".to_owned(),
            sandbox_dict_key: None,
            sandbox_dict: None,
            sandbox_cache: None,
            applied_dark: None,
        };
        app.refresh_history_list();
        let dark = app.dark_mode(&cc.egui_ctx);
        apply_theme(&cc.egui_ctx, dark);
        app.applied_dark = Some(dark);
        app
    }

    fn dark_mode(&self, ctx: &egui::Context) -> bool {
        match self.config.ui_theme {
            ThemeMode::Dark => true,
            ThemeMode::Light => false,
            ThemeMode::System => ctx
                .system_theme()
                .map(|theme| theme == egui::Theme::Dark)
                .or(self.linux_system_dark)
                .unwrap_or(false),
        }
    }

    fn palette(&self, ctx: &egui::Context) -> Palette {
        if self.dark_mode(ctx) {
            Palette::DARK
        } else {
            Palette::LIGHT
        }
    }

    fn dirty(&self) -> bool {
        self.config != self.saved_config
    }

    fn set_status(&mut self, message: impl Into<String>, is_error: bool) {
        self.status = message.into();
        self.status_is_error = is_error;
    }

    fn save(&mut self) {
        if self.load_error.is_some() {
            self.set_status("読み込みエラーを解消するまで保存できません", true);
            return;
        }
        let disk_fingerprint = file_fingerprint(&self.config_path);
        if self.config_existed
            && !self.overwrite_armed
            && disk_fingerprint.is_some()
            && disk_fingerprint != self.saved_config_fingerprint
        {
            self.external_change_detected = true;
            self.pending_save_at = None;
            self.set_status(
                "設定ファイルが外部で変更されたため上書きを中断しました",
                true,
            );
            return;
        }
        self.config.sanitize();
        let prior = self
            .edit_baseline
            .take()
            .unwrap_or_else(|| self.saved_config.clone());
        match self.config.save_to(&self.config_path) {
            Ok(()) => {
                self.config_existed = true;
                self.overwrite_armed = false;
                self.external_change_detected = false;
                self.saved_config_fingerprint = file_fingerprint(&self.config_path);
                self.pending_save_at = None;
                if self.dirty() {
                    self.undo = Some(prior);
                }
                self.saved_config = self.config.clone();
                self.set_status("", false);
            }
            Err(error) => {
                self.edit_baseline = Some(prior);
                self.set_status(format!("保存に失敗しました: {error}"), true);
            }
        }
    }

    fn reload(&mut self) {
        match KotohaConfig::try_load_file_from_path(&self.config_path) {
            Ok(Some(config)) => {
                self.config = config;
                self.undo = None;
                self.edit_baseline = None;
                self.pending_save_at = None;
                self.saved_config = self.config.clone();
                self.saved_config_fingerprint = file_fingerprint(&self.config_path);
                self.external_change_detected = false;
                self.sync_path_text();
                self.config_existed = true;
                self.load_error = None;
                self.overwrite_armed = false;
                self.reload_user_dict();
                self.reopen_history_context();
                self.reconfigure_model_aliases();
                self.sandbox_cache = None;
                self.set_status("設定を再読み込みしました", false);
            }
            Ok(None) => {
                self.undo = None;
                self.edit_baseline = None;
                self.pending_save_at = None;
                self.config = KotohaConfig::default();
                self.saved_config = self.config.clone();
                self.saved_config_fingerprint = None;
                self.external_change_detected = false;
                self.sync_path_text();
                self.config_existed = false;
                self.load_error = None;
                self.overwrite_armed = false;
                self.reload_user_dict();
                self.reopen_history_context();
                self.reconfigure_model_aliases();
                self.sandbox_cache = None;
                self.set_status("設定ファイルがないため既定値を読み込みました", false);
            }
            Err(error) => {
                self.config_existed = self.config_path.is_file();
                self.load_error = Some(error.clone());
                self.set_status(format!("再読み込みに失敗しました: {error}"), true);
            }
        }
    }

    fn restore_config(&mut self, config: KotohaConfig) {
        self.config = config;
        self.sync_path_text();
        self.reload_user_dict();
        self.reopen_history_context();
        self.reconfigure_model_aliases();
        self.sandbox_cache = None;
    }

    fn commit_paths(&mut self, ctx: &egui::Context) {
        let current_tab = self.tab;
        let closing = ctx.input(|i| i.viewport().close_requested());
        let editing = |setting: crate::ui::Setting, tab| {
            !closing
                && current_tab == tab
                && ctx.memory(|m| m.has_focus(egui::Id::new(setting.title)))
        };
        if !editing(catalog::MODEL_TEXT, Tab::Neural) {
            sync_optional_path(&self.model_text, &mut self.config.model_path);
        }
        if !editing(catalog::DICT_TEXT, Tab::UserDict) {
            sync_optional_path(&self.dict_text, &mut self.config.dict_path);
        }
        if !editing(catalog::USER_DICT_TEXT, Tab::UserDict)
            && sync_optional_path(&self.user_dict_text, &mut self.config.user_dict_path)
        {
            self.reload_user_dict();
        }
        if !editing(catalog::HISTORY_TEXT, Tab::History) {
            let path = self.history_text.trim();
            let path = (!path.is_empty()).then_some(path);
            if self.config.history_db_path.as_deref() != path {
                self.config.history_db_path = path.map(str::to_owned);
                self.reopen_history_context();
            }
        }
    }

    fn sync_path_text(&mut self) {
        self.model_text = path_to_string(self.config.model_path.as_ref());
        self.dict_text = path_to_string(self.config.dict_path.as_ref());
        self.user_dict_text = path_to_string(self.config.user_dict_path.as_ref());
        self.history_text = self.config.history_db_path.clone().unwrap_or_default();
    }

    fn reload_user_dict(&mut self) {
        let (dict, path, error) = load_user_dict_for(&self.config, &self.config_path);
        let load_failed = error.is_some();
        self.user_dict = dict;
        self.user_dict_path = path.clone();
        self.user_dict_error = error;
        self.user_dict_read_only = load_failed;
        if let Some(path) = path.filter(|_| !load_failed) {
            let _ = self.context.load_user_dict(&path);
        } else {
            self.context.set_user_dict(UserDict::default());
        }
        self.user_dict_rev = self.user_dict_rev.wrapping_add(1);
        self.sandbox_cache = None;
    }

    fn save_user_dict_and_sync(&mut self, message: impl Into<String>) -> bool {
        if self.user_dict_path.is_none() {
            self.set_status("ユーザー辞書の保存先パスを決定できません", true);
            return false;
        }
        if !can_save_user_dict(self.user_dict_path.is_some(), self.user_dict_read_only) {
            self.set_status(
                "ユーザー辞書の読み込みエラーを解消するまで保存できません",
                true,
            );
            return false;
        }
        match self.user_dict.save() {
            Ok(()) => {
                self.user_dict_error = None;
                if let Some(path) = &self.user_dict_path {
                    let _ = self.context.load_user_dict(path);
                }
                self.user_dict_rev = self.user_dict_rev.wrapping_add(1);
                self.sandbox_cache = None;
                self.set_status(message, false);
                true
            }
            Err(error) => {
                self.user_dict_error = Some(error.to_string());
                self.set_status(format!("ユーザー辞書の保存に失敗しました: {error}"), true);
                false
            }
        }
    }

    fn reopen_history_context(&mut self) {
        let (mut context, loaded_path, file_exists, error) = open_context_for_config(&self.config);
        configure_context_all(
            &mut context,
            &self.config,
            &self.config_path,
            &self.model_cache_path,
            if self.user_dict_read_only {
                None
            } else {
                self.user_dict_path.as_deref()
            },
        );
        self.context = context;
        self.loaded_history_path = loaded_path;
        self.history_file_exists = file_exists;
        self.history_fallback = error.is_some();
        self.history_error = error;
        self.clear_history_armed = false;
        self.refresh_history_list();
        self.history_rev = self.history_rev.wrapping_add(1);
        self.sandbox_cache = None;
    }

    fn refresh_history_list(&mut self) {
        // Keep the open-time error visible instead of overwriting it with empty fallback data.
        if self.history_fallback {
            self.history_entries.clear();
            self.history_total_count = 0;
            return;
        }
        if self.loaded_history_path.is_some() && !self.history_file_exists {
            self.history_entries.clear();
            self.history_total_count = 0;
            return;
        }
        match self
            .context
            .history()
            .list_entries(&self.history_search, 100)
        {
            Ok(entries) => {
                self.history_entries = entries;
                self.history_total_count = self.context.history().entry_count().unwrap_or(0);
                self.history_error = None;
            }
            Err(error) => {
                self.history_error = Some(error.to_string());
            }
        }
    }

    fn reconfigure_model_aliases(&mut self) {
        self.context.configure_model_aliases(
            self.config.enable_ai_model_aliases,
            Some(self.model_cache_path.clone()),
            self.config.auto_fetch_ai_models,
        );
        self.sandbox_cache = None;
    }

    fn start_model_refresh(&mut self, ctx: &egui::Context) {
        if self.model_refresh_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.model_refresh_rx = Some(rx);
        self.model_refresh_status = "OpenRouter から最新モデル一覧を取得しています…".to_owned();
        self.model_refresh_error = false;
        let cache_path = self.model_cache_path.clone();
        let repaint_ctx = ctx.clone();
        let spawned = std::thread::Builder::new()
            .name("kotoha-settings-model-fetch".to_owned())
            .spawn(move || {
                let result = refresh_from_openrouter(&cache_path);
                let _ = tx.send(result);
                repaint_ctx.request_repaint();
            });
        if let Err(error) = spawned {
            self.model_refresh_rx = None;
            self.model_refresh_status = format!("取得スレッドの起動に失敗しました: {error}");
            self.model_refresh_error = true;
        }
    }

    fn poll_model_refresh(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.model_refresh_rx else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(snapshot)) => {
                let (registry, fetched_at) = load_model_alias_state(&self.model_cache_path);
                self.model_registry = registry;
                self.model_fetched_at = fetched_at.max(snapshot.fetched_at_unix);
                self.model_refresh_rx = None;
                self.model_refresh_status = format!(
                    "最新モデルカタログを更新しました（{}）",
                    format_unix_jst(self.model_fetched_at)
                );
                self.model_refresh_error = false;
                self.reconfigure_model_aliases();
            }
            Ok(Err(error)) => {
                self.model_refresh_rx = None;
                self.model_refresh_status = format!("最新モデルの取得に失敗しました: {error}");
                self.model_refresh_error = true;
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                self.model_refresh_rx = None;
                self.model_refresh_status = "モデル取得処理が中断されました".to_owned();
                self.model_refresh_error = true;
            }
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(120));
            }
        }
    }

    fn sandbox_dict(&mut self) -> Option<(&PathBuf, &CompiledDict)> {
        let key =
            configured_dict_path(&self.config).map(|path| (path.clone(), file_fingerprint(&path)));
        if self.sandbox_dict_key != key {
            self.sandbox_dict = open_configured_dict(&self.config);
            self.sandbox_dict_key = self
                .sandbox_dict
                .as_ref()
                .map(|(path, _)| (path.clone(), file_fingerprint(path)))
                .or(key);
        }
        self.sandbox_dict.as_ref().map(|(path, dict)| (path, dict))
    }

    fn sidebar(&mut self, ui: &mut Ui, palette: Palette) {
        ui.add_space(12.0);
        ui.label(
            RichText::new("こと葉 設定")
                .size(20.0)
                .strong()
                .color(palette.ink),
        );
        ui.add_space(4.0);
        let search = ui.add(
            TextEdit::singleline(&mut self.search)
                .id(egui::Id::new("settings_search"))
                .hint_text("設定を検索  Ctrl+F")
                .desired_width(ui.available_width()),
        );
        let enter = search.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
        ui.add_space(6.0);
        egui::ScrollArea::vertical()
            .id_salt("navigation")
            .show(ui, |ui| {
                if self.search.trim().is_empty() {
                    for (index, tab) in Tab::ALL.into_iter().enumerate() {
                        if nav_button(ui, palette, tab.label(), self.tab == tab)
                            .on_hover_text(format!("Ctrl+{}", index + 1))
                            .clicked()
                        {
                            self.tab = tab;
                        }
                    }
                } else {
                    let query = self.search.trim().to_lowercase();
                    let mut last_tab = None;
                    for &(tab, setting) in catalog::ALL {
                        if ![tab.label(), setting.title, setting.hint]
                            .iter()
                            .any(|s| s.to_lowercase().contains(&query))
                        {
                            continue;
                        }
                        let first = last_tab.is_none();
                        if last_tab != Some(tab) {
                            ui.label(RichText::new(tab.label()).size(11.0).color(palette.muted));
                            last_tab = Some(tab);
                        }
                        if ui
                            .add(egui::Button::new(setting.title).wrap().frame(false))
                            .clicked()
                            || (enter && first)
                        {
                            self.tab = tab;
                            self.search.clear();
                            setting.jump(ui);
                            break;
                        }
                    }
                    if last_tab.is_none() {
                        note(ui, palette, "一致する設定はありません");
                    }
                }
            });
    }

    fn action_bar(&mut self, ui: &mut Ui, palette: Palette) {
        ui.horizontal(|ui| {
            let can_undo = self.dirty() || self.undo.is_some();
            if ui
                .add_enabled(can_undo, egui::Button::new("元に戻す"))
                .clicked()
            {
                let previous = if self.dirty() {
                    self.edit_baseline
                        .take()
                        .unwrap_or_else(|| self.saved_config.clone())
                } else {
                    self.undo.as_ref().unwrap().clone()
                };
                self.pending_save_at = None;
                self.edit_baseline = None;
                self.restore_config(previous);
                self.set_status("", false);
                if self.dirty() && self.load_error.is_none() {
                    self.save();
                    if !self.dirty() {
                        self.undo = None;
                    }
                }
            }
            if ui.button("既定値に戻す").clicked() {
                self.confirm_reset = true;
            }
            if ui.button("再読み込み").clicked() {
                self.reload();
            }
            if save_enabled(
                self.dirty(),
                self.load_error.as_deref(),
                self.overwrite_armed,
            ) && ui.button("保存を再試行").clicked()
            {
                self.save();
            }
            let (state, color) = if self.load_error.is_some()
                || self.external_change_detected
                || self.dirty()
                || self.overwrite_armed
            {
                ("未保存", palette.warn)
            } else if self.config_existed {
                ("保存済み", palette.ok)
            } else {
                ("既定値を使用中", palette.muted)
            };
            ui.label(RichText::new(state).size(12.0).color(color))
                .on_hover_text(self.config_path.display().to_string());
            if !self.status.is_empty() {
                let color = if self.status_is_error {
                    palette.warn
                } else {
                    palette.muted
                };
                ui.add(
                    egui::Label::new(RichText::new(&self.status).color(color).size(11.5))
                        .truncate(),
                )
                .on_hover_text(&self.status);
            }
        });
    }

    fn central(&mut self, ui: &mut Ui, palette: Palette) {
        ui.heading(self.tab.label());
        hairline(ui, palette);
        if self.font_missing {
            warning_banner(
                ui,
                palette,
                "日本語フォントがシステムで見つかりませんでした。文字が正しく表示されない場合があります。",
            );
            ui.add_space(6.0);
        }
        if !self.env_override_keys.is_empty() {
            warning_banner(
                ui,
                palette,
                &format!(
                    "環境変数による一時上書きが有効です（保存値には反映されません）: {}",
                    self.env_override_keys.join(", ")
                ),
            );
            ui.add_space(6.0);
        }
        if self.external_change_detected {
            Frame::default()
                .fill(palette.inset)
                .stroke(Stroke::new(1.0_f32, palette.warn))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(
                                "設定ファイルが外部で変更されました。再読み込みするか、上書き保存してください。",
                            )
                            .color(palette.warn)
                            .size(12.0),
                        );
                        if ui.button("再読み込み").clicked() {
                            self.reload();
                        }
                        if ui.button("このまま上書き保存").clicked() {
                            self.overwrite_armed = true;
                            self.save();
                        }
                    });
                });
            ui.add_space(6.0);
        }
        if let Some(error) = self.load_error.clone() {
            warning_banner(
                ui,
                palette,
                &format!(
                    "設定ファイルの読み込みに失敗しました: {error}（元のファイルは保護されています）"
                ),
            );
            ui.add_space(8.0);
        }
        type Section = fn(&mut SettingsApp, &mut Ui, Palette);
        let (first, second): (Section, Option<Section>) = match self.tab {
            Tab::Input => (Self::input_tab, Some(Self::editing)),
            Tab::Prediction => (Self::prediction_tab, Some(Self::candidate_settings)),
            Tab::AutoCommit => (Self::auto_commit_tab, None),
            Tab::Neural => (Self::neural_tab, Some(Self::model_aliases)),
            Tab::UserDict => (Self::user_dict_tab, Some(Self::dictionary_entries)),
            Tab::History => (Self::history_tab, Some(Self::history_list)),
            Tab::SpecialDict => (Self::special_dict_tab, Some(Self::conversion_examples)),
            Tab::Sandbox => (Self::sandbox_tab, Some(Self::sandbox_output)),
        };
        let pane = |app: &mut Self, ui: &mut Ui, side: usize, sections: &[Section]| {
            egui::ScrollArea::vertical()
                .id_salt((app.tab as usize, side))
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.set_max_width(ui.available_width().min(800.0));
                    for draw in sections {
                        draw(app, ui, palette);
                    }
                });
        };
        if let Some(second) = second {
            if ui.ctx().screen_rect().width() >= 1040.0 {
                ui.spacing_mut().item_spacing.x = 12.0;
                ui.columns(2, |cols| {
                    if self.tab == Tab::UserDict {
                        pane(self, &mut cols[0], 0, &[first, Self::dictionary_paths]);
                    } else {
                        pane(self, &mut cols[0], 0, &[first]);
                    }
                    pane(self, &mut cols[1], 1, &[second]);
                });
            } else if self.tab == Tab::UserDict {
                pane(self, ui, 0, &[first, second, Self::dictionary_paths]);
            } else {
                pane(self, ui, 0, &[first, second]);
            }
        } else {
            pane(self, ui, 0, &[first]);
        }
    }

    fn input_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::STYLE);
        segmented_row(
            ui,
            palette,
            catalog::COMPOSITION_STYLE,
            &[
                ("ライブ", CompositionStyle::Live),
                ("Mozc", CompositionStyle::Mozc),
            ],
            &mut self.config.composition_style,
        );

        group_title(ui, palette, catalog::ROMAJI);
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_TYPO_CORRECTION,
            &mut self.config.enable_typo_correction,
        );
        toggle_row(
            ui,
            palette,
            catalog::ROMAJI_NUMERIC_PUNCTUATION,
            &mut self.config.romaji_numeric_punctuation,
        );
        toggle_row(
            ui,
            palette,
            catalog::ROMAJI_WWW_LITERAL,
            &mut self.config.romaji_www_literal,
        );
        toggle_row(
            ui,
            palette,
            catalog::ROMAJI_MB_MP_N,
            &mut self.config.romaji_mb_mp_n,
        );
        toggle_row(
            ui,
            palette,
            catalog::AUTO_ENGLISH_MIX,
            &mut self.config.auto_english_mix,
        );
    }

    fn editing(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::EDIT);
        toggle_row(
            ui,
            palette,
            catalog::HIRAGANA_BACKSPACE,
            &mut self.config.hiragana_backspace,
        );
        toggle_row(
            ui,
            palette,
            catalog::SHIFT_SPACE_FULLWIDTH,
            &mut self.config.shift_space_fullwidth,
        );
    }

    fn prediction_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::PREDICTIONS);
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_PREDICTIONS,
            &mut self.config.enable_predictions,
        );
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_EMBEDDING_PREDICTION,
            &mut self.config.enable_embedding_prediction,
        );
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_TAB_COMPLETION,
            &mut self.config.enable_tab_completion,
        );
    }

    fn candidate_settings(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::CANDIDATES);
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_DATETIME_CANDIDATES,
            &mut self.config.enable_datetime_candidates,
        );
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_KOTOTOK_SEGMENTATION,
            &mut self.config.enable_kototok_segmentation,
        );
        number_row(
            ui,
            palette,
            catalog::MAX_CANDIDATES,
            &mut self.config.max_candidates,
            3..=18,
        );
    }

    fn auto_commit_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::TIMING);
        toggle_row(
            ui,
            palette,
            catalog::AUTO_COMMIT_ON_CANDIDATE_PICK,
            &mut self.config.auto_commit_on_candidate_pick,
        );
        toggle_row(
            ui,
            palette,
            catalog::AUTO_COMMIT_ON_SENTENCE_END,
            &mut self.config.auto_commit_on_sentence_end,
        );
        toggle_row(
            ui,
            palette,
            catalog::AUTO_COMMIT_ON_FOCUS_OUT,
            &mut self.config.auto_commit_on_focus_out,
        );
    }

    fn neural_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::LOCAL_MODEL);
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_NEURAL,
            &mut self.config.enable_neural,
        );
        note(
            ui,
            palette,
            "kotoha-ultra-90m-v1-Q4_K_M.gguf は CPU 向けの軽量モデルです。",
        );
        note(
            ui,
            palette,
            "標準モデルは kotoha-ultra-90m-v1-Q8_0.gguf です。変換精度を重視する場合は kotoha-ultra-310m-v1-s3-Q8_0.gguf を選んでください。",
        );
        let model_status = path_status(&self.model_text, self.config.model_path.as_ref());
        path_row(
            ui,
            palette,
            catalog::MODEL_TEXT,
            &mut self.model_text,
            model_status,
        );
        quick_pick_row(
            ui,
            palette,
            "検出済みモデル",
            &self.models,
            5,
            &mut self.model_text,
        );

        let jump_to_prompt = ui
            .data(|data| {
                data.get_temp::<(&'static str, f64, bool)>(egui::Id::new("search_destination"))
            })
            .is_some_and(|(title, _, scroll)| scroll && title == catalog::PROMPT_FORMAT.title);
        egui::CollapsingHeader::new("従来の llama.cpp モデルの設定")
            .id_salt("legacy_llama_cpp")
            .open(jump_to_prompt.then_some(true))
            .show(ui, |ui| {
                segmented_row(
                    ui,
                    palette,
                    catalog::PROMPT_FORMAT,
                    &[
                        ("自動", PromptFormatSetting::Auto),
                        ("Kotoha-Zenz", PromptFormatSetting::KotohaZenz),
                        ("Kotoha v1", PromptFormatSetting::KotohaV1),
                        ("Zenz v3", PromptFormatSetting::ZenzV3),
                    ],
                    &mut self.config.prompt_format,
                );
            });
        number_row(ui, palette, catalog::NGL, &mut self.config.ngl, 0..=99);
        number_row(
            ui,
            palette,
            catalog::THREADS,
            &mut self.config.threads,
            1..=32,
        );
        number_row(
            ui,
            palette,
            catalog::NEURAL_MAX_CONTEXT_CHARS,
            &mut self.config.neural_max_context_chars,
            0..=128,
        );
        note(
            ui,
            palette,
            "モデル、GPU レイヤ数、スレッド数は IME 再起動後に反映されます。",
        );

        ui.add_space(6.0);
    }

    fn model_aliases(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::ALIASES);
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_AI_MODEL_ALIASES,
            &mut self.config.enable_ai_model_aliases,
        ) {
            self.reconfigure_model_aliases();
        }
        if toggle_row(
            ui,
            palette,
            catalog::AUTO_FETCH_AI_MODELS,
            &mut self.config.auto_fetch_ai_models,
        ) {
            self.reconfigure_model_aliases();
        }

        ui.add_space(6.0);
        Frame::default()
            .fill(palette.inset)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    let busy = self.model_refresh_rx.is_some();
                    let label = if busy {
                        "取得中…"
                    } else {
                        "今すぐ最新モデルを取得"
                    };
                    if ui.add_enabled(!busy, egui::Button::new(label)).clicked() {
                        self.start_model_refresh(ui.ctx());
                    }
                    ui.add_space(8.0);
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "最終更新: {}",
                                format_unix_jst(self.model_fetched_at)
                            ))
                            .size(12.0)
                            .color(palette.ink),
                        );
                        let cache_path = self.model_cache_path.display().to_string();
                        ui.add(
                            egui::Label::new(
                                RichText::new(&cache_path)
                                    .monospace()
                                    .size(10.5)
                                    .color(palette.muted),
                            )
                            .truncate(),
                        )
                        .on_hover_text(cache_path);
                    });
                });
                if !self.model_refresh_status.is_empty() {
                    ui.add_space(4.0);
                    let color = if self.model_refresh_error {
                        palette.warn
                    } else {
                        palette.ok
                    };
                    ui.label(
                        RichText::new(&self.model_refresh_status)
                            .size(11.5)
                            .color(color),
                    );
                }
            });

        ui.add_space(8.0);
        group_title(ui, palette, catalog::MODELS);
        result_list(ui, palette, |ui| {
            model_alias_row(
                ui,
                palette,
                "読み / エイリアス",
                "第一候補",
                "その他の候補",
                true,
            );
            hairline(ui, palette);
            for (alias, kana_hint) in MODEL_ALIAS_FAMILIES {
                let candidates = self.model_registry.lookup_candidates(alias);
                let primary = candidates
                    .first()
                    .map(|entry| entry.surface.as_str())
                    .unwrap_or("—");
                let others = if candidates.len() > 1 {
                    candidates[1..]
                        .iter()
                        .map(|entry| entry.surface.as_str())
                        .collect::<Vec<_>>()
                        .join(" / ")
                } else {
                    "—".to_owned()
                };
                let key_label = format!("{alias} ({kana_hint})");
                model_alias_row(ui, palette, &key_label, primary, &others, false);
            }
        });
    }

    fn user_dict_tab(&mut self, ui: &mut Ui, palette: Palette) {
        if let Some(error) = &self.user_dict_error {
            warning_banner(
                ui,
                palette,
                &format!("ユーザー辞書の読み込み/保存でエラーが発生しました: {error}"),
            );
            ui.add_space(6.0);
        }

        group_title(ui, palette, catalog::ADD_WORD);
        Frame::default()
            .fill(palette.inset)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                let reading_id = egui::Id::new("add_reading");
                let enter = ui.input(|i| i.key_pressed(Key::Enter));
                let mut submit = false;
                let field_width = (ui.available_width() - 78.0).max(100.0);
                egui::Grid::new("add_word_form")
                    .num_columns(2)
                    .show(ui, |ui| {
                        for (label, text, hint) in [
                            ("読み", &mut self.new_dict_reading, "例  かなで"),
                            ("単語", &mut self.new_dict_surface, "例  奏"),
                        ] {
                            ui.label(label);
                            let response = ui.add(
                                TextEdit::singleline(text)
                                    .id(if label == "読み" {
                                        reading_id
                                    } else {
                                        egui::Id::new("add_surface")
                                    })
                                    .hint_text(hint)
                                    .desired_width(field_width),
                            );
                            submit |= enter && response.lost_focus();
                            ui.end_row();
                        }
                        ui.label("品詞");
                        egui::ComboBox::from_id_salt("user_dict_pos_combo")
                            .selected_text(&self.new_dict_pos)
                            .show_ui(ui, |ui| {
                                for pos in POS_CHOICES {
                                    ui.selectable_value(
                                        &mut self.new_dict_pos,
                                        (*pos).to_owned(),
                                        *pos,
                                    );
                                }
                            });
                        ui.end_row();
                        ui.label("コメント");
                        let response = ui.add(
                            TextEdit::singleline(&mut self.new_dict_comment)
                                .hint_text("任意")
                                .desired_width(field_width),
                        );
                        submit |= enter && response.lost_focus();
                        ui.end_row();
                    });
                let valid = !self.new_dict_reading.trim().is_empty()
                    && !self.new_dict_surface.trim().is_empty();
                submit |= ui
                    .add_enabled(valid && !self.user_dict_read_only, egui::Button::new("追加"))
                    .clicked();
                if submit && valid {
                    if self.user_dict_read_only {
                        self.set_status(
                            "ユーザー辞書の読み込みエラーを解消するまで保存できません",
                            true,
                        );
                    } else {
                        let entry = UserDictEntry {
                            reading: self.new_dict_reading.trim().to_owned(),
                            surface: self.new_dict_surface.trim().to_owned(),
                            pos: self.new_dict_pos.clone(),
                            comment: self.new_dict_comment.trim().to_owned(),
                        };
                        self.user_dict.add_or_update(entry);
                        let count = self.user_dict.entries().len();
                        if self.save_user_dict_and_sync(format!(
                            "ユーザー辞書に保存しました（全 {count} 件）"
                        )) {
                            self.new_dict_reading.clear();
                            self.new_dict_surface.clear();
                            self.new_dict_comment.clear();
                            ui.memory_mut(|m| m.request_focus(reading_id));
                        }
                    }
                }
            });
    }

    fn dictionary_paths(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::DICT_FILES);
        let user_dict_status = path_status(&self.user_dict_text, self.user_dict_path.as_ref());
        path_row(
            ui,
            palette,
            catalog::USER_DICT_TEXT,
            &mut self.user_dict_text,
            user_dict_status,
        );

        let dict_status = path_status(&self.dict_text, self.config.dict_path.as_ref());
        path_row(
            ui,
            palette,
            catalog::DICT_TEXT,
            &mut self.dict_text,
            dict_status,
        );
        quick_pick_row(
            ui,
            palette,
            "検出済み辞書",
            &self.dicts,
            4,
            &mut self.dict_text,
        );
        note(
            ui,
            palette,
            "システム辞書 (.kdict) の変更は IME 再起動後に反映されます。",
        );
    }

    fn dictionary_entries(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::ENTRIES);
        ui.horizontal_wrapped(|ui| {
            ui.add(
                TextEdit::singleline(&mut self.user_dict_search)
                    .hint_text("読み・単語・品詞・コメントで検索")
                    .desired_width(260.0),
            );
            if ui.button("再読み込み").clicked() {
                self.reload_user_dict();
                if let Some(error) = &self.user_dict_error {
                    self.set_status(
                        format!("ユーザー辞書の再読み込みに失敗しました: {error}"),
                        true,
                    );
                } else {
                    self.set_status("ユーザー辞書を再読み込みしました", false);
                }
            }
            let tsv_label = if self.tsv_drawer_open {
                "TSV を閉じる"
            } else {
                "TSV 入出力"
            };
            if ui.button(tsv_label).clicked() {
                self.tsv_drawer_open = !self.tsv_drawer_open;
                self.tsv_overwrite_path = None;
                if self.tsv_drawer_open {
                    self.tsv_text = self.user_dict.export_mozc_tsv();
                }
            }
        });

        let total_count = self.user_dict.entries().len();
        let filtered: Vec<UserDictEntry> = if self.user_dict_search.trim().is_empty() {
            self.user_dict.entries().to_vec()
        } else {
            self.user_dict
                .search(&self.user_dict_search)
                .into_iter()
                .cloned()
                .collect()
        };
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("表示: {} / {} 件", filtered.len(), total_count))
                    .size(11.5)
                    .color(palette.muted),
            );
            if let Some(path) = &self.user_dict_path {
                let path_text = path.display().to_string();
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(&path_text)
                                .monospace()
                                .size(10.5)
                                .color(palette.muted),
                        )
                        .truncate(),
                    )
                    .on_hover_text(path_text);
                });
            }
        });

        if self.tsv_drawer_open {
            ui.add_space(6.0);
            Frame::default()
                .fill(palette.inset)
                .stroke(Stroke::new(1.0_f32, palette.hairline))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Mozc / Google 日本語入力 TSV 形式（読み\\t単語\\t品詞\\tコメント）")
                            .size(11.5)
                            .color(palette.muted),
                    );
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        let path_edit = ui.add(
                            TextEdit::singleline(&mut self.tsv_file_path)
                                .font(TextStyle::Monospace)
                                .hint_text("任意の TSV ファイルパス（.txt / .tsv）")
                                .desired_width((ui.available_width() - 220.0).max(160.0)),
                        );
                        if path_edit.changed() {
                            self.tsv_overwrite_path = None;
                        }
                        if ui.button("ファイルから読込").clicked() {
                            let path = kotoha_config::expand_tilde(self.tsv_file_path.trim());
                            match std::fs::read_to_string(&path) {
                                Ok(contents) => {
                                    self.tsv_text = contents;
                                    self.tsv_overwrite_path = None;
                                    self.set_status(
                                        format!("TSV ファイルを読み込みました: {}", path.display()),
                                        false,
                                    );
                                }
                                Err(error) => {
                                    self.set_status(
                                        format!("TSV 読み込み失敗: {error}"),
                                        true,
                                    );
                                }
                            }
                        }
                        if ui.button("ファイルへ書出").clicked() {
                            let raw_path = self.tsv_file_path.trim();
                            if raw_path.is_empty() {
                                self.set_status("書き出し先のファイルパスを入力してください", true);
                            } else {
                                let path = kotoha_config::expand_tilde(raw_path);
                                if path.exists() {
                                    self.tsv_overwrite_path = Some(path);
                                } else {
                                    let exported = self.user_dict.export_mozc_tsv();
                                    match std::fs::write(&path, &exported) {
                                        Ok(()) => {
                                            self.tsv_text = exported;
                                            self.tsv_overwrite_path = None;
                                            self.set_status(
                                                format!(
                                                    "TSV ファイルを書き出しました: {}",
                                                    path.display()
                                                ),
                                                false,
                                            );
                                        }
                                        Err(error) => {
                                            self.set_status(
                                                format!("TSV 書出失敗: {error}"),
                                                true,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    });
                    if let Some(target) = self.tsv_overwrite_path.clone() {
                        ui.add_space(4.0);
                        Frame::default()
                            .fill(palette.danger_bg)
                            .stroke(Stroke::new(1.0_f32, palette.danger_border))
                            .corner_radius(CornerRadius::same(4))
                            .inner_margin(Margin::symmetric(10, 6))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format!(
                                            "「{}」は既に存在します。上書きしますか？",
                                            target.display()
                                        ))
                                        .size(11.5)
                                        .color(palette.danger),
                                    );
                                    if danger_button(ui, palette, "上書き").clicked() {
                                        let exported = self.user_dict.export_mozc_tsv();
                                        match std::fs::write(&target, &exported) {
                                            Ok(()) => {
                                                self.tsv_text = exported;
                                                self.tsv_overwrite_path = None;
                                                self.set_status(
                                                    format!(
                                                        "TSV ファイルを書き出しました: {}",
                                                        target.display()
                                                    ),
                                                    false,
                                                );
                                            }
                                            Err(error) => {
                                                self.tsv_overwrite_path = None;
                                                self.set_status(
                                                    format!("TSV 書出失敗: {error}"),
                                                    true,
                                                );
                                            }
                                        }
                                    }
                                    if ui.button("キャンセル").clicked() {
                                        self.tsv_overwrite_path = None;
                                    }
                                });
                            });
                    }
                    ui.add_space(6.0);
                    egui::ScrollArea::vertical()
                        .id_salt("tsv_text_scroll")
                        .max_height(180.0)
                        .show(ui, |ui| {
                            ui.add(
                                TextEdit::multiline(&mut self.tsv_text)
                                    .font(TextStyle::Monospace)
                                    .desired_rows(5)
                                    .desired_width(f32::INFINITY)
                                    .hint_text("かなで\t奏\t固有名詞\tメモ"),
                            );
                        });
                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        if ui
                            .add_enabled(
                                !self.user_dict_read_only,
                                egui::Button::new("TSV をインポート"),
                            )
                            .clicked()
                        {
                            let imported = self.user_dict.import_mozc_tsv(&self.tsv_text);
                            if imported > 0 {
                                self.save_user_dict_and_sync(format!(
                                    "{imported} 件を TSV からインポートして保存しました"
                                ));
                            } else {
                                self.set_status(
                                    "インポート可能な行が見つかりませんでした（タブ区切り 3〜4 列が必要です）",
                                    true,
                                );
                            }
                        }
                        if ui.button("現在の辞書を TSV 出力").clicked() {
                            self.tsv_text = self.user_dict.export_mozc_tsv();
                            self.set_status("現在のユーザー辞書を TSV として出力しました", false);
                        }
                        if ui.button("コピー").clicked() {
                            ui.ctx().copy_text(self.tsv_text.clone());
                            self.set_status("TSV をクリップボードにコピーしました", false);
                        }
                    });
                });
        }

        ui.add_space(6.0);
        result_list(ui, palette, |ui| {
            user_dict_header(ui, palette);
            hairline(ui, palette);
            if filtered.is_empty() {
                ui.add_space(6.0);
                ui.label(
                        RichText::new(if total_count == 0 {
                            "登録された単語はまだありません。上の入力欄または Mozc TSV から追加できます。"
                        } else {
                            "検索条件に一致する単語はありません。"
                        })
                        .size(12.0)
                        .color(palette.muted),
                    );
                ui.add_space(4.0);
            } else {
                let mut remove_target: Option<(String, String)> = None;
                for (index, entry) in filtered.iter().enumerate() {
                    ui.push_id(("user_dict_row", index), |ui| {
                        ui.horizontal(|ui| {
                            let width =
                                ui.available_width() - 46.0 - 5.0 * ui.spacing().item_spacing.x;
                            cell_text(ui, width * 0.23, &entry.reading, palette.ink, true);
                            cell_text(ui, width * 0.29, &entry.surface, palette.ink, false);
                            cell_text(ui, width * 0.18, &entry.pos, palette.muted, false);
                            let comment_width = width * 0.30;
                            cell_text(
                                ui,
                                comment_width,
                                if entry.comment.is_empty() {
                                    "—"
                                } else {
                                    &entry.comment
                                },
                                palette.muted,
                                false,
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .add_enabled(
                                        !self.user_dict_read_only,
                                        egui::Button::new("削除"),
                                    )
                                    .clicked()
                                {
                                    remove_target =
                                        Some((entry.reading.clone(), entry.surface.clone()));
                                }
                            });
                        });
                    });
                    if index + 1 < filtered.len() {
                        hairline(ui, palette);
                    }
                }
                if !self.user_dict_read_only
                    && let Some((reading, surface)) = remove_target
                    && self.user_dict.remove(&reading, &surface)
                {
                    self.save_user_dict_and_sync(format!(
                        "「{reading} → {surface}」を削除しました"
                    ));
                }
            }
        });

        ui.add_space(8.0);
    }

    fn history_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::PRIVACY);
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_HISTORY,
            &mut self.config.enable_history,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_AUTO_LEARNING,
            &mut self.config.enable_auto_learning,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }

        path_row(
            ui,
            palette,
            catalog::HISTORY_TEXT,
            &mut self.history_text,
            PathStatus::Optional,
        );
        note(
            ui,
            palette,
            "履歴データベースのパス変更は IME 再起動後に反映されます。",
        );
        toggle_row(
            ui,
            palette,
            catalog::ENABLE_CLIPBOARD_RAG,
            &mut self.config.enable_clipboard_rag,
        );
    }

    fn history_list(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::LEARNED);
        if let Some(error) = &self.history_error {
            warning_banner(ui, palette, &format!("履歴データベースエラー: {error}"));
            ui.add_space(6.0);
        }

        ui.horizontal_wrapped(|ui| {
            let search_response = ui.add(
                TextEdit::singleline(&mut self.history_search)
                    .hint_text("読み・単語で絞り込み（最大 100 件）")
                    .desired_width((ui.available_width() - 100.0).clamp(120.0, 270.0)),
            );
            if search_response.changed() {
                self.refresh_history_list();
            }
            if ui.button("再読み込み").clicked() {
                self.reopen_history_context();
                if let Some(error) = &self.history_error {
                    self.set_status(format!("学習履歴の再読み込みに失敗しました: {error}"), true);
                } else {
                    self.set_status("学習履歴を再読み込みしました", false);
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let count_text = if self.history_fallback {
                    "読込エラー".to_owned()
                } else if self.loaded_history_path.is_some() && !self.history_file_exists {
                    "0 件（未作成）".to_owned()
                } else {
                    format!("登録数: {} 件", self.history_total_count)
                };
                ui.label(RichText::new(count_text).size(11.5).color(if self.history_fallback {
                    palette.warn
                } else {
                    palette.muted
                }));
            });
        });

        let db_label = self
            .loaded_history_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ":memory:（メモリ内のみ）".to_owned());
        let db_display = format!("DB: {db_label}");
        ui.add(
            egui::Label::new(
                RichText::new(&db_display)
                    .monospace()
                    .size(10.5)
                    .color(palette.muted),
            )
            .truncate(),
        )
        .on_hover_text(db_display);
        ui.add_space(6.0);

        ui.add_space(10.0);
        if self.clear_history_armed {
            Frame::default()
                .fill(palette.danger_bg)
                .stroke(Stroke::new(1.0_f32, palette.danger_border))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(
                                "すべての学習履歴（変換回数・修正記録・前後文脈）を完全に消去しますか？",
                            )
                            .size(12.0)
                            .color(palette.danger),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("キャンセル").clicked() {
                                self.clear_history_armed = false;
                            }
                            if danger_button(ui, palette, "消去を実行").clicked() {
                                match self.context.history_mut().clear_all() {
                                    Ok(removed) => {
                                        self.clear_history_armed = false;
                                        self.refresh_history_list();
                                        self.history_rev = self.history_rev.wrapping_add(1);
                                        self.sandbox_cache = None;
                                        self.set_status(
                                            format!("{removed} 件の学習履歴を消去しました"),
                                            false,
                                        );
                                    }
                                    Err(error) => {
                                        self.clear_history_armed = false;
                                        self.set_status(
                                            format!("履歴消去に失敗しました: {error}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        });
                    });
                });
        } else {
            ui.horizontal(|ui| {
                let has_entries = !self.history_fallback && self.history_total_count > 0;
                if ui
                    .add_enabled(
                        has_entries,
                        egui::Button::new(
                            RichText::new("学習履歴をすべて消去").color(palette.danger),
                        ),
                    )
                    .clicked()
                {
                    self.clear_history_armed = true;
                }
            });
        }
        result_list(ui, palette, |ui| {
            history_header(ui, palette);
            hairline(ui, palette);
            if self.history_entries.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    RichText::new("表示できる学習履歴がありません。")
                        .size(12.0)
                        .color(palette.muted),
                );
                ui.add_space(4.0);
            } else {
                let mut delete_target: Option<(String, String)> = None;
                for (index, entry) in self.history_entries.iter().enumerate() {
                    ui.push_id(("history_row", index), |ui| {
                        ui.horizontal(|ui| {
                            let width =
                                ui.available_width() - 46.0 - 5.0 * ui.spacing().item_spacing.x;
                            cell_text(ui, width * 0.24, &entry.reading, palette.ink, true);
                            let surface_width = width * 0.32;
                            cell_text(ui, surface_width, &entry.surface, palette.ink, false);
                            cell_text(
                                ui,
                                width * 0.20,
                                domain_label(entry.domain),
                                palette.muted,
                                false,
                            );
                            cell_text(
                                ui,
                                width * 0.12,
                                &entry.commit_count.to_string(),
                                palette.muted,
                                true,
                            );
                            cell_text(
                                ui,
                                width * 0.12,
                                &entry.correction_count.to_string(),
                                palette.muted,
                                true,
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.button("削除").clicked() {
                                    delete_target =
                                        Some((entry.reading.clone(), entry.surface.clone()));
                                }
                            });
                        });
                    });
                    if index + 1 < self.history_entries.len() {
                        hairline(ui, palette);
                    }
                }
                if let Some((reading, surface)) = delete_target {
                    match self.context.history_mut().delete_entry(&reading, &surface) {
                        Ok(true) => {
                            self.refresh_history_list();
                            self.history_rev = self.history_rev.wrapping_add(1);
                            self.sandbox_cache = None;
                            self.set_status(
                                format!("履歴「{reading} → {surface}」を削除しました"),
                                false,
                            );
                        }
                        Ok(false) => {
                            self.refresh_history_list();
                        }
                        Err(error) => {
                            self.set_status(format!("履歴削除に失敗しました: {error}"), true);
                        }
                    }
                }
            }
        });
    }

    fn special_dict_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::TOOLS);
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_CONVENIENCE_CONVERSIONS,
            &mut self.config.enable_convenience_conversions,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }

        group_title(ui, palette, catalog::SPECIAL);
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_SEIYUU_ALIASES,
            &mut self.config.enable_seiyuu_aliases,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_SLANG_CONVERSIONS,
            &mut self.config.enable_slang_conversions,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
        if toggle_row(
            ui,
            palette,
            catalog::ENABLE_OTAKU_CORRECTION,
            &mut self.config.enable_otaku_correction,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
    }

    fn conversion_examples(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::EXAMPLES);
        Frame::default()
            .fill(palette.inset)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                for (index, (reading, output)) in [
                    (
                        "なう / nau",
                        "なう(2026/12/11 20:58:36) / YYYY-MM-DD HH:MM:SS",
                    ),
                    ("uuid", "ランダム生成された UUID v4"),
                    ("=12*34 / 2^10=", "408 / 1024（インライン電卓）"),
                    ("どやこんが / あやねる", "水瀬いのり / 佐倉綾音"),
                    (
                        "じゃくしゃだんせい / ふにゃおす",
                        "弱者男性 ⇔ ふにゃオス（双方向）",
                    ),
                    ("るいずこぴぺ", "ルイズコピペ全文"),
                    (
                        "wktk / kwsk / てえてえ",
                        "ワクワク・わくわく / 詳しく / てぇてぇ・尊い",
                    ),
                ]
                .iter()
                .enumerate()
                {
                    ui.horizontal_top(|ui| {
                        let key_width = (ui.available_width() * 0.36).clamp(110.0, 190.0);
                        ui.add_sized(
                            Vec2::new(key_width, 20.0),
                            egui::Label::new(
                                RichText::new(*reading)
                                    .size(12.0)
                                    .monospace()
                                    .color(palette.ink),
                            )
                            .wrap(),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(*output).size(12.0).color(palette.muted),
                            )
                            .wrap(),
                        );
                    });
                    if index < 6 {
                        hairline(ui, palette);
                    }
                }
            });
    }

    fn sandbox_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, catalog::APPEARANCE);
        segmented_row(
            ui,
            palette,
            catalog::UI_THEME,
            &[
                ("ライト", ThemeMode::Light),
                ("ダーク", ThemeMode::Dark),
                ("システム", ThemeMode::System),
            ],
            &mut self.config.ui_theme,
        );

        group_title(ui, palette, catalog::TEST);
        note(
            ui,
            palette,
            "格子変換・ユーザー辞書・履歴・モデルエイリアス・便利変換を即時評価します（GGUF モデル推論は行いません）。",
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let response = ui.add(
                TextEdit::singleline(&mut self.sandbox_input)
                    .font(TextStyle::Monospace)
                    .hint_text("ローマ字・キーワード・数式を入力")
                    .desired_width((ui.available_width() - 144.0).max(100.0)),
            );
            if response.changed() {
                self.sandbox_input = self.sandbox_input.chars().take(160).collect();
            }
            let enter = response.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            if enter {
                response.request_focus();
            }
            if ui.button("変換").clicked() || enter {
                self.sandbox_cache = None;
            }
            if ui.button("クリア").clicked() {
                self.sandbox_input.clear();
            }
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("サンプル").size(11.5).color(palette.muted));
            for sample in SANDBOX_SAMPLES {
                let selected = self.sandbox_input == *sample;
                let button = if selected {
                    egui::Button::new(RichText::new(*sample).color(palette.accent).monospace())
                        .fill(palette.selected)
                        .stroke(Stroke::new(1.0_f32, palette.selected_border))
                } else {
                    egui::Button::new(RichText::new(*sample).monospace())
                };
                if ui.add(button).clicked() {
                    self.sandbox_input = (*sample).to_owned();
                }
            }
        });
        ui.add_space(12.0);
    }

    fn sandbox_output(&mut self, ui: &mut Ui, palette: Palette) {
        let dict_key =
            configured_dict_path(&self.config).map(|path| (path.clone(), file_fingerprint(&path)));
        let desired_key = SandboxKey {
            input: self.sandbox_input.clone(),
            config: self.config.clone(),
            dict: dict_key,
            user_dict_rev: self.user_dict_rev,
            history_rev: self.history_rev,
            model_fetched_at: self.model_fetched_at,
        };
        let needs_eval = self
            .sandbox_cache
            .as_ref()
            .is_none_or(|(key, _)| *key != desired_key);

        let dict_path_display = {
            let _ = self.sandbox_dict();
            self.sandbox_dict.as_ref().map(|(path, _)| path.clone())
        };

        if needs_eval {
            let dict_ref = self.sandbox_dict.as_ref().map(|(_, d)| d);
            let result = evaluate_sandbox_with_context(
                &desired_key.input,
                &desired_key.config,
                dict_ref,
                &mut self.context,
            );
            self.sandbox_cache = Some((desired_key, result));
        }

        let result = &self
            .sandbox_cache
            .as_ref()
            .expect("sandbox cache populated")
            .1;

        group_title(ui, palette, catalog::OUTPUT);
        result_list(ui, palette, |ui| {
            ui.label(
                RichText::new(format!("変換時間  {} µs", result.latency_us))
                    .size(12.0)
                    .color(palette.accent),
            );
            if let Some(path) = dict_path_display {
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("辞書  {}", path.display()))
                            .size(11.0)
                            .color(palette.muted),
                    )
                    .truncate(),
                )
                .on_hover_text(path.display().to_string());
            } else {
                note(
                    ui,
                    palette,
                    "システム辞書未検出のため、内蔵のサンプル辞書を使用しています。",
                );
            }
            ui.add_space(8.0);
            Frame::default()
                .fill(palette.inset)
                .stroke(Stroke::new(1.0_f32, palette.hairline))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(12, 10))
                .show(ui, |ui| {
                    metric_row(ui, palette, "変換出力", &result.display_text);
                    metric_row(ui, palette, "読み", &result.reading);
                    metric_row(ui, palette, "未確定ローマ字", &result.pending_romaji);
                });

            ui.add_space(10.0);
            ui.label(RichText::new("文節").color(palette.muted).size(11.5));
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                if result.segments.is_empty() {
                    ui.label(RichText::new("なし").color(palette.muted));
                }
                for (reading, surface) in &result.segments {
                    segment_chip(ui, palette, reading, surface);
                }
            });

            ui.add_space(10.0);
            ui.label(RichText::new("候補一覧").color(palette.muted).size(11.5));
            ui.add_space(2.0);
            Frame::default()
                .fill(palette.surface)
                .stroke(Stroke::new(1.0_f32, palette.hairline))
                .corner_radius(CornerRadius::same(4))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    if result.candidates.is_empty() {
                        ui.label(RichText::new("なし").color(palette.muted));
                    } else {
                        for (index, candidate) in result.candidates.iter().enumerate() {
                            ui.horizontal_top(|ui| {
                                ui.add_sized(
                                    Vec2::new(24.0, 20.0),
                                    egui::Label::new(
                                        RichText::new(format!("{}", index + 1))
                                            .monospace()
                                            .size(12.0)
                                            .color(palette.muted),
                                    ),
                                );
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(truncate_preview(candidate, 180))
                                            .color(palette.ink),
                                    )
                                    .wrap(),
                                );
                            });
                            if index + 1 < result.candidates.len() {
                                hairline(ui, palette);
                            }
                        }
                    }
                });
        });
    }
}

impl eframe::App for SettingsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_model_refresh(ctx);

        let dark = self.dark_mode(ctx);
        if self.applied_dark != Some(dark) {
            apply_theme(ctx, dark);
            self.applied_dark = Some(dark);
        }

        let before = self.config.clone();
        let shortcuts_enabled = !self.confirm_reset;
        if shortcuts_enabled && ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F)) {
            ctx.memory_mut(|m| m.request_focus(egui::Id::new("settings_search")));
        }
        let popup_or_drag_active =
            ctx.memory(|m| m.any_popup_open()) || ctx.dragged_id().is_some();
        if shortcuts_enabled && !popup_or_drag_active && ctx.input(|i| i.key_pressed(Key::Escape)) {
            if !self.search.is_empty()
                || ctx.memory(|m| m.has_focus(egui::Id::new("settings_search")))
            {
                self.search.clear();
                ctx.memory_mut(|m| m.surrender_focus(egui::Id::new("settings_search")));
            } else if self.tsv_overwrite_path.is_some() {
                self.tsv_overwrite_path = None;
            } else {
                self.tsv_drawer_open = false;
                self.clear_history_armed = false;
            }
        }
        let mut save_requested = false;
        if shortcuts_enabled {
            let command = egui::Modifiers::COMMAND;
            save_requested = ctx.input_mut(|i| i.consume_key(command, Key::S));
            let keys = [
                Key::Num1,
                Key::Num2,
                Key::Num3,
                Key::Num4,
                Key::Num5,
                Key::Num6,
                Key::Num7,
                Key::Num8,
            ];
            if let Some(tab) = ctx.input_mut(|i| {
                keys.into_iter()
                    .zip(Tab::ALL)
                    .find_map(|(key, tab)| i.consume_key(command, key).then_some(tab))
            }) {
                self.search.clear();
                ctx.memory_mut(|m| m.surrender_focus(egui::Id::new("settings_search")));
                self.tab = tab;
            }
        }
        let palette = self.palette(ctx);

        egui::TopBottomPanel::bottom("settings_actions")
            .exact_height(48.0)
            .frame(
                Frame::default()
                    .fill(palette.surface)
                    .stroke(Stroke::new(1.0_f32, palette.hairline))
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| self.action_bar(ui, palette));

        egui::SidePanel::left("settings_nav")
            .resizable(false)
            .exact_width(169.0)
            .frame(
                Frame::default()
                    .fill(palette.sidebar)
                    .stroke(Stroke::new(0.0_f32, Color32::TRANSPARENT))
                    .inner_margin(Margin::symmetric(12, 0)),
            )
            .show(ctx, |ui| self.sidebar(ui, palette));

        egui::CentralPanel::default()
            .frame(
                Frame::default()
                    .fill(palette.surface)
                    .inner_margin(Margin::symmetric(24, 12)),
            )
            .show(ctx, |ui| self.central(ui, palette));

        if self.confirm_reset {
            let modal = egui::Modal::new(egui::Id::new("reset_settings")).show(ctx, |ui| {
                ui.heading("設定を既定値に戻しますか？");
                ui.label(if self.load_error.is_some() {
                    "読み込めなかった設定ファイルを既定値で上書きします。"
                } else {
                    "すべての設定を既定値に戻して保存します。"
                });
                ui.horizontal(|ui| {
                    if ui.button("キャンセル").clicked() {
                        self.confirm_reset = false;
                    }
                    if ui.button("既定値に戻す").clicked() {
                        self.confirm_reset = false;
                        self.overwrite_armed = true;
                        save_requested = true;
                        self.load_error = None;
                        self.restore_config(KotohaConfig::default());
                    }
                });
            });
            if modal.should_close() {
                self.confirm_reset = false;
            }
        }
        self.commit_paths(ctx);
        let now = ctx.input(|i| i.time);
        let closing = ctx.input(|i| i.viewport().close_requested());
        let can_save = save_enabled(
            self.dirty(),
            self.load_error.as_deref(),
            self.overwrite_armed,
        );
        if self.config != before {
            if self.edit_baseline.is_none() {
                self.edit_baseline = Some(self.saved_config.clone());
            }
            self.pending_save_at = Some(now + 0.30);
        }
        let debounce_ready = self
            .pending_save_at
            .is_some_and(|deadline| now >= deadline && ctx.dragged_id().is_none());
        if can_save && (save_requested || closing || debounce_ready) {
            self.save();
            ctx.request_repaint();
        } else if let Some(deadline) = self.pending_save_at {
            let wait_ms = ((deadline - now).max(0.05) * 1000.0) as u64;
            ctx.request_repaint_after(Duration::from_millis(wait_ms));
        }
    }
}

fn open_context_for_config(
    config: &KotohaConfig,
) -> (ContextManager, Option<PathBuf>, bool, Option<String>) {
    match resolve_history_path(config) {
        None => match ContextManager::in_memory() {
            Ok(context) => (context, None, false, None),
            Err(error) => panic!("failed to initialize in-memory context: {error}"),
        },
        Some(path) if path.is_file() => match ContextManager::open(&path) {
            Ok(context) => (context, Some(path), true, None),
            Err(error) => (
                ContextManager::in_memory().expect("in-memory context fallback"),
                Some(path),
                true,
                Some(error.to_string()),
            ),
        },
        Some(path) => (
            ContextManager::in_memory().expect("in-memory context fallback"),
            Some(path),
            false,
            None,
        ),
    }
}

fn configure_context_all(
    context: &mut ContextManager,
    config: &KotohaConfig,
    config_path: &std::path::Path,
    model_cache_path: &std::path::Path,
    user_dict_path: Option<&std::path::Path>,
) {
    sync_context_options(context, config);
    context.configure_model_aliases(
        config.enable_ai_model_aliases,
        Some(model_cache_path.to_path_buf()),
        config.auto_fetch_ai_models,
    );
    let owned_user_dict;
    let resolved_user_dict = match user_dict_path {
        Some(path) => Some(path),
        None => {
            owned_user_dict = resolve_user_dict_path(config, config_path);
            owned_user_dict.as_deref()
        }
    };
    if let Some(path) = resolved_user_dict {
        let _ = context.load_user_dict(path);
    }
}

fn path_to_string(path: Option<&PathBuf>) -> String {
    path.map(|p| p.display().to_string()).unwrap_or_default()
}

fn sync_optional_path(text: &str, target: &mut Option<PathBuf>) -> bool {
    let text = text.trim();
    let path = (!text.is_empty()).then(|| std::path::Path::new(text));
    if target.as_deref() == path {
        return false;
    }
    *target = path.map(|p| p.to_owned());
    true
}

fn result_list(ui: &mut Ui, palette: Palette, contents: impl FnOnce(&mut Ui)) {
    Frame::default()
        .fill(palette.inset)
        .stroke(Stroke::new(1.0_f32, palette.hairline))
        .corner_radius(4)
        .inner_margin(Margin::symmetric(10, 8))
        .show(ui, |ui| {
            contents(ui);
        });
}

fn model_alias_row(
    ui: &mut Ui,
    palette: Palette,
    alias: &str,
    primary: &str,
    others: &str,
    is_header: bool,
) {
    let color = if is_header {
        palette.muted
    } else {
        palette.ink
    };
    let size = if is_header { 11.0 } else { 12.0 };
    let width = ui.available_width() - 2.0 * ui.spacing().item_spacing.x;
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(width * 0.30, 20.0),
            egui::Label::new(RichText::new(alias).size(size).color(color).monospace()).truncate(),
        );
        ui.add_sized(
            Vec2::new(width * 0.35, 20.0),
            egui::Label::new(RichText::new(primary).size(size).color(if is_header {
                palette.muted
            } else {
                palette.accent
            }))
            .truncate(),
        );
        let rest_width = ui.available_width();
        ui.add_sized(
            Vec2::new(rest_width, 20.0),
            egui::Label::new(RichText::new(others).size(size).color(palette.muted)).truncate(),
        );
    });
}

fn user_dict_header(ui: &mut Ui, palette: Palette) {
    ui.horizontal(|ui| {
        let width = ui.available_width() - 46.0 - 5.0 * ui.spacing().item_spacing.x;
        cell_text(ui, width * 0.23, "読み", palette.muted, false);
        cell_text(ui, width * 0.29, "単語", palette.muted, false);
        cell_text(ui, width * 0.18, "品詞", palette.muted, false);
        let comment_width = width * 0.30;
        cell_text(ui, comment_width, "コメント", palette.muted, false);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new("操作").size(11.0).color(palette.muted));
        });
    });
}

fn history_header(ui: &mut Ui, palette: Palette) {
    ui.horizontal(|ui| {
        let width = ui.available_width() - 46.0 - 5.0 * ui.spacing().item_spacing.x;
        cell_text(ui, width * 0.24, "読み", palette.muted, false);
        let surface_width = width * 0.32;
        cell_text(ui, surface_width, "単語", palette.muted, false);
        cell_text(ui, width * 0.20, "ドメイン", palette.muted, false);
        cell_text(ui, width * 0.12, "確定", palette.muted, false);
        cell_text(ui, width * 0.12, "修正", palette.muted, false);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new("操作").size(11.0).color(palette.muted));
        });
    });
}

fn cell_text(ui: &mut Ui, width: f32, text: &str, color: Color32, monospace: bool) {
    let mut rich = RichText::new(text).size(12.0).color(color);
    if monospace {
        rich = rich.monospace();
    }
    ui.add_sized(Vec2::new(width, 22.0), egui::Label::new(rich).truncate());
}

fn domain_label(domain: AppDomain) -> &'static str {
    match domain {
        AppDomain::General => "汎用",
        AppDomain::Code => "コード",
        AppDomain::Terminal => "端末",
        AppDomain::Chat => "チャット",
        AppDomain::Browser => "ブラウザ",
        AppDomain::Mail => "メール",
        AppDomain::Doc => "文書",
    }
}

fn file_fingerprint(path: &std::path::Path) -> Option<(SystemTime, u64)> {
    std::fs::metadata(path).ok().and_then(|metadata| {
        metadata
            .modified()
            .ok()
            .map(|mtime| (mtime, metadata.len()))
    })
}

fn save_enabled(dirty: bool, load_error: Option<&str>, overwrite_armed: bool) -> bool {
    (dirty || overwrite_armed) && load_error.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app(config_path: PathBuf) -> SettingsApp {
        let (config, resolved, existed, load_error) = try_load_config_file(Some(&config_path));
        let config_path = resolved.unwrap_or(config_path);
        let saved_config_fingerprint = file_fingerprint(&config_path);
        let model_cache_path = config_path.with_file_name("latest_models.json");
        let (user_dict, user_dict_path, user_dict_error) =
            load_user_dict_for(&config, &config_path);
        let user_dict_read_only = user_dict_error.is_some();
        let (context, loaded_history_path, history_file_exists, history_error) =
            open_context_for_config(&config);
        let history_fallback = history_error.is_some();
        let mut app = SettingsApp {
            model_text: path_to_string(config.model_path.as_ref()),
            dict_text: path_to_string(config.dict_path.as_ref()),
            user_dict_text: path_to_string(config.user_dict_path.as_ref()),
            history_text: config.history_db_path.clone().unwrap_or_default(),
            saved_config: config.clone(),
            config,
            config_path,
            config_existed: existed,
            load_error,
            saved_config_fingerprint,
            external_change_detected: false,
            env_override_keys: Vec::new(),
            overwrite_armed: false,
            undo: None,
            edit_baseline: None,
            pending_save_at: None,
            confirm_reset: false,
            search: String::new(),
            tab: Tab::Input,
            status: String::new(),
            status_is_error: false,
            font_missing: false,
            linux_system_dark: None,
            models: Vec::new(),
            dicts: Vec::new(),
            context,
            loaded_history_path,
            history_file_exists,
            history_error,
            history_fallback,
            model_cache_path,
            model_registry: ModelAliasRegistry::default(),
            model_fetched_at: 0,
            model_refresh_rx: None,
            model_refresh_status: String::new(),
            model_refresh_error: false,
            user_dict,
            user_dict_path,
            user_dict_error,
            user_dict_read_only,
            user_dict_search: String::new(),
            new_dict_reading: String::new(),
            new_dict_surface: String::new(),
            new_dict_pos: "名詞".to_owned(),
            new_dict_comment: String::new(),
            tsv_drawer_open: false,
            tsv_text: String::new(),
            tsv_file_path: String::new(),
            tsv_overwrite_path: None,
            user_dict_rev: 0,
            history_search: String::new(),
            history_entries: Vec::new(),
            history_total_count: 0,
            clear_history_armed: false,
            history_rev: 0,
            sandbox_input: String::new(),
            sandbox_dict_key: None,
            sandbox_dict: None,
            sandbox_cache: None,
            applied_dark: None,
        };
        app.refresh_history_list();
        app
    }

    #[test]
    fn corrupt_settings_load_disables_save_until_explicit_recovery() {
        let root =
            std::env::temp_dir().join(format!("kotoha-settings-save-guard-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let path = root.join("config.json");
        std::fs::write(&path, "{ half-written").expect("write corrupt fixture");

        let (_, resolved, existed, load_error) = try_load_config_file(Some(&path));
        assert_eq!(resolved, Some(path.clone()));
        assert!(existed);
        assert!(load_error.is_some());
        assert!(!save_enabled(true, load_error.as_deref(), false));
        assert!(!save_enabled(false, None, false));
        assert!(
            save_enabled(false, None, true),
            "resetting defaults arms an intentional overwrite even when values already match"
        );
        assert!(
            save_enabled(true, None, false),
            "only an explicit successful reload or reset clears the guard"
        );
        assert_eq!(
            std::fs::read_to_string(&path).expect("original remains"),
            "{ half-written"
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn corrupt_user_dict_blocks_save_and_keeps_error() {
        let root =
            std::env::temp_dir().join(format!("kotoha-app-corrupt-udict-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let cfg_path = root.join("config.json");
        let dict_path = root.join("user_dict.json");
        std::fs::write(&cfg_path, "{}").expect("write config");
        std::fs::write(&dict_path, "{ broken").expect("write corrupt user dict");

        let mut app = test_app(cfg_path);
        assert!(app.user_dict_read_only);
        assert!(app.user_dict_error.is_some());
        let saved = app.save_user_dict_and_sync("保存しました");
        assert!(!saved);
        assert!(app.user_dict_error.is_some());
        assert!(app.status_is_error);
        assert_eq!(std::fs::read_to_string(&dict_path).unwrap(), "{ broken");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn corrupt_history_db_preserves_error_across_refresh() {
        let root =
            std::env::temp_dir().join(format!("kotoha-app-corrupt-hist-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let cfg_path = root.join("config.json");
        let db_path = root.join("history.db");
        std::fs::write(&db_path, b"not a sqlite database").expect("write corrupt db");
        std::fs::write(
            &cfg_path,
            serde_json::json!({"history_db_path": db_path.display().to_string()}).to_string(),
        )
        .expect("write config");

        let mut app = test_app(cfg_path);
        assert!(app.history_fallback);
        assert!(app.history_error.is_some());
        app.refresh_history_list();
        assert!(
            app.history_error.is_some(),
            "refreshing the empty fallback DB must not clear the open error"
        );
        app.reopen_history_context();
        assert!(app.history_fallback);
        assert!(app.history_error.is_some());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn external_config_edit_blocks_overwrite_until_armed() {
        let root =
            std::env::temp_dir().join(format!("kotoha-app-external-edit-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let cfg_path = root.join("config.json");
        std::fs::write(&cfg_path, r#"{"max_candidates": 9}"#).expect("write initial");

        let mut app = test_app(cfg_path.clone());
        // Change file length so (mtime, len) reliably detects the external edit.
        std::fs::write(&cfg_path, r#"{"max_candidates": 15, "threads": 8}"#)
            .expect("write external edit");

        app.config.max_candidates = 12;
        app.save();
        assert!(app.external_change_detected);
        assert!(app.status_is_error);
        let disk = KotohaConfig::try_load_file_from_path(&cfg_path)
            .unwrap()
            .unwrap();
        assert_eq!(disk.max_candidates, 15);
        assert_eq!(disk.threads, 8);

        app.overwrite_armed = true;
        app.save();
        assert!(!app.external_change_detected);
        let disk = KotohaConfig::try_load_file_from_path(&cfg_path)
            .unwrap()
            .unwrap();
        assert_eq!(disk.max_candidates, 12);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn undo_baseline_preserves_initial_value_across_rapid_edits() {
        let root =
            std::env::temp_dir().join(format!("kotoha-app-undo-baseline-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let cfg_path = root.join("config.json");
        std::fs::write(&cfg_path, r#"{"max_candidates": 9}"#).expect("write initial");

        let mut app = test_app(cfg_path);
        app.edit_baseline = Some(app.saved_config.clone());
        app.config.max_candidates = 10;
        app.config.max_candidates = 14;
        app.config.max_candidates = 15;
        app.save();

        let undo = app.undo.expect("undo snapshot captured");
        assert_eq!(undo.max_candidates, 9);
        assert_eq!(app.saved_config.max_candidates, 15);
        let _ = std::fs::remove_dir_all(root);
    }

    fn relative_luminance(c: Color32) -> f32 {
        fn channel(v: u8) -> f32 {
            let s = v as f32 / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
    }

    fn contrast_ratio(a: Color32, b: Color32) -> f32 {
        let la = relative_luminance(a);
        let lb = relative_luminance(b);
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    #[test]
    fn toggle_off_palette_meets_ui_contrast_minimum() {
        for palette in [Palette::LIGHT, Palette::DARK] {
            assert!(
                contrast_ratio(palette.toggle_off, palette.surface) >= 3.0,
                "toggle track vs surface contrast too low"
            );
            assert!(
                contrast_ratio(palette.toggle_knob, palette.toggle_off) >= 3.0,
                "toggle knob vs track contrast too low"
            );
        }
    }
}
