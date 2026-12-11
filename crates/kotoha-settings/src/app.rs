use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, SystemTime};

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Frame, Key, Layout, Margin, RichText, Stroke,
    TextEdit, TextStyle, Ui, Vec2,
};
use kotoha_config::{CompositionStyle, KotohaConfig, PromptFormatSetting, ThemeMode};
use kotoha_context::{
    AppDomain, ContextManager, LearnedEntry, ModelAliasRegistry, ModelAliasSnapshot, UserDict,
    UserDictEntry, refresh_from_openrouter,
};
use kotoha_dict::CompiledDict;
use kotoha_settings::{
    MODEL_ALIAS_FAMILIES, SandboxResult, configured_dict_path, discovered_dicts, discovered_models,
    evaluate_sandbox_with_context, format_unix_jst, load_model_alias_state, load_user_dict_for,
    open_configured_dict, resolve_ai_models_cache_path, resolve_history_path,
    resolve_user_dict_path, sync_context_options, try_load_config,
};

use crate::ui::{
    Palette, PathStatus, apply_theme, danger_button, group_title, hairline, install_japanese_font,
    metric_row, nav_button, note, number_row, path_row, path_status, quick_pick_row, segment_chip,
    segmented_row, toggle_row, truncate_preview, warning_banner,
};

const POS_CHOICES: &[&str] = &["名詞", "固有名詞", "短縮よみ", "顔文字", "定型文"];
const SANDBOX_SAMPLES: &[&str] = &[
    "kyouhaiitenkidesu",
    "nau",
    "sol",
    "opus",
    "doyakonga",
    "jakushadansei",
    "ruizukopipe",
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
    overwrite_armed: bool,
    tab: Tab,
    status: String,
    status_is_error: bool,

    // Path text buffers and discovered local assets.
    model_text: String,
    dict_text: String,
    user_dict_text: String,
    history_text: String,
    models: Vec<PathBuf>,
    dicts: Vec<PathBuf>,
    font_path: Option<PathBuf>,

    // Context engine shared across UserDict, History, Model Aliases, and Sandbox.
    context: ContextManager,
    loaded_history_path: Option<PathBuf>,
    history_file_exists: bool,
    history_error: Option<String>,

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
    user_dict_search: String,
    new_dict_reading: String,
    new_dict_surface: String,
    new_dict_pos: String,
    new_dict_comment: String,
    tsv_drawer_open: bool,
    tsv_text: String,
    tsv_file_path: String,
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
        let font_path = install_japanese_font(&cc.egui_ctx);
        let (config, resolved, existed, load_error) = try_load_config(explicit_config.as_deref());
        let config_path = resolved.unwrap_or_else(|| PathBuf::from("config.json"));

        let model_cache_path = resolve_ai_models_cache_path();
        let (model_registry, model_fetched_at) = load_model_alias_state(&model_cache_path);
        let (user_dict, user_dict_path, user_dict_error) =
            load_user_dict_for(&config, &config_path);

        let (mut context, loaded_history_path, history_file_exists, history_error) =
            open_context_for_config(&config);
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
            overwrite_armed: false,
            tab: Tab::Input,
            status: String::new(),
            status_is_error: false,
            models: discovered_models(),
            dicts: discovered_dicts(),
            font_path,
            context,
            loaded_history_path,
            history_file_exists,
            history_error,
            model_cache_path,
            model_registry,
            model_fetched_at,
            model_refresh_rx: None,
            model_refresh_status: String::new(),
            model_refresh_error: false,
            user_dict,
            user_dict_path,
            user_dict_error,
            user_dict_search: String::new(),
            new_dict_reading: String::new(),
            new_dict_surface: String::new(),
            new_dict_pos: "名詞".to_owned(),
            new_dict_comment: String::new(),
            tsv_drawer_open: false,
            tsv_text: String::new(),
            tsv_file_path: String::new(),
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
        let palette = if dark { Palette::DARK } else { Palette::LIGHT };
        apply_theme(&cc.egui_ctx, palette);
        app.applied_dark = Some(dark);
        app
    }

    fn dark_mode(&self, ctx: &egui::Context) -> bool {
        match self.config.ui_theme {
            ThemeMode::Dark => true,
            ThemeMode::Light => false,
            ThemeMode::System => matches!(ctx.system_theme(), Some(egui::Theme::Dark)),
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
        self.config.sanitize();
        match self.config.save_to(&self.config_path) {
            Ok(()) => {
                self.config_existed = true;
                self.overwrite_armed = false;
                self.saved_config = self.config.clone();
                self.set_status(format!("保存しました: {}", self.config_path.display()), false);
            }
            Err(error) => {
                self.set_status(format!("保存に失敗しました: {error}"), true);
            }
        }
    }

    fn reload(&mut self) {
        match KotohaConfig::try_load_from_path(&self.config_path) {
            Ok(Some(config)) => {
                self.config = config;
                self.saved_config = self.config.clone();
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
                self.config = KotohaConfig::load_from_path(&self.config_path);
                self.saved_config = self.config.clone();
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

    fn reset_defaults(&mut self) {
        self.config = KotohaConfig::default();
        self.sync_path_text();
        self.load_error = None;
        self.overwrite_armed = true;
        self.reload_user_dict();
        self.reopen_history_context();
        self.reconfigure_model_aliases();
        self.sandbox_cache = None;
        self.set_status("既定値に戻しました（保存すると反映されます）", false);
    }

    fn sync_path_text(&mut self) {
        self.model_text = path_to_string(self.config.model_path.as_ref());
        self.dict_text = path_to_string(self.config.dict_path.as_ref());
        self.user_dict_text = path_to_string(self.config.user_dict_path.as_ref());
        self.history_text = self.config.history_db_path.clone().unwrap_or_default();
    }

    fn reload_user_dict(&mut self) {
        let (dict, path, error) = load_user_dict_for(&self.config, &self.config_path);
        self.user_dict = dict;
        self.user_dict_path = path.clone();
        self.user_dict_error = error;
        if let Some(path) = path {
            let _ = self.context.load_user_dict(&path);
        } else {
            self.context.set_user_dict(UserDict::default());
        }
        self.user_dict_rev = self.user_dict_rev.wrapping_add(1);
        self.sandbox_cache = None;
    }

    fn save_user_dict_and_sync(&mut self, message: impl Into<String>) {
        if self.user_dict_path.is_none() {
            self.set_status("ユーザー辞書の保存先パスを決定できません", true);
            return;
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
            }
            Err(error) => {
                self.user_dict_error = Some(error.to_string());
                self.set_status(format!("ユーザー辞書の保存に失敗しました: {error}"), true);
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
            self.user_dict_path.as_deref(),
        );
        self.context = context;
        self.loaded_history_path = loaded_path;
        self.history_file_exists = file_exists;
        self.history_error = error;
        self.clear_history_armed = false;
        self.refresh_history_list();
        self.history_rev = self.history_rev.wrapping_add(1);
        self.sandbox_cache = None;
    }

    fn refresh_history_list(&mut self) {
        if self.loaded_history_path.is_some() && !self.history_file_exists {
            self.history_entries.clear();
            self.history_total_count = 0;
            return;
        }
        match self.context.history().list_entries(&self.history_search, 100) {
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
        ui.add_space(18.0);
        ui.label(
            RichText::new("こと葉")
                .font(FontId::proportional(21.0))
                .color(palette.ink)
                .strong(),
        );
        ui.label(RichText::new("IME 設定").color(palette.muted).size(11.5));
        ui.add_space(16.0);
        for (index, tab) in Tab::ALL.iter().copied().enumerate() {
            let response = nav_button(ui, palette, tab.label(), self.tab == tab);
            if response.clicked() || response.changed() {
                self.tab = tab;
            }
            if index + 1 < Tab::ALL.len() {
                ui.add_space(2.0);
            }
        }
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add_space(12.0);
            let font = self
                .font_path
                .as_ref()
                .and_then(|path| path.file_name())
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| "system font".to_owned());
            ui.label(RichText::new(font).size(10.5).color(palette.muted));
            ui.label(
                RichText::new("Ctrl+1〜8 で切替")
                    .size(10.0)
                    .color(palette.muted),
            );
        });
    }

    fn action_bar(&mut self, ui: &mut Ui, palette: Palette) {
        ui.horizontal(|ui| {
            if ui.button("既定値に戻す").clicked() {
                self.reset_defaults();
            }
            if ui.button("再読み込み").clicked() {
                self.reload();
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let save = ui.add_enabled(
                    save_enabled(
                        self.dirty(),
                        self.load_error.as_deref(),
                        self.overwrite_armed,
                    ),
                    egui::Button::new("保存 (Ctrl+S)"),
                );
                if save.clicked() {
                    self.save();
                }
                let state = if self.dirty() {
                    "未保存の変更"
                } else {
                    "保存済み"
                };
                let color = if self.dirty() {
                    palette.warn
                } else {
                    palette.ok
                };
                ui.label(RichText::new(state).color(color));
                if !self.config_existed && self.load_error.is_none() {
                    ui.label(
                        RichText::new("設定ファイル未作成")
                            .color(palette.muted)
                            .size(11.5),
                    );
                }
                if !self.status.is_empty() {
                    let color = if self.status_is_error {
                        palette.warn
                    } else {
                        palette.muted
                    };
                    ui.label(RichText::new(&self.status).color(color).size(11.5));
                }
            });
        });
    }

    fn central(&mut self, ui: &mut Ui, palette: Palette) {
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(self.tab.label())
                    .font(FontId::proportional(19.0))
                    .color(palette.ink)
                    .strong(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(self.config_path.display().to_string())
                        .monospace()
                        .size(10.5)
                        .color(palette.muted),
                );
            });
        });
        ui.add_space(8.0);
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
        egui::ScrollArea::vertical()
            .id_salt(("central_scroll", self.tab as usize))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width().min(760.0));
                match self.tab {
                    Tab::Input => self.input_tab(ui, palette),
                    Tab::Prediction => self.prediction_tab(ui, palette),
                    Tab::AutoCommit => self.auto_commit_tab(ui, palette),
                    Tab::Neural => self.neural_tab(ui, palette),
                    Tab::UserDict => self.user_dict_tab(ui, palette),
                    Tab::History => self.history_tab(ui, palette),
                    Tab::SpecialDict => self.special_dict_tab(ui, palette),
                    Tab::Sandbox => self.sandbox_tab(ui, palette),
                }
            });
    }

    fn input_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "変換スタイル");
        segmented_row(
            ui,
            palette,
            "変換表示",
            "ライブ変換か、Mozc 風ひらがな表示かを選びます。",
            &[
                ("ライブ", CompositionStyle::Live),
                ("Mozc", CompositionStyle::Mozc),
            ],
            &mut self.config.composition_style,
        );

        group_title(ui, palette, "ローマ字と誤字補正");
        toggle_row(
            ui,
            palette,
            "誤字耐性変換",
            "ローマ字の打ち間違い・濁点や小書きの抜け・隣接キーの入れ替えを補正します。",
            &mut self.config.enable_typo_correction,
        );
        toggle_row(
            ui,
            palette,
            "数字の句読点を保持",
            "3.14 や 1,000 の . と , を半角数字の一部として保持します。",
            &mut self.config.romaji_numeric_punctuation,
        );
        toggle_row(
            ui,
            palette,
            "www を字面どおり入力",
            "笑いの w 連打をローマ字変換せず、そのまま残します。",
            &mut self.config.romaji_www_literal,
        );
        toggle_row(
            ui,
            palette,
            "mb/mp を ん として変換",
            "namba や sempai の m を b/p の前で ん に変換します。",
            &mut self.config.romaji_mb_mp_n,
        );
        toggle_row(
            ui,
            palette,
            "英単語混じり入力",
            "VSCode のような英語・コード片を自動判定して保持します。",
            &mut self.config.auto_english_mix,
        );

        group_title(ui, palette, "編集操作");
        toggle_row(
            ui,
            palette,
            "ひらがな単位で削除",
            "Backspace をローマ字 1 文字ではなく、かな 1 文字単位で扱います。",
            &mut self.config.hiragana_backspace,
        );
        toggle_row(
            ui,
            palette,
            "Shift+Space で全角スペース",
            "入力中でないとき Shift+Space を全角スペースにします。",
            &mut self.config.shift_space_fullwidth,
        );
    }

    fn prediction_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "予測・Tab 補完");
        toggle_row(
            ui,
            palette,
            "入力予測",
            "読みの途中で前方一致する語句・定型表現を予測候補として表示します。",
            &mut self.config.enable_predictions,
        );
        toggle_row(
            ui,
            palette,
            "内蔵 Embedding 次単語推測",
            "ローカルの内蔵 Embedding により、入力文脈に合う次単語を推測します。",
            &mut self.config.enable_embedding_prediction,
        );
        toggle_row(
            ui,
            palette,
            "Tab キーで予測補完を確定",
            "予測候補が表示されているときに Tab キーで補完を確定します。",
            &mut self.config.enable_tab_completion,
        );

        group_title(ui, palette, "文節・候補表示");
        toggle_row(
            ui,
            palette,
            "日付・時刻候補",
            "きょう、いま、ことしなどにローカルな日付表記を追加します。",
            &mut self.config.enable_datetime_candidates,
        );
        toggle_row(
            ui,
            palette,
            "kototok 文節推定",
            "統計的な文節境界を辞書の品詞規則に併用します。",
            &mut self.config.enable_kototok_segmentation,
        );
        number_row(
            ui,
            palette,
            "候補数",
            "候補窓に並べる最大件数です（3〜18）。",
            &mut self.config.max_candidates,
            3..=18,
        );
    }

    fn auto_commit_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "確定タイミング");
        toggle_row(
            ui,
            palette,
            "候補選択で確定",
            "最後の文節で候補を選んだとき、そのまま確定します。",
            &mut self.config.auto_commit_on_candidate_pick,
        );
        toggle_row(
            ui,
            palette,
            "文末の次の入力で確定",
            "。！？ の後に次の本文キーを打ったとき、前の文を確定します。",
            &mut self.config.auto_commit_on_sentence_end,
        );
        toggle_row(
            ui,
            palette,
            "フォーカス移動で確定",
            "入力欄や IME のフォーカスが外れたとき、未確定文字列を確定します。",
            &mut self.config.auto_commit_on_focus_out,
        );
    }

    fn neural_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "ローカル AI 変換 (GGUF)");
        toggle_row(
            ui,
            palette,
            "AI 変換を使う",
            "ローカル GGUF モデルで候補を検証します。モデル設定は IME 再起動後に反映されます。",
            &mut self.config.enable_neural,
        );
        let model_status = path_status(&self.model_text, self.config.model_path.as_ref());
        path_row(
            ui,
            palette,
            "モデル",
            "GGUF チェックポイントのパスです。",
            &mut self.model_text,
            model_status,
        );
        sync_optional_path(&self.model_text, &mut self.config.model_path);
        quick_pick_row(
            ui,
            palette,
            "検出済みモデル",
            &self.models,
            5,
            &mut self.model_text,
        );
        sync_optional_path(&self.model_text, &mut self.config.model_path);

        segmented_row(
            ui,
            palette,
            "プロンプト形式",
            "モデルに渡すプロンプトの方言です。自動はファイル名から判定します。",
            &[
                ("自動", PromptFormatSetting::Auto),
                ("Kotoha-Zenz", PromptFormatSetting::KotohaZenz),
                ("Kotoha v1", PromptFormatSetting::KotohaV1),
                ("Zenz v3", PromptFormatSetting::ZenzV3),
            ],
            &mut self.config.prompt_format,
        );
        number_row(
            ui,
            palette,
            "GPU レイヤ数",
            "0 は CPU のみ、99 は可能な範囲で GPU に載せます。",
            &mut self.config.ngl,
            0..=99,
        );
        number_row(
            ui,
            palette,
            "スレッド数",
            "llama.cpp の CPU スレッド数です。",
            &mut self.config.threads,
            1..=32,
        );
        number_row(
            ui,
            palette,
            "周辺テキスト上限",
            "AI に渡す周辺テキストの文字数です。0 で無効、最大 128（保存直後に反映）。",
            &mut self.config.neural_max_context_chars,
            0..=128,
        );
        note(
            ui,
            palette,
            "モデル、GPU レイヤ数、スレッド数は IME 再起動後に反映されます。",
        );

        ui.add_space(6.0);
        group_title(ui, palette, "AI モデル名エイリアス");
        if toggle_row(
            ui,
            palette,
            "モデルエイリアス変換",
            "sol / opus / hydrogen などの読みを最新の正式モデル名へ変換します。",
            &mut self.config.enable_ai_model_aliases,
        ) {
            self.reconfigure_model_aliases();
        }
        if toggle_row(
            ui,
            palette,
            "24時間ごとに最新モデル名を自動取得",
            "OpenRouter 公開カタログから新しいモデル名をバックグラウンドで定期取得します。",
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
                ui.horizontal(|ui| {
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
                        ui.label(
                            RichText::new(self.model_cache_path.display().to_string())
                                .monospace()
                                .size(10.5)
                                .color(palette.muted),
                        );
                    });
                });
                if !self.model_refresh_status.is_empty() {
                    ui.add_space(4.0);
                    let color = if self.model_refresh_error {
                        palette.warn
                    } else {
                        palette.ok
                    };
                    ui.label(RichText::new(&self.model_refresh_status).size(11.5).color(color));
                }
            });

        ui.add_space(8.0);
        ui.label(
            RichText::new("現在解決されているモデルエイリアス")
                .size(11.5)
                .color(palette.muted),
        );
        ui.add_space(4.0);
        Frame::default()
            .fill(palette.surface)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                model_alias_row(ui, palette, "読み / エイリアス", "第一候補", "その他の候補", true);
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

        group_title(ui, palette, "単語を追加");
        Frame::default()
            .fill(palette.inset)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                let mut submit = false;
                ui.horizontal_wrapped(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new("読み").size(11.0).color(palette.muted));
                        let r = ui.add(
                            TextEdit::singleline(&mut self.new_dict_reading)
                                .hint_text("例: かなで")
                                .desired_width(130.0),
                        );
                        if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            submit = true;
                        }
                    });
                    ui.vertical(|ui| {
                        ui.label(RichText::new("単語").size(11.0).color(palette.muted));
                        let r = ui.add(
                            TextEdit::singleline(&mut self.new_dict_surface)
                                .hint_text("例: 奏")
                                .desired_width(155.0),
                        );
                        if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            submit = true;
                        }
                    });
                    ui.vertical(|ui| {
                        ui.label(RichText::new("品詞").size(11.0).color(palette.muted));
                        egui::ComboBox::from_id_salt("user_dict_pos_combo")
                            .selected_text(&self.new_dict_pos)
                            .width(104.0)
                            .show_ui(ui, |ui| {
                                for pos in POS_CHOICES {
                                    ui.selectable_value(
                                        &mut self.new_dict_pos,
                                        (*pos).to_owned(),
                                        *pos,
                                    );
                                }
                            });
                    });
                    ui.vertical(|ui| {
                        ui.label(RichText::new("コメント").size(11.0).color(palette.muted));
                        let r = ui.add(
                            TextEdit::singleline(&mut self.new_dict_comment)
                                .hint_text("任意")
                                .desired_width(140.0),
                        );
                        if r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                            submit = true;
                        }
                    });
                    ui.vertical(|ui| {
                        ui.add_space(16.0);
                        let can_add = !self.new_dict_reading.trim().is_empty()
                            && !self.new_dict_surface.trim().is_empty();
                        if ui
                            .add_enabled(can_add, egui::Button::new("追加"))
                            .clicked()
                        {
                            submit = true;
                        }
                    });
                });

                if submit
                    && !self.new_dict_reading.trim().is_empty()
                    && !self.new_dict_surface.trim().is_empty()
                {
                    let entry = UserDictEntry {
                        reading: self.new_dict_reading.trim().to_owned(),
                        surface: self.new_dict_surface.trim().to_owned(),
                        pos: self.new_dict_pos.clone(),
                        comment: self.new_dict_comment.trim().to_owned(),
                    };
                    if self.user_dict.add_or_update(entry) {
                        self.new_dict_reading.clear();
                        self.new_dict_surface.clear();
                        self.new_dict_comment.clear();
                        let count = self.user_dict.entries().len();
                        self.save_user_dict_and_sync(format!(
                            "ユーザー辞書に追加・保存しました（全 {count} 件）"
                        ));
                    }
                }
            });

        group_title(ui, palette, "登録済みエントリ");
        ui.horizontal(|ui| {
            ui.add(
                TextEdit::singleline(&mut self.user_dict_search)
                    .hint_text("読み・単語・品詞・コメントで検索")
                    .desired_width(260.0),
            );
            if ui.button("再読み込み").clicked() {
                self.reload_user_dict();
                self.set_status("ユーザー辞書を再読み込みしました", false);
            }
            let tsv_label = if self.tsv_drawer_open {
                "TSV ツールを閉じる"
            } else {
                "Mozc TSV インポート / エクスポート"
            };
            if ui.button(tsv_label).clicked() {
                self.tsv_drawer_open = !self.tsv_drawer_open;
                if self.tsv_drawer_open && self.tsv_text.is_empty() {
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
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(
                        RichText::new(path.display().to_string())
                            .monospace()
                            .size(10.5)
                            .color(palette.muted),
                    );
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
                    ui.horizontal(|ui| {
                        ui.add(
                            TextEdit::singleline(&mut self.tsv_file_path)
                                .font(TextStyle::Monospace)
                                .hint_text("任意の TSV ファイルパス（.txt / .tsv）")
                                .desired_width(340.0),
                        );
                        if ui.button("ファイルから読込").clicked() {
                            let path = kotoha_config::expand_tilde(self.tsv_file_path.trim());
                            match std::fs::read_to_string(&path) {
                                Ok(contents) => {
                                    self.tsv_text = contents;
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
                            let path = kotoha_config::expand_tilde(self.tsv_file_path.trim());
                            let exported = self.user_dict.export_mozc_tsv();
                            self.tsv_text = exported.clone();
                            match std::fs::write(&path, exported) {
                                Ok(()) => {
                                    self.set_status(
                                        format!("TSV ファイルを書き出しました: {}", path.display()),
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
                    });
                    ui.add_space(6.0);
                    ui.add(
                        TextEdit::multiline(&mut self.tsv_text)
                            .font(TextStyle::Monospace)
                            .desired_rows(5)
                            .desired_width(f32::INFINITY)
                            .hint_text("かなで\t奏\t固有名詞\tメモ"),
                    );
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("TSV をインポート").clicked() {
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
        Frame::default()
            .fill(palette.surface)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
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
                                cell_text(ui, 130.0, &entry.reading, palette.ink, true);
                                cell_text(ui, 160.0, &entry.surface, palette.ink, false);
                                cell_text(ui, 88.0, &entry.pos, palette.muted, false);
                                let comment_width = (ui.available_width() - 68.0).max(90.0);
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
                                    if ui.button("削除").clicked() {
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
                    if let Some((reading, surface)) = remove_target
                        && self.user_dict.remove(&reading, &surface)
                    {
                        self.save_user_dict_and_sync(format!(
                            "「{reading} → {surface}」を削除しました"
                        ));
                    }
                }
            });

        ui.add_space(8.0);
        group_title(ui, palette, "辞書ファイルの場所");
        let user_dict_status = path_status(&self.user_dict_text, self.user_dict_path.as_ref());
        let user_path_outcome = path_row(
            ui,
            palette,
            "ユーザー辞書ファイル",
            "空なら設定ファイルと同じフォルダの user_dict.json を使用します。",
            &mut self.user_dict_text,
            user_dict_status,
        );
        sync_optional_path(&self.user_dict_text, &mut self.config.user_dict_path);
        if user_path_outcome.lost_focus {
            self.reload_user_dict();
        }

        let dict_status = path_status(&self.dict_text, self.config.dict_path.as_ref());
        path_row(
            ui,
            palette,
            "システム辞書 (.kdict)",
            "コンパイル済み .kdict のパスです。空なら標準場所を探します。",
            &mut self.dict_text,
            dict_status,
        );
        sync_optional_path(&self.dict_text, &mut self.config.dict_path);
        quick_pick_row(
            ui,
            palette,
            "検出済み辞書",
            &self.dicts,
            4,
            &mut self.dict_text,
        );
        sync_optional_path(&self.dict_text, &mut self.config.dict_path);
    }

    fn history_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "自動学習とプライバシー");
        if toggle_row(
            ui,
            palette,
            "変換履歴を参照・記録する",
            "確定した語をローカル履歴に記録し、以後の変換で優先します。",
            &mut self.config.enable_history,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
        if toggle_row(
            ui,
            palette,
            "確定語句を自動学習する",
            "変換確定や修正操作から新しい読み・表記の組を自動学習します。",
            &mut self.config.enable_auto_learning,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }

        let history_outcome = path_row(
            ui,
            palette,
            "履歴データベース",
            "空なら標準場所、:memory: なら RAM のみに保持します。",
            &mut self.history_text,
            PathStatus::Optional,
        );
        if self.history_text.trim().is_empty() {
            self.config.history_db_path = None;
        } else {
            self.config.history_db_path = Some(self.history_text.trim().to_owned());
        }
        if history_outcome.lost_focus {
            self.reopen_history_context();
        }

        toggle_row(
            ui,
            palette,
            "クリップボード語彙",
            "明示的に有効化した場合だけ、RAM 内で最近のクリップボード語彙を参照します。",
            &mut self.config.enable_clipboard_rag,
        );

        group_title(ui, palette, "学習済み履歴エントリ");
        if let Some(error) = &self.history_error {
            warning_banner(ui, palette, &format!("履歴データベースエラー: {error}"));
            ui.add_space(6.0);
        }

        ui.horizontal(|ui| {
            let search_response = ui.add(
                TextEdit::singleline(&mut self.history_search)
                    .hint_text("読み・単語で絞り込み（最大 100 件）")
                    .desired_width(270.0),
            );
            if search_response.changed() {
                self.refresh_history_list();
            }
            if ui.button("再読み込み").clicked() {
                self.reopen_history_context();
                self.set_status("学習履歴を再読み込みしました", false);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let count_text = if self.loaded_history_path.is_some() && !self.history_file_exists
                {
                    "0 件（未作成）".to_owned()
                } else {
                    format!("登録数: {} 件", self.history_total_count)
                };
                ui.label(RichText::new(count_text).size(11.5).color(palette.muted));
            });
        });

        let db_label = self
            .loaded_history_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| ":memory:（メモリ内のみ）".to_owned());
        ui.label(
            RichText::new(format!("DB: {db_label}"))
                .monospace()
                .size(10.5)
                .color(palette.muted),
        );
        ui.add_space(6.0);

        Frame::default()
            .fill(palette.surface)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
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
                                cell_text(ui, 130.0, &entry.reading, palette.ink, true);
                                let surface_width = (ui.available_width() - 260.0).max(110.0);
                                cell_text(ui, surface_width, &entry.surface, palette.ink, false);
                                cell_text(
                                    ui,
                                    72.0,
                                    domain_label(entry.domain),
                                    palette.muted,
                                    false,
                                );
                                cell_text(
                                    ui,
                                    52.0,
                                    &entry.commit_count.to_string(),
                                    palette.muted,
                                    true,
                                );
                                cell_text(
                                    ui,
                                    52.0,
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
                let has_entries = self.history_total_count > 0;
                if ui
                    .add_enabled(
                        has_entries,
                        egui::Button::new(RichText::new("学習履歴をすべて消去").color(palette.danger)),
                    )
                    .clicked()
                {
                    self.clear_history_armed = true;
                }
            });
        }
    }

    fn special_dict_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "便利変換");
        if toggle_row(
            ui,
            palette,
            "便利変換を有効にする",
            "「なう」→ なう(2026/12/11 20:58:36)、日時、UUID、「=12*34」電卓を有効にします。",
            &mut self.config.enable_convenience_conversions,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }

        group_title(ui, palette, "ネタ・専門辞書");
        if toggle_row(
            ui,
            palette,
            "声優愛称辞書",
            "声優の愛称・あだ名から本名へ変換します（例: どやこんが → 水瀬いのり、あやねる → 佐倉綾音）。",
            &mut self.config.enable_seiyuu_aliases,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
        if toggle_row(
            ui,
            palette,
            "スラング・コピペ変換",
            "「弱者男性」⇔「ふにゃおす」の双方向変換や「るいずこぴぺ」（ルイズコピペ内蔵）を有効にします。",
            &mut self.config.enable_slang_conversions,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }
        if toggle_row(
            ui,
            palette,
            "オタク文章の自動補正",
            "wktk → わくわく、kwsk → 詳しく 等、ネットスラングを含む文章の読みやすい候補を提案します。",
            &mut self.config.enable_otaku_correction,
        ) {
            sync_context_options(&mut self.context, &self.config);
            self.sandbox_cache = None;
        }

        group_title(ui, palette, "変換例");
        Frame::default()
            .fill(palette.inset)
            .stroke(Stroke::new(1.0_f32, palette.hairline))
            .corner_radius(CornerRadius::same(4))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                for (index, (reading, output)) in [
                    ("なう / nau", "なう(2026/12/11 20:58:36) / YYYY-MM-DD HH:MM:SS"),
                    ("uuid", "ランダム生成された UUID v4"),
                    ("=12*34 / 2^10=", "408 / 1024（インライン電卓）"),
                    ("どやこんが / あやねる", "水瀬いのり / 佐倉綾音"),
                    ("じゃくしゃだんせい / ふにゃおす", "弱者男性 ⇔ ふにゃおす（双方向）"),
                    ("るいずこぴぺ", "ルイズコピペ全文"),
                    ("wktk / kwsk / てえてえ", "ワクワク・わくわく / 詳しく / てぇてぇ・尊い"),
                ]
                .iter()
                .enumerate()
                {
                    ui.horizontal(|ui| {
                        cell_text(ui, 200.0, reading, palette.ink, true);
                        ui.label(RichText::new(*output).size(12.0).color(palette.muted));
                    });
                    if index < 6 {
                        hairline(ui, palette);
                    }
                }
            });
    }

    fn sandbox_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "外観");
        segmented_row(
            ui,
            palette,
            "テーマ",
            "設定画面の配色です。変更はすぐこの画面に反映されます。",
            &[
                ("ライト", ThemeMode::Light),
                ("ダーク", ThemeMode::Dark),
                ("システム", ThemeMode::System),
            ],
            &mut self.config.ui_theme,
        );

        group_title(ui, palette, "試打テスト");
        note(
            ui,
            palette,
            "編集中の設定・ユーザー辞書・モデルエイリアス・便利変換を同じ変換エンジンで即時評価します。",
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let response = ui.add(
                TextEdit::singleline(&mut self.sandbox_input)
                    .font(TextStyle::Monospace)
                    .hint_text("ローマ字・キーワード・数式を入力")
                    .desired_width(430.0),
            );
            if response.changed() {
                self.sandbox_input = self.sandbox_input.chars().take(160).collect();
            }
            if ui.button("再計測").clicked() {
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

        ui.horizontal(|ui| {
            if let Some(path) = dict_path_display {
                ui.label(
                    RichText::new(format!("辞書: {}", path.display()))
                        .size(11.0)
                        .color(palette.muted)
                        .monospace(),
                );
            } else {
                ui.label(
                    RichText::new("辞書: 未検出（内蔵の最小サンプル＋コンテキスト辞書で動作確認中）")
                        .size(11.0)
                        .color(palette.warn),
                );
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                Frame::default()
                    .fill(palette.inset)
                    .stroke(Stroke::new(1.0_f32, palette.hairline))
                    .corner_radius(CornerRadius::same(3))
                    .inner_margin(Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(format!("変換時間: {} µs", result.latency_us))
                                .monospace()
                                .size(11.5)
                                .color(palette.accent),
                        );
                    });
            });
        });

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
                                    RichText::new(truncate_preview(candidate, 180)).color(palette.ink),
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
    }
}

impl eframe::App for SettingsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_model_refresh(ctx);

        let dark = self.dark_mode(ctx);
        if self.applied_dark != Some(dark) {
            let palette = if dark { Palette::DARK } else { Palette::LIGHT };
            apply_theme(ctx, palette);
            self.applied_dark = Some(dark);
        }

        let (save_pressed, tab_shortcut) = ctx.input(|input| {
            let save = input.modifiers.command && input.key_pressed(Key::S);
            let tab = if input.modifiers.command {
                [
                    (Key::Num1, Tab::Input),
                    (Key::Num2, Tab::Prediction),
                    (Key::Num3, Tab::AutoCommit),
                    (Key::Num4, Tab::Neural),
                    (Key::Num5, Tab::UserDict),
                    (Key::Num6, Tab::History),
                    (Key::Num7, Tab::SpecialDict),
                    (Key::Num8, Tab::Sandbox),
                ]
                .into_iter()
                .find_map(|(key, tab)| input.key_pressed(key).then_some(tab))
            } else {
                None
            };
            (save, tab)
        });
        if let Some(tab) = tab_shortcut {
            self.tab = tab;
        }
        if save_pressed && self.load_error.is_none() {
            self.save();
        }
        let palette = self.palette(ctx);

        egui::SidePanel::left("settings_nav")
            .exact_width(192.0)
            .frame(
                Frame::default()
                    .fill(palette.sidebar)
                    .stroke(Stroke::new(0.0_f32, Color32::TRANSPARENT))
                    .inner_margin(Margin::symmetric(12, 0)),
            )
            .show(ctx, |ui| self.sidebar(ui, palette));

        egui::TopBottomPanel::bottom("settings_actions")
            .exact_height(48.0)
            .frame(
                Frame::default()
                    .fill(palette.surface)
                    .stroke(Stroke::new(1.0_f32, palette.hairline))
                    .inner_margin(Margin::symmetric(16, 8)),
            )
            .show(ctx, |ui| self.action_bar(ui, palette));

        egui::CentralPanel::default()
            .frame(
                Frame::default()
                    .fill(palette.surface)
                    .inner_margin(Margin::symmetric(24, 12)),
            )
            .show(ctx, |ui| self.central(ui, palette));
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

fn sync_optional_path(text: &str, target: &mut Option<PathBuf>) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        *target = None;
    } else {
        *target = Some(PathBuf::from(trimmed));
    }
}

fn model_alias_row(
    ui: &mut Ui,
    palette: Palette,
    alias: &str,
    primary: &str,
    others: &str,
    is_header: bool,
) {
    let color = if is_header { palette.muted } else { palette.ink };
    let size = if is_header { 11.0 } else { 12.0 };
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(200.0, 20.0),
            egui::Label::new(
                RichText::new(alias)
                    .size(size)
                    .color(color)
                    .monospace(),
            )
            .truncate(),
        );
        ui.add_sized(
            Vec2::new(210.0, 20.0),
            egui::Label::new(
                RichText::new(primary)
                    .size(size)
                    .color(if is_header { palette.muted } else { palette.accent }),
            )
            .truncate(),
        );
        let rest_width = ui.available_width().max(120.0);
        ui.add_sized(
            Vec2::new(rest_width, 20.0),
            egui::Label::new(RichText::new(others).size(size).color(palette.muted)).truncate(),
        );
    });
}

fn user_dict_header(ui: &mut Ui, palette: Palette) {
    ui.horizontal(|ui| {
        cell_text(ui, 130.0, "読み", palette.muted, false);
        cell_text(ui, 160.0, "単語", palette.muted, false);
        cell_text(ui, 88.0, "品詞", palette.muted, false);
        let comment_width = (ui.available_width() - 68.0).max(90.0);
        cell_text(ui, comment_width, "コメント", palette.muted, false);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new("操作").size(11.0).color(palette.muted));
        });
    });
}

fn history_header(ui: &mut Ui, palette: Palette) {
    ui.horizontal(|ui| {
        cell_text(ui, 130.0, "読み", palette.muted, false);
        let surface_width = (ui.available_width() - 260.0).max(110.0);
        cell_text(ui, surface_width, "単語", palette.muted, false);
        cell_text(ui, 72.0, "ドメイン", palette.muted, false);
        cell_text(ui, 52.0, "確定", palette.muted, false);
        cell_text(ui, 52.0, "修正", palette.muted, false);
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
    ui.add_sized(
        Vec2::new(width, 22.0),
        egui::Label::new(rich).truncate(),
    );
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

    #[test]
    fn corrupt_settings_load_disables_save_until_explicit_recovery() {
        let root =
            std::env::temp_dir().join(format!("kotoha-settings-save-guard-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixture");
        let path = root.join("config.json");
        std::fs::write(&path, "{ half-written").expect("write corrupt fixture");

        let (_, resolved, existed, load_error) = try_load_config(Some(&path));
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
}
