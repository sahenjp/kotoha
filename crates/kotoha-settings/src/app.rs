use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId,
    Frame, Key, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke, TextEdit, TextStyle, Ui, Vec2,
    Visuals,
};
use kotoha_config::{CompositionStyle, KotohaConfig, PromptFormatSetting, ThemeMode};
use kotoha_dict::CompiledDict;

use kotoha_settings::{
    configured_dict_path, discovered_dicts, discovered_models, evaluate_sandbox,
    first_existing_font, open_configured_dict, try_load_config,
};

#[derive(Clone, Copy)]
struct Palette {
    sidebar: Color32,
    surface: Color32,
    inset: Color32,
    hairline: Color32,
    ink: Color32,
    muted: Color32,
    accent: Color32,
    accent_hover: Color32,
    selected: Color32,
    selected_border: Color32,
    ok: Color32,
    warn: Color32,
    scrollbar: Color32,
}

impl Palette {
    const LIGHT: Self = Self {
        sidebar: Color32::from_rgb(0xF5, 0xF4, 0xF0),
        surface: Color32::from_rgb(0xFF, 0xFF, 0xFF),
        inset: Color32::from_rgb(0xF9, 0xF8, 0xF5),
        hairline: Color32::from_rgb(0xE4, 0xE2, 0xDC),
        ink: Color32::from_rgb(0x1A, 0x19, 0x17),
        muted: Color32::from_rgb(0x66, 0x63, 0x5B),
        accent: Color32::from_rgb(0x2C, 0x4A, 0x6E),
        accent_hover: Color32::from_rgb(0x23, 0x3C, 0x5A),
        selected: Color32::from_rgb(0xED, 0xF2, 0xF7),
        selected_border: Color32::from_rgb(0xC5, 0xD4, 0xE6),
        ok: Color32::from_rgb(0x2E, 0x6B, 0x46),
        warn: Color32::from_rgb(0x8A, 0x5A, 0x19),
        scrollbar: Color32::from_rgb(0xD4, 0xD2, 0xCC),
    };

    const DARK: Self = Self {
        sidebar: Color32::from_rgb(0x18, 0x18, 0x1A),
        surface: Color32::from_rgb(0x20, 0x20, 0x23),
        inset: Color32::from_rgb(0x27, 0x27, 0x2B),
        hairline: Color32::from_rgb(0x31, 0x31, 0x37),
        ink: Color32::from_rgb(0xEA, 0xE8, 0xE3),
        muted: Color32::from_rgb(0x9E, 0x9B, 0x93),
        accent: Color32::from_rgb(0x7B, 0xA3, 0xD1),
        accent_hover: Color32::from_rgb(0x96, 0xB9, 0xE0),
        selected: Color32::from_rgb(0x26, 0x30, 0x3D),
        selected_border: Color32::from_rgb(0x3B, 0x4B, 0x61),
        ok: Color32::from_rgb(0x7A, 0xB8, 0x94),
        warn: Color32::from_rgb(0xD0, 0xA2, 0x61),
        scrollbar: Color32::from_rgb(0x3E, 0x3E, 0x45),
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Input,
    AutoCommit,
    Prediction,
    Neural,
    Dictionary,
    Sandbox,
}

impl Tab {
    const ALL: [Self; 6] = [
        Self::Input,
        Self::AutoCommit,
        Self::Prediction,
        Self::Neural,
        Self::Dictionary,
        Self::Sandbox,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Input => "入力・ローマ字",
            Self::AutoCommit => "自動確定",
            Self::Prediction => "予測・文節",
            Self::Neural => "AI 変換",
            Self::Dictionary => "辞書・履歴・外観",
            Self::Sandbox => "試打テスト",
        }
    }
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
    model_text: String,
    dict_text: String,
    history_text: String,
    models: Vec<PathBuf>,
    dicts: Vec<PathBuf>,
    font_path: Option<PathBuf>,
    sandbox_input: String,
    sandbox_dict_key: Option<(PathBuf, Option<(SystemTime, u64)>)>,
    sandbox_dict: Option<(PathBuf, CompiledDict)>,
    applied_dark: Option<bool>,
}

impl SettingsApp {
    pub fn new(cc: &eframe::CreationContext<'_>, explicit_config: Option<PathBuf>) -> Self {
        let font_path = install_japanese_font(&cc.egui_ctx);
        let (config, resolved, existed, load_error) = try_load_config(explicit_config.as_deref());
        let config_path = resolved.unwrap_or_else(|| PathBuf::from("config.json"));
        let mut app = Self {
            model_text: config
                .model_path
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_default(),
            dict_text: config
                .dict_path
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_default(),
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
            sandbox_input: "kyouhaiitenkidesu".to_owned(),
            sandbox_dict_key: None,
            sandbox_dict: None,
            applied_dark: None,
        };
        let dark = app.dark_mode(&cc.egui_ctx);
        app.apply_theme(&cc.egui_ctx);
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

    fn apply_theme(&self, ctx: &egui::Context) {
        let palette = self.palette(ctx);
        let dark = palette.surface != Color32::from_rgb(0xFF, 0xFF, 0xFF);
        let mut visuals = if dark {
            Visuals::dark()
        } else {
            Visuals::light()
        };
        visuals.dark_mode = dark;
        visuals.window_shadow = egui::epaint::Shadow::NONE;
        visuals.popup_shadow = egui::epaint::Shadow::NONE;
        visuals.panel_fill = palette.surface;
        visuals.window_fill = palette.surface;
        visuals.window_stroke = Stroke::new(1.0_f32, palette.hairline);
        visuals.faint_bg_color = palette.inset;
        visuals.extreme_bg_color = palette.inset;
        visuals.code_bg_color = palette.inset;
        visuals.hyperlink_color = palette.accent;
        visuals.warn_fg_color = palette.warn;
        visuals.selection.bg_fill = palette.selected;
        visuals.selection.stroke = Stroke::new(1.0_f32, palette.accent);
        visuals.button_frame = true;
        visuals.striped = false;
        visuals.widgets.noninteractive.bg_fill = palette.surface;
        visuals.widgets.noninteractive.weak_bg_fill = palette.surface;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, palette.hairline);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, palette.ink);
        visuals.widgets.inactive.bg_fill = palette.scrollbar;
        visuals.widgets.inactive.weak_bg_fill = palette.inset;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, palette.hairline);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, palette.ink);
        visuals.widgets.inactive.corner_radius = CornerRadius::same(4);
        visuals.widgets.hovered.bg_fill = palette.selected;
        visuals.widgets.hovered.weak_bg_fill = palette.selected;
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, palette.selected_border);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, palette.accent_hover);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(4);
        visuals.widgets.active.bg_fill = palette.selected;
        visuals.widgets.active.weak_bg_fill = palette.selected;
        visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, palette.accent);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, palette.accent);
        visuals.widgets.active.corner_radius = CornerRadius::same(4);
        ctx.set_visuals(visuals);
        ctx.style_mut(|style| {
            style.spacing.item_spacing = Vec2::new(8.0, 8.0);
            style.spacing.button_padding = Vec2::new(10.0, 5.0);
            style.spacing.interact_size = Vec2::new(24.0, 24.0);
            style.spacing.text_edit_width = 340.0;
            style.spacing.scroll = egui::style::ScrollStyle::solid();
            style.spacing.scroll.bar_width = 6.0;
            style.spacing.scroll.bar_inner_margin = 16.0;
            style.spacing.scroll.bar_outer_margin = 4.0;
            style.text_styles.insert(
                TextStyle::Heading,
                FontId::new(18.0, FontFamily::Proportional),
            );
            style
                .text_styles
                .insert(TextStyle::Body, FontId::new(13.5, FontFamily::Proportional));
        });
    }

    fn dirty(&self) -> bool {
        self.config != self.saved_config
    }

    fn mark_saved(&mut self, message: impl Into<String>) {
        self.saved_config = self.config.clone();
        self.status = message.into();
        self.status_is_error = false;
    }

    fn save(&mut self) {
        if self.load_error.is_some() {
            self.status = "読み込みエラーを解消するまで保存できません".to_owned();
            self.status_is_error = true;
            return;
        }
        self.config.sanitize();
        match self.config.save_to(&self.config_path) {
            Ok(()) => {
                self.config_existed = true;
                self.overwrite_armed = false;
                self.mark_saved(format!("保存しました: {}", self.config_path.display()));
            }
            Err(error) => {
                self.status = format!("保存に失敗しました: {error}");
                self.status_is_error = true;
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

    fn reload(&mut self) {
        match KotohaConfig::try_load_from_path(&self.config_path) {
            Ok(Some(config)) => {
                self.config = config;
                self.saved_config = self.config.clone();
                self.sync_path_text();
                self.config_existed = true;
                self.load_error = None;
                self.overwrite_armed = false;
                self.status = "設定を再読み込みしました".to_owned();
                self.status_is_error = false;
            }
            Ok(None) => {
                self.config = KotohaConfig::load_from_path(&self.config_path);
                self.saved_config = self.config.clone();
                self.sync_path_text();
                self.config_existed = false;
                self.load_error = None;
                self.overwrite_armed = false;
                self.status = "設定ファイルがないため既定値を読み込みました".to_owned();
                self.status_is_error = false;
            }
            Err(error) => {
                self.config_existed = self.config_path.is_file();
                self.load_error = Some(error.clone());
                self.status = format!("再読み込みに失敗しました: {error}");
                self.status_is_error = true;
            }
        }
    }

    fn reset_defaults(&mut self) {
        self.config = KotohaConfig::default();
        self.sync_path_text();
        self.load_error = None;
        self.overwrite_armed = true;
        self.status = "既定値に戻しました（保存すると反映されます）".to_owned();
        self.status_is_error = false;
    }

    fn sync_path_text(&mut self) {
        self.model_text = self
            .config
            .model_path
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_default();
        self.dict_text = self
            .config
            .dict_path
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_default();
        self.history_text = self.config.history_db_path.clone().unwrap_or_default();
    }

    fn nav_button(ui: &mut Ui, palette: Palette, label: &str, active: bool) -> egui::Response {
        let width = 148.0;
        let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::click());
        if ui.is_rect_visible(rect) {
            let fill = if active {
                palette.selected
            } else if response.hovered() {
                palette.inset
            } else {
                Color32::TRANSPARENT
            };
            ui.painter().rect_filled(rect, CornerRadius::same(3), fill);
            if active {
                ui.painter().rect_filled(
                    Rect::from_min_size(rect.min, Vec2::new(2.0, rect.height())),
                    CornerRadius::ZERO,
                    palette.accent,
                );
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(3),
                    Stroke::new(1.0_f32, palette.selected_border),
                    egui::epaint::StrokeKind::Inside,
                );
            }
            ui.painter().text(
                Pos2::new(rect.left() + 12.0, rect.center().y),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(13.0),
                if active { palette.accent } else { palette.ink },
            );
        }
        response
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
        ui.add_space(18.0);
        for tab in Tab::ALL {
            if Self::nav_button(ui, palette, tab.label(), self.tab == tab).clicked() {
                self.tab = tab;
            }
            ui.add_space(2.0);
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
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.set_max_width(ui.available_width().min(720.0));
                match self.tab {
                    Tab::Input => self.input_tab(ui, palette),
                    Tab::AutoCommit => self.auto_commit_tab(ui, palette),
                    Tab::Prediction => self.prediction_tab(ui, palette),
                    Tab::Neural => self.neural_tab(ui, palette),
                    Tab::Dictionary => self.dictionary_tab(ui, palette),
                    Tab::Sandbox => self.sandbox_tab(ui, palette),
                }
            });
    }

    fn input_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "入力");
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

    fn prediction_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "予測と文節");
        toggle_row(
            ui,
            palette,
            "入力予測",
            "読みの途中で前方一致する候補を表示します。",
            &mut self.config.enable_predictions,
        );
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
            "候補窓に並べる最大件数です。",
            &mut self.config.max_candidates,
            3..=18,
        );
    }

    fn neural_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "AI 変換");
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
        if self.model_text.trim().is_empty() {
            self.config.model_path = None;
        } else {
            self.config.model_path = Some(PathBuf::from(self.model_text.trim()));
        }
        quick_pick_row(
            ui,
            palette,
            "検出済みモデル",
            &self.models,
            5,
            &mut self.model_text,
        );
        if !self.model_text.trim().is_empty() {
            self.config.model_path = Some(PathBuf::from(self.model_text.trim()));
        }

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
            "AI に渡す周辺テキストの文字数です。0 で無効、最大 128。これは保存後すぐ反映されます。",
            &mut self.config.neural_max_context_chars,
            0..=128,
        );
        note(
            ui,
            palette,
            "モデル、GPU レイヤ数、スレッド数は IME 再起動後に反映されます。周辺テキスト上限だけは保存直後に反映されます。",
        );
    }

    fn dictionary_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "辞書");
        let dict_status = path_status(&self.dict_text, self.config.dict_path.as_ref());
        path_row(
            ui,
            palette,
            "辞書ファイル",
            "コンパイル済み .kdict のパスです。空なら標準場所を探します。",
            &mut self.dict_text,
            dict_status,
        );
        if self.dict_text.trim().is_empty() {
            self.config.dict_path = None;
        } else {
            self.config.dict_path = Some(PathBuf::from(self.dict_text.trim()));
        }
        quick_pick_row(
            ui,
            palette,
            "検出済み辞書",
            &self.dicts,
            4,
            &mut self.dict_text,
        );
        if self.dict_text.trim().is_empty() {
            self.config.dict_path = None;
        } else {
            self.config.dict_path = Some(PathBuf::from(self.dict_text.trim()));
        }

        group_title(ui, palette, "履歴とプライバシー");
        toggle_row(
            ui,
            palette,
            "変換履歴を学習",
            "確定した語をローカル履歴に記録し、以後の変換で優先します。",
            &mut self.config.enable_history,
        );
        path_row(
            ui,
            palette,
            "履歴データベース",
            "空なら標準場所、:memory: なら RAM だけに保持します。",
            &mut self.history_text,
            PathStatus::Optional,
        );
        if self.history_text.trim().is_empty() {
            self.config.history_db_path = None;
        } else {
            self.config.history_db_path = Some(self.history_text.trim().to_owned());
        }
        toggle_row(
            ui,
            palette,
            "クリップボード語彙",
            "明示的に有効化した場合だけ、RAM 内で最近のクリップボード語彙を参照します。",
            &mut self.config.enable_clipboard_rag,
        );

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
    }

    fn sandbox_tab(&mut self, ui: &mut Ui, palette: Palette) {
        group_title(ui, palette, "試打テスト");
        note(
            ui,
            palette,
            "いま編集中の設定で LiveSession を直接動かします。保存前のローマ字設定もここに反映されます。",
        );
        ui.add_space(8.0);
        let response = ui.add(
            TextEdit::singleline(&mut self.sandbox_input)
                .font(TextStyle::Monospace)
                .hint_text("romaji")
                .desired_width(430.0),
        );
        if response.changed() {
            self.sandbox_input = self.sandbox_input.chars().take(160).collect();
        }
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("例").color(palette.muted));
            for sample in [
                "kyouhaiitenkidesu",
                "3.14to1,000en",
                "nambadeVSCodewotsukau",
                "www",
            ] {
                if ui.button(sample).clicked() {
                    self.sandbox_input = sample.to_owned();
                }
            }
        });
        ui.add_space(14.0);

        let sandbox_input = self.sandbox_input.clone();
        let sandbox_config = self.config.clone();
        let dict = self.sandbox_dict();
        let result = evaluate_sandbox(&sandbox_input, &sandbox_config, dict.map(|(_, dict)| dict));
        if let Some((path, _)) = dict {
            ui.label(
                RichText::new(format!("辞書: {}", path.display()))
                    .size(11.0)
                    .color(palette.muted)
                    .monospace(),
            );
        } else {
            ui.label(
                RichText::new("辞書: 未検出（内蔵の最小サンプルで動作確認中）")
                    .size(11.0)
                    .color(palette.warn),
            );
        }
        ui.add_space(8.0);
        metric_row(ui, palette, "読み", &result.reading);
        metric_row(ui, palette, "未確定ローマ字", &result.pending_romaji);
        metric_row(ui, palette, "表示文字列", &result.display_text);
        ui.add_space(8.0);
        ui.label(RichText::new("文節").color(palette.muted).size(11.5));
        ui.horizontal_wrapped(|ui| {
            if result.segments.is_empty() {
                ui.label(RichText::new("なし").color(palette.muted));
            }
            for (reading, surface) in &result.segments {
                segment_chip(ui, palette, reading, surface);
            }
        });
        ui.add_space(8.0);
        ui.label(RichText::new("候補").color(palette.muted).size(11.5));
        if result.candidates.is_empty() {
            ui.label(RichText::new("なし").color(palette.muted));
        } else {
            for (index, candidate) in result.candidates.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!("{}", index + 1))
                            .monospace()
                            .color(palette.muted),
                    );
                    ui.label(RichText::new(candidate).color(palette.ink));
                });
            }
        }
    }
}

impl eframe::App for SettingsApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dark = self.dark_mode(ctx);
        if self.applied_dark != Some(dark) {
            self.apply_theme(ctx);
            self.applied_dark = Some(dark);
        }
        let save_pressed = ctx.input(|input| input.modifiers.command && input.key_pressed(Key::S));
        if save_pressed && self.load_error.is_none() {
            self.save();
        }
        let palette = self.palette(ctx);

        egui::SidePanel::left("settings_nav")
            .exact_width(176.0)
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

fn warning_banner(ui: &mut Ui, palette: Palette, text: &str) {
    Frame::default()
        .fill(palette.inset)
        .stroke(Stroke::new(1.0_f32, palette.warn))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(palette.warn).size(12.0));
        });
}

fn install_japanese_font(ctx: &egui::Context) -> Option<PathBuf> {
    let path = first_existing_font()?;
    let bytes = std::fs::read(&path).ok()?;
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "system-cjk".to_owned(),
        Arc::new(FontData::from_owned(bytes)),
    );
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "system-cjk".to_owned());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .push("system-cjk".to_owned());
    ctx.set_fonts(fonts);
    Some(path)
}

fn group_title(ui: &mut Ui, palette: Palette, text: &str) {
    ui.add_space(10.0);
    ui.label(RichText::new(text).size(12.0).color(palette.muted).strong());
    ui.add_space(4.0);
}

fn note(ui: &mut Ui, palette: Palette, text: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(text).size(11.5).color(palette.muted));
}

fn hairline(ui: &mut Ui, palette: Palette) {
    let rect = ui.available_rect_before_wrap();
    let y = rect.top() + 2.0;
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0_f32, palette.hairline),
    );
    ui.allocate_space(Vec2::new(1.0, 4.0));
}

fn setting_row(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    description: &str,
    control_width: f32,
    control: impl FnOnce(&mut Ui),
) {
    ui.add_space(5.0);
    let row_width = ui.available_width();
    let label_width = (row_width - control_width - 20.0).max(180.0);
    ui.horizontal(|ui| {
        ui.allocate_ui_with_layout(
            Vec2::new(label_width, 48.0),
            Layout::top_down(Align::Min),
            |ui| {
                ui.label(RichText::new(title).color(palette.ink).size(13.0));
                ui.label(RichText::new(description).color(palette.muted).size(11.0));
            },
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            control(ui);
        });
    });
    ui.add_space(5.0);
    hairline(ui, palette);
}

fn toggle_row(ui: &mut Ui, palette: Palette, title: &str, description: &str, value: &mut bool) {
    setting_row(ui, palette, title, description, 40.0, |ui| {
        toggle(ui, palette, value);
    });
}

fn toggle(ui: &mut Ui, palette: Palette, value: &mut bool) {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(40.0, 22.0), Sense::click());
    if response.clicked() {
        *value = !*value;
    }
    if ui.is_rect_visible(rect) {
        let fill = if *value {
            palette.accent
        } else {
            palette.inset
        };
        let stroke = if *value {
            palette.accent
        } else {
            palette.hairline
        };
        ui.painter().rect_filled(rect, CornerRadius::same(11), fill);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(11),
            Stroke::new(1.0_f32, stroke),
            egui::epaint::StrokeKind::Inside,
        );
        let radius = 8.0;
        let x = if *value {
            rect.right() - 11.0
        } else {
            rect.left() + 11.0
        };
        ui.painter()
            .circle_filled(Pos2::new(x, rect.center().y), radius, palette.surface);
    }
    if response.hovered() {
        ui.output_mut(|output| output.cursor_icon = egui::CursorIcon::PointingHand);
    }
}

fn segmented_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    description: &str,
    items: &[(&str, T)],
    value: &mut T,
) {
    let control_width = items
        .iter()
        .map(|(label, _)| (label.chars().count() as f32 * 12.0 + 24.0).clamp(52.0, 116.0))
        .sum::<f32>()
        + items.len().saturating_sub(1) as f32 * 4.0;
    setting_row(ui, palette, title, description, control_width, |ui| {
        ui.horizontal(|ui| {
            for (index, (label, item)) in items.iter().rev().enumerate() {
                let width = (label.chars().count() as f32 * 12.0 + 24.0).clamp(52.0, 116.0);
                let (rect, response) =
                    ui.allocate_exact_size(Vec2::new(width, 27.0), Sense::click());
                if response.clicked() {
                    *value = *item;
                }
                let selected = *value == *item;
                if ui.is_rect_visible(rect) {
                    let fill = if selected {
                        palette.selected
                    } else if response.hovered() {
                        palette.inset
                    } else {
                        palette.surface
                    };
                    let border = if selected {
                        palette.accent
                    } else {
                        palette.hairline
                    };
                    ui.painter().rect_filled(rect, CornerRadius::same(4), fill);
                    ui.painter().rect_stroke(
                        rect,
                        CornerRadius::same(4),
                        Stroke::new(1.0_f32, border),
                        egui::epaint::StrokeKind::Inside,
                    );
                    ui.painter().text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        *label,
                        FontId::proportional(12.0),
                        if selected {
                            palette.accent
                        } else {
                            palette.ink
                        },
                    );
                }
                if index + 1 != items.len() {
                    ui.add_space(4.0);
                }
            }
        });
    });
}

fn number_row<Num: egui::emath::Numeric>(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    description: &str,
    value: &mut Num,
    range: std::ops::RangeInclusive<Num>,
) {
    setting_row(ui, palette, title, description, 86.0, |ui| {
        ui.add(egui::DragValue::new(value).range(range).speed(1.0));
    });
}

#[derive(Clone, Copy)]
enum PathStatus {
    Present,
    Missing,
    Unset,
    Optional,
}

fn path_status(text: &str, configured: Option<&PathBuf>) -> PathStatus {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return PathStatus::Unset;
    }
    if configured.is_some_and(|path| path.is_file()) || PathBuf::from(trimmed).is_file() {
        PathStatus::Present
    } else {
        PathStatus::Missing
    }
}

fn path_row(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    description: &str,
    text: &mut String,
    status: PathStatus,
) {
    setting_row(ui, palette, title, description, 330.0, |ui| {
        ui.vertical(|ui| {
            ui.add(
                TextEdit::singleline(text)
                    .font(TextStyle::Monospace)
                    .desired_width(330.0),
            );
            let (label, color) = match status {
                PathStatus::Present => ("検出済", palette.ok),
                PathStatus::Missing => ("未検出", palette.warn),
                PathStatus::Unset => ("未設定", palette.muted),
                PathStatus::Optional => ("任意", palette.muted),
            };
            ui.label(RichText::new(label).size(10.5).color(color));
        });
    });
}

fn quick_pick_row(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    paths: &[PathBuf],
    limit: usize,
    text: &mut String,
) {
    if paths.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(title).size(11.0).color(palette.muted));
        for path in paths.iter().take(limit) {
            let label = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            if ui.button(label).clicked() {
                *text = path.display().to_string();
            }
        }
    });
    ui.add_space(4.0);
    hairline(ui, palette);
}

fn metric_row(ui: &mut Ui, palette: Palette, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(128.0, 22.0),
            egui::Label::new(RichText::new(label).size(11.5).color(palette.muted)),
        );
        ui.label(RichText::new(if value.is_empty() { "—" } else { value }).color(palette.ink));
    });
}

fn segment_chip(ui: &mut Ui, palette: Palette, reading: &str, surface: &str) {
    Frame::default()
        .fill(palette.inset)
        .stroke(Stroke::new(1.0_f32, palette.hairline))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(RichText::new(surface).size(15.0).color(palette.ink));
                ui.label(
                    RichText::new(reading)
                        .size(10.5)
                        .monospace()
                        .color(palette.muted),
                );
                let width = surface.chars().count().max(reading.chars().count()) as f32 * 13.0;
                let rect = ui.available_rect_before_wrap();
                let x0 = rect.left();
                let y = rect.top() - 4.0;
                ui.painter().line_segment(
                    [Pos2::new(x0, y), Pos2::new(x0 + width.max(24.0), y)],
                    Stroke::new(1.0_f32, palette.accent),
                );
            });
        });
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
