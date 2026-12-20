use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId,
    Frame, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke, TextEdit, TextStyle, Ui, Vec2,
    Visuals,
};
use kotoha_settings::first_existing_font;

#[derive(Clone, Copy)]
pub struct Palette {
    pub sidebar: Color32,
    pub surface: Color32,
    pub inset: Color32,
    pub hairline: Color32,
    pub ink: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub accent_hover: Color32,
    pub selected: Color32,
    pub selected_border: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub danger: Color32,
    pub danger_bg: Color32,
    pub danger_border: Color32,
    pub toggle_off: Color32,
    pub toggle_knob: Color32,
}

impl Palette {
    pub const LIGHT: Self = Self {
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
        danger: Color32::from_rgb(0xA6, 0x3A, 0x32),
        danger_bg: Color32::from_rgb(0xFD, 0xF3, 0xF2),
        danger_border: Color32::from_rgb(0xE8, 0xC4, 0xC0),
        // Keeps >= 3.5:1 contrast against both light surface and white knob.
        toggle_off: Color32::from_rgb(0x85, 0x82, 0x7A),
        toggle_knob: Color32::from_rgb(0xFF, 0xFF, 0xFF),
    };

    pub const DARK: Self = Self {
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
        danger: Color32::from_rgb(0xD8, 0x7A, 0x73),
        danger_bg: Color32::from_rgb(0x2F, 0x20, 0x20),
        danger_border: Color32::from_rgb(0x5A, 0x34, 0x32),
        // Keeps >= 3.2:1 contrast against dark surface and >= 5.0:1 vs white knob.
        toggle_off: Color32::from_rgb(0x6E, 0x6E, 0x78),
        toggle_knob: Color32::from_rgb(0xFF, 0xFF, 0xFF),
    };
}

fn build_style(palette: Palette, dark: bool) -> egui::Style {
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
    visuals.widgets.inactive.bg_fill = palette.inset;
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

    let mut style = egui::Style {
        visuals,
        ..Default::default()
    };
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
    style
}

pub fn apply_theme(ctx: &egui::Context, dark: bool) {
    // Populate both egui style slots so theme switches never expose default visuals.
    ctx.set_style_of(egui::Theme::Light, build_style(Palette::LIGHT, false));
    ctx.set_style_of(egui::Theme::Dark, build_style(Palette::DARK, true));
    ctx.set_theme(if dark {
        egui::ThemePreference::Dark
    } else {
        egui::ThemePreference::Light
    });
}

pub fn install_japanese_font(ctx: &egui::Context) -> Option<PathBuf> {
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

pub fn nav_button(ui: &mut Ui, palette: Palette, label: &str, active: bool) -> egui::Response {
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 30.0), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, active, label)
    });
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
        } else if response.has_focus() {
            ui.painter().rect_stroke(
                rect,
                CornerRadius::same(3),
                Stroke::new(1.0_f32, palette.accent),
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
    if response.hovered() {
        ui.output_mut(|output| output.cursor_icon = egui::CursorIcon::PointingHand);
    }
    response
}

pub fn warning_banner(ui: &mut Ui, palette: Palette, text: &str) {
    Frame::default()
        .fill(palette.inset)
        .stroke(Stroke::new(1.0_f32, palette.warn))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(palette.warn).size(12.0));
        });
}

#[derive(Clone, Copy)]
pub struct Setting {
    pub title: &'static str,
    pub hint: &'static str,
}

impl Setting {
    pub fn jump(self, ui: &Ui) {
        let now = ui.input(|input| input.time);
        ui.data_mut(|data| {
            data.insert_temp(egui::Id::new("search_destination"), (self.title, now, true))
        });
    }

    fn reveal(self, ui: &Ui, rect: Rect, palette: Palette) {
        let id = egui::Id::new("search_destination");
        let Some((title, start, scroll)) =
            ui.data(|data| data.get_temp::<(&'static str, f64, bool)>(id))
        else {
            return;
        };
        if self.title != title {
            return;
        }
        if scroll {
            ui.scroll_to_rect(rect, Some(Align::Center));
            ui.data_mut(|data| data.insert_temp(id, (title, start, false)));
        }
        if ui.input(|i| i.time) - start < 1.5 {
            ui.painter().rect_stroke(
                rect,
                4,
                Stroke::new(1.0_f32, palette.accent),
                egui::StrokeKind::Inside,
            );
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(1500));
        }
    }
}

pub fn group_title(ui: &mut Ui, palette: Palette, setting: Setting) {
    ui.add_space(6.0);
    let label = ui.label(
        RichText::new(setting.title)
            .size(14.0)
            .color(palette.ink)
            .strong(),
    );
    setting.reveal(ui, label.rect.expand(3.0), palette);
    ui.add_space(2.0);
}

pub fn note(ui: &mut Ui, palette: Palette, text: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(text).size(11.5).color(palette.muted));
}

pub fn hairline(ui: &mut Ui, palette: Palette) {
    let available = ui.available_rect_before_wrap();
    let max_rect = ui.max_rect();
    let left = available.left().max(max_rect.left());
    let right = available.right().min(max_rect.right()).max(left);
    let y = available.top() + 2.0;
    ui.painter().line_segment(
        [Pos2::new(left, y), Pos2::new(right, y)],
        Stroke::new(1.0_f32, palette.hairline),
    );
    ui.allocate_space(Vec2::new(0.0, 4.0));
}

fn layout_setting_labels(
    ui: &Ui,
    palette: Palette,
    setting: Setting,
    text_width: f32,
) -> (Arc<egui::Galley>, Arc<egui::Galley>, f32) {
    let title = ui.painter().layout(
        setting.title.to_owned(),
        FontId::proportional(13.5),
        palette.ink,
        text_width,
    );
    let hint = ui.painter().layout(
        setting.hint.to_owned(),
        FontId::proportional(11.5),
        palette.muted,
        text_width,
    );
    let text_height = if setting.hint.is_empty() {
        title.size().y
    } else {
        title.size().y + 4.0 + hint.size().y
    };
    (title, hint, text_height)
}

fn setting_row<R>(
    ui: &mut Ui,
    palette: Palette,
    setting: Setting,
    control_width: f32,
    control_height: f32,
    control: impl FnOnce(&mut Ui) -> R,
) -> R {
    let width = ui.available_width().max(1.0);
    let gap = 12.0;
    let pad_x = 5.0;
    let pad_y = 7.0;
    let side_by_side = width >= control_width + 180.0;
    let origin = ui.available_rect_before_wrap().min;

    let (result, row_rect) = if side_by_side {
        let text_width = (width - control_width - gap - pad_x * 2.0).max(1.0);
        let (title, hint, text_height) = layout_setting_labels(ui, palette, setting, text_width);
        let row_height = text_height.max(control_height) + pad_y * 2.0;
        let row_rect = Rect::from_min_size(origin, Vec2::new(width, row_height));
        let title_pos = Pos2::new(row_rect.left() + pad_x, row_rect.top() + pad_y);
        let hint_pos = title_pos + Vec2::new(0.0, title.size().y + 4.0);
        ui.painter().galley(title_pos, title, palette.ink);
        if !setting.hint.is_empty() {
            ui.painter().galley(hint_pos, hint, palette.muted);
        }
        // Anchor control explicitly to the right edge so ScrollArea/columns cannot clip it.
        let control_right = row_rect.right() - pad_x;
        let control_left = (control_right - control_width).max(row_rect.left() + pad_x);
        let control_top = row_rect.center().y - control_height * 0.5;
        let control_rect = Rect::from_min_size(
            Pos2::new(control_left, control_top),
            Vec2::new((control_right - control_left).max(1.0), control_height),
        );
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(control_rect)
                .layout(Layout::left_to_right(Align::Center)),
        );
        child.set_clip_rect(ui.clip_rect());
        let result = control(&mut child);
        let final_bottom = row_rect.bottom().max(child.min_rect().bottom() + pad_y);
        let final_rect = Rect::from_min_max(row_rect.min, Pos2::new(row_rect.right(), final_bottom));
        ui.advance_cursor_after_rect(final_rect);
        (result, final_rect)
    } else {
        let text_width = (width - pad_x * 2.0).max(1.0);
        let (title, hint, text_height) = layout_setting_labels(ui, palette, setting, text_width);
        let title_pos = Pos2::new(origin.x + pad_x, origin.y + pad_y);
        let hint_pos = title_pos + Vec2::new(0.0, title.size().y + 4.0);
        ui.painter().galley(title_pos, title, palette.ink);
        if !setting.hint.is_empty() {
            ui.painter().galley(hint_pos, hint, palette.muted);
        }
        let control_top = origin.y + pad_y + text_height + 6.0;
        let control_rect = Rect::from_min_size(
            Pos2::new(origin.x + pad_x, control_top),
            Vec2::new(text_width, control_height),
        );
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(control_rect)
                .layout(Layout::left_to_right(Align::Center)),
        );
        child.set_clip_rect(ui.clip_rect());
        let result = control(&mut child);
        let final_bottom = child
            .min_rect()
            .bottom()
            .max(control_top + control_height)
            + pad_y;
        let final_rect = Rect::from_min_max(origin, Pos2::new(origin.x + width, final_bottom));
        ui.advance_cursor_after_rect(final_rect);
        (result, final_rect)
    };
    setting.reveal(ui, row_rect, palette);
    hairline(ui, palette);
    result
}

pub fn toggle_row(ui: &mut Ui, palette: Palette, setting: Setting, value: &mut bool) -> bool {
    let width = ui.available_width();
    let text_width = (width - 64.0).max(1.0);
    let title = ui.painter().layout(
        setting.title.to_owned(),
        FontId::proportional(13.5),
        palette.ink,
        text_width,
    );
    let hint = ui.painter().layout(
        setting.hint.to_owned(),
        FontId::proportional(11.5),
        palette.muted,
        text_width,
    );
    let height = title.size().y + hint.size().y + 18.0;
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(width, height), Sense::click());
    if response.clicked() {
        response.request_focus();
        *value = !*value;
        response.mark_changed();
    }
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Checkbox,
            ui.is_enabled(),
            *value,
            setting.title,
        )
    });
    if ui.is_rect_visible(rect) {
        if response.hovered() || response.has_focus() {
            ui.painter().rect_filled(rect, 4, palette.inset);
        }
        if response.has_focus() {
            ui.painter().rect_stroke(
                rect,
                4,
                Stroke::new(1.0_f32, palette.accent),
                egui::StrokeKind::Inside,
            );
        }
        let origin = rect.min + Vec2::new(5.0, 7.0);
        let hint_pos = origin + Vec2::new(0.0, title.size().y + 4.0);
        ui.painter().galley(origin, title, palette.ink);
        ui.painter().galley(hint_pos, hint, palette.muted);
        let pill = Rect::from_center_size(
            Pos2::new(rect.right() - 23.0, rect.center().y),
            Vec2::new(36.0, 20.0),
        );
        ui.painter().rect_filled(
            pill,
            10,
            if *value {
                palette.accent
            } else {
                palette.toggle_off
            },
        );
        let x = if *value {
            pill.right() - 10.0
        } else {
            pill.left() + 10.0
        };
        ui.painter()
            .circle_filled(Pos2::new(x, pill.center().y), 7.0, palette.toggle_knob);
    }
    setting.reveal(ui, rect, palette);
    hairline(ui, palette);
    response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .changed()
}

pub fn segmented_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    palette: Palette,
    setting: Setting,
    items: &[(&str, T)],
    value: &mut T,
) {
    let spacing = ui.spacing().item_spacing.x;
    let pad_x = ui.spacing().button_padding.x;
    let font = FontId::proportional(13.0);
    let widths: Vec<f32> = items
        .iter()
        .map(|(label, _)| {
            ui.painter()
                .layout_no_wrap((*label).to_owned(), font.clone(), palette.ink)
                .size()
                .x
                + pad_x * 2.0
        })
        .collect();
    let total_width = widths.iter().sum::<f32>() + spacing * widths.len().saturating_sub(1) as f32;
    let control_height = ui.spacing().interact_size.y;
    setting_row(ui, palette, setting, total_width, control_height, |ui| {
        ui.horizontal_wrapped(|ui| {
            for (label, item) in items {
                ui.selectable_value(value, *item, *label);
            }
        });
    });
}

pub fn number_row<Num: egui::emath::Numeric>(
    ui: &mut Ui,
    palette: Palette,
    setting: Setting,
    value: &mut Num,
    range: std::ops::RangeInclusive<Num>,
) -> egui::Response {
    const BOX_WIDTH: f32 = 72.0;
    let box_height = ui.spacing().interact_size.y;
    setting_row(ui, palette, setting, BOX_WIDTH, box_height, |ui| {
        ui.add_sized(
            Vec2::new(BOX_WIDTH, box_height),
            egui::DragValue::new(value)
                .range(range)
                .clamp_existing_to_range(false)
                .speed(1.0),
        )
    })
}

#[derive(Clone, Copy)]
pub enum PathStatus {
    Present,
    Missing,
    Unset,
    Optional,
}

pub fn path_status(text: &str, configured: Option<&PathBuf>) -> PathStatus {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return PathStatus::Unset;
    }
    let expanded = kotoha_config::expand_tilde(trimmed);
    let configured_exists = configured
        .map(kotoha_config::expand_tilde)
        .is_some_and(|path| path.is_file());
    if configured_exists || expanded.is_file() {
        PathStatus::Present
    } else {
        PathStatus::Missing
    }
}

pub fn path_row(
    ui: &mut Ui,
    palette: Palette,
    setting: Setting,
    text: &mut String,
    status: PathStatus,
) {
    let (status_label, status_color) = match status {
        PathStatus::Present => ("検出済", palette.ok),
        PathStatus::Missing => ("未検出", palette.warn),
        PathStatus::Unset => ("未設定", palette.muted),
        PathStatus::Optional => ("任意", palette.muted),
    };
    let width = ui.available_width().max(1.0);
    let pad_x = 5.0;
    let pad_y = 7.0;
    let badge = ui.painter().layout_no_wrap(
        status_label.to_owned(),
        FontId::proportional(11.0),
        status_color,
    );
    let text_width = (width - badge.size().x - 12.0 - pad_x * 2.0).max(1.0);
    let (title, hint, text_height) = layout_setting_labels(ui, palette, setting, text_width);
    let origin = ui.available_rect_before_wrap().min;
    let title_pos = Pos2::new(origin.x + pad_x, origin.y + pad_y);
    let hint_pos = title_pos + Vec2::new(0.0, title.size().y + 4.0);
    let badge_pos = Pos2::new(
        origin.x + width - pad_x - badge.size().x,
        title_pos.y + (title.size().y - badge.size().y) * 0.5,
    );
    ui.painter().galley(title_pos, title, palette.ink);
    if !setting.hint.is_empty() {
        ui.painter().galley(hint_pos, hint, palette.muted);
    }
    ui.painter().galley(badge_pos, badge, status_color);

    let edit_height = ui.spacing().interact_size.y;
    let edit_top = origin.y + pad_y + text_height + 6.0;
    let edit_rect = Rect::from_min_size(
        Pos2::new(origin.x + pad_x, edit_top),
        Vec2::new((width - pad_x * 2.0).max(1.0), edit_height),
    );
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(edit_rect)
            .layout(Layout::left_to_right(Align::Center)),
    );
    child.set_clip_rect(ui.clip_rect());
    child.add(
        TextEdit::singleline(text)
            .id(egui::Id::new(setting.title))
            .font(TextStyle::Monospace)
            .desired_width(edit_rect.width()),
    );
    let row_rect = Rect::from_min_max(
        origin,
        Pos2::new(origin.x + width, edit_top + edit_height + pad_y),
    );
    ui.advance_cursor_after_rect(row_rect);
    setting.reveal(ui, row_rect, palette);
    hairline(ui, palette);
}

pub fn quick_pick_row(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    paths: &[PathBuf],
    limit: usize,
    text: &mut String,
) -> bool {
    if paths.is_empty() {
        return false;
    }
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(title).size(11.0).color(palette.muted));
        for path in paths.iter().take(limit) {
            let label = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string());
            if ui.button(label).clicked() {
                *text = path.display().to_string();
                changed = true;
            }
        }
    });
    ui.add_space(4.0);
    hairline(ui, palette);
    changed
}

pub fn metric_row(ui: &mut Ui, palette: Palette, label: &str, value: &str) {
    ui.horizontal_top(|ui| {
        ui.add_sized(
            Vec2::new(128.0, 20.0),
            egui::Label::new(RichText::new(label).size(11.5).color(palette.muted)),
        );
        ui.add(
            egui::Label::new(
                RichText::new(if value.is_empty() { "—" } else { value }).color(palette.ink),
            )
            .wrap(),
        );
    });
}

pub fn segment_chip(ui: &mut Ui, palette: Palette, reading: &str, surface: &str) {
    Frame::default()
        .fill(palette.inset)
        .stroke(Stroke::new(1.0_f32, palette.hairline))
        .corner_radius(CornerRadius::same(3))
        .inner_margin(Margin::symmetric(9, 6))
        .show(ui, |ui| {
            let inner = ui.vertical(|ui| {
                let preview = truncate_preview(surface, 36);
                ui.label(RichText::new(preview).size(15.0).color(palette.ink));
                ui.label(
                    RichText::new(reading)
                        .size(10.5)
                        .monospace()
                        .color(palette.muted),
                );
            });
            let rect = inner.response.rect;
            let y = rect.bottom() + 2.0;
            ui.painter().line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                Stroke::new(1.0_f32, palette.accent),
            );
            ui.allocate_space(Vec2::new(0.0, 3.0));
        });
}

pub fn truncate_preview(text: &str, max_chars: usize) -> String {
    let single_line = text.replace('\n', " ");
    let mut chars = single_line.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}…")
    } else {
        taken
    }
}

pub fn danger_button(ui: &mut Ui, palette: Palette, label: &str) -> egui::Response {
    ui.add(
        egui::Button::new(RichText::new(label).color(palette.danger).size(12.0))
            .fill(palette.danger_bg)
            .stroke(Stroke::new(1.0_f32, palette.danger_border)),
    )
}
