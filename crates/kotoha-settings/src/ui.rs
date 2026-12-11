use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui::{
    self, Align, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId,
    Frame, Key, Layout, Margin, Pos2, Rect, RichText, Sense, Stroke, TextEdit, TextStyle, Ui, Vec2,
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
    pub scrollbar: Color32,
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
        scrollbar: Color32::from_rgb(0xD4, 0xD2, 0xCC),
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
        scrollbar: Color32::from_rgb(0x3E, 0x3E, 0x45),
    };
}

pub fn apply_theme(ctx: &egui::Context, palette: Palette) {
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

fn keyboard_activated(ui: &Ui, response: &egui::Response) -> bool {
    response.has_focus()
        && ui.input(|input| input.key_pressed(Key::Space) || input.key_pressed(Key::Enter))
}

pub fn nav_button(ui: &mut Ui, palette: Palette, label: &str, active: bool) -> egui::Response {
    let width = 164.0;
    let (rect, mut response) =
        ui.allocate_exact_size(Vec2::new(width, 30.0), Sense::CLICK | Sense::FOCUSABLE);
    if keyboard_activated(ui, &response) {
        response.mark_changed();
    }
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

pub fn group_title(ui: &mut Ui, palette: Palette, text: &str) {
    ui.add_space(10.0);
    ui.label(RichText::new(text).size(12.0).color(palette.muted).strong());
    ui.add_space(4.0);
}

pub fn note(ui: &mut Ui, palette: Palette, text: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(text).size(11.5).color(palette.muted));
}

pub fn hairline(ui: &mut Ui, palette: Palette) {
    let rect = ui.available_rect_before_wrap();
    let y = rect.top() + 2.0;
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(1.0_f32, palette.hairline),
    );
    ui.allocate_space(Vec2::new(1.0, 4.0));
}

pub fn setting_row(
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
            Vec2::new(label_width, 44.0),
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

pub fn toggle_row(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    description: &str,
    value: &mut bool,
) -> bool {
    let mut changed = false;
    setting_row(ui, palette, title, description, 40.0, |ui| {
        changed = toggle(ui, palette, value);
    });
    changed
}

pub fn toggle(ui: &mut Ui, palette: Palette, value: &mut bool) -> bool {
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(40.0, 22.0), Sense::CLICK | Sense::FOCUSABLE);
    let toggled = response.clicked() || keyboard_activated(ui, &response);
    if toggled {
        *value = !*value;
    }
    if ui.is_rect_visible(rect) {
        let fill = if *value {
            palette.accent
        } else {
            palette.inset
        };
        let stroke = if response.has_focus() || *value {
            palette.accent
        } else {
            palette.hairline
        };
        ui.painter().rect_filled(rect, CornerRadius::same(11), fill);
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(11),
            Stroke::new(
                if response.has_focus() { 1.5_f32 } else { 1.0_f32 },
                stroke,
            ),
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
    toggled
}

pub fn segmented_row<T: Copy + PartialEq>(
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
                let (rect, response) = ui.allocate_exact_size(
                    Vec2::new(width, 27.0),
                    Sense::CLICK | Sense::FOCUSABLE,
                );
                if response.clicked() || keyboard_activated(ui, &response) {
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
                    let border = if selected || response.has_focus() {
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
                if response.hovered() {
                    ui.output_mut(|output| output.cursor_icon = egui::CursorIcon::PointingHand);
                }
                if index + 1 != items.len() {
                    ui.add_space(4.0);
                }
            }
        });
    });
}

pub fn number_row<Num: egui::emath::Numeric>(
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
    if configured.is_some_and(|path| path.is_file()) || PathBuf::from(trimmed).is_file() {
        PathStatus::Present
    } else {
        PathStatus::Missing
    }
}

pub struct PathRowOutcome {
    pub changed: bool,
    pub lost_focus: bool,
}

pub fn path_row(
    ui: &mut Ui,
    palette: Palette,
    title: &str,
    description: &str,
    text: &mut String,
    status: PathStatus,
) -> PathRowOutcome {
    let mut outcome = PathRowOutcome {
        changed: false,
        lost_focus: false,
    };
    setting_row(ui, palette, title, description, 330.0, |ui| {
        ui.vertical(|ui| {
            let response = ui.add(
                TextEdit::singleline(text)
                    .font(TextStyle::Monospace)
                    .desired_width(330.0),
            );
            outcome.changed = response.changed();
            outcome.lost_focus = response.lost_focus();
            let (label, color) = match status {
                PathStatus::Present => ("検出済", palette.ok),
                PathStatus::Missing => ("未検出", palette.warn),
                PathStatus::Unset => ("未設定", palette.muted),
                PathStatus::Optional => ("任意", palette.muted),
            };
            ui.label(RichText::new(label).size(10.5).color(color));
        });
    });
    outcome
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
            egui::Label::new(RichText::new(if value.is_empty() { "—" } else { value }).color(palette.ink))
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
            ui.vertical(|ui| {
                let preview = truncate_preview(surface, 36);
                ui.label(RichText::new(preview).size(15.0).color(palette.ink));
                ui.label(
                    RichText::new(reading)
                        .size(10.5)
                        .monospace()
                        .color(palette.muted),
                );
                let width = surface
                    .chars()
                    .take(36)
                    .count()
                    .max(reading.chars().count()) as f32
                    * 13.0;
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
