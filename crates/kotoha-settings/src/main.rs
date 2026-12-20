#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod ui;

use eframe::egui;
use kotoha_settings::{CliOptions, check_json, usage};

#[cfg(windows)]
unsafe extern "system" {
    fn AttachConsole(dw_process_id: u32) -> i32;
}

#[cfg(windows)]
fn attach_parent_console() {
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(windows))]
fn attach_parent_console() {}

fn main() -> eframe::Result<()> {
    let options = match CliOptions::parse(std::env::args()) {
        Ok(options) => options,
        Err(error) => {
            attach_parent_console();
            eprintln!("{error}\n\n{}", usage());
            std::process::exit(2);
        }
    };
    if options.help {
        attach_parent_console();
        println!("{}", usage());
        return Ok(());
    }
    if options.check {
        attach_parent_console();
        println!("{}", check_json(options.config.clone()));
        return Ok(());
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_app_id("kotoha-settings")
            .with_title("こと葉 設定")
            .with_inner_size([980.0, 700.0])
            .with_min_inner_size([680.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native(
        "こと葉 設定",
        native_options,
        Box::new(move |cc| Ok(Box::new(app::SettingsApp::new(cc, options.config.clone())))),
    )
}
