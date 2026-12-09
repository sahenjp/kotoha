mod app;

use eframe::egui;
use kotoha_settings::{CliOptions, check_json, usage};

fn main() -> eframe::Result<()> {
    let options = match CliOptions::parse(std::env::args()) {
        Ok(options) => options,
        Err(error) => {
            eprintln!("{error}\n\n{}", usage());
            std::process::exit(2);
        }
    };
    if options.help {
        println!("{}", usage());
        return Ok(());
    }
    if options.check {
        println!("{}", check_json(options.config.clone()));
        return Ok(());
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("こと葉 設定")
            .with_inner_size([860.0, 600.0])
            .with_min_inner_size([720.0, 480.0]),
        ..Default::default()
    };
    eframe::run_native(
        "こと葉 設定",
        native_options,
        Box::new(move |cc| Ok(Box::new(app::SettingsApp::new(cc, options.config.clone())))),
    )
}
