#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![allow(dead_code)]

mod app;
mod calculix;
mod gmsh;
mod openfoam;
mod expr;
mod external;
#[cfg(test)]
mod external_e2e_tests;
mod fem;
mod fonts;
mod geometry;
mod math_render;
mod mesh;
mod amr;
mod mesh_import;
mod model;
mod render;
mod results;
mod sif;
mod theme;
mod vtu_export;

use app::StartupOptions;
use eframe::egui;
use std::path::PathBuf;

fn print_usage() {
    println!(
        "多物理场仿真工作台 MVP\n\n用法:\n  physiccraft [--open <project.json>] [--screenshot <file.png>]\n\n选项:\n  --open <path>        启动时打开指定 JSON 工程文件\n  --screenshot <path>  在后台无焦点窗口渲染约 120 帧，保存窗口截图后退出\n  -h, --help           显示本帮助"
    );
}

fn parse_args() -> StartupOptions {
    let mut opts = StartupOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--screenshot" {
            match args.next() {
                Some(p) => opts.screenshot = Some(PathBuf::from(p)),
                None => {
                    eprintln!("错误: --screenshot 需要一个输出 PNG 路径");
                    std::process::exit(2);
                }
            }
        } else if let Some(p) = arg.strip_prefix("--screenshot=") {
            opts.screenshot = Some(PathBuf::from(p));
        } else if arg == "--open" {
            match args.next() {
                Some(p) => opts.open_project = Some(PathBuf::from(p)),
                None => {
                    eprintln!("错误: --open 需要一个工程 JSON 路径");
                    std::process::exit(2);
                }
            }
        } else if let Some(p) = arg.strip_prefix("--open=") {
            opts.open_project = Some(PathBuf::from(p));
        } else if arg == "--help" || arg == "-h" {
            print_usage();
            std::process::exit(0);
        } else {
            eprintln!("忽略未知参数: {arg}");
        }
    }
    opts
}

fn main() -> eframe::Result {
    let opts = parse_args();
    let screenshot_mode = opts.screenshot.is_some();

    let mut viewport = egui::ViewportBuilder::default()
        .with_title("多物理场仿真工作台 MVP")
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([1120.0, 700.0])
        .with_app_id("physiccraft.workbench");
    if screenshot_mode {
        // Never steal focus while capturing; on Windows also stay behind other windows.
        viewport = viewport.with_active(false);
        #[cfg(target_os = "windows")]
        {
            viewport = viewport.with_window_level(egui::WindowLevel::AlwaysOnBottom);
        }
        #[cfg(target_os = "macos")]
        {
            viewport = viewport.with_activate_ignoring_other_apps(false);
        }
    }

    let native_options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        centered: true,
        ..Default::default()
    };

    let app_opts = opts.clone();
    eframe::run_native(
        "多物理场仿真工作台 MVP",
        native_options,
        Box::new(move |cc| Ok(Box::new(app::WorkbenchApp::new(cc, app_opts)))),
    )
}
