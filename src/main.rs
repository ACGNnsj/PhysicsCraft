#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![allow(dead_code)]

mod app;
mod calculix;
mod cli;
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
mod mesh_quality;
mod model;
mod render;
mod results;
mod sif;
mod theme;
mod toolchain;
mod topology;
mod vtu_export;

use eframe::egui;

#[cfg(target_os = "windows")]
fn attach_parent_console() {
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    #[link(name = "kernel32")]
    extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    // Best-effort attach to parent cmd/PowerShell when running headless CLI in release builds.
    // Fails harmlessly when stdout/stderr are already redirected or no parent console exists.
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(target_os = "windows"))]
fn attach_parent_console() {}

fn main() -> eframe::Result {
    let raw_args: Vec<String> = match std::env::args_os()
        .skip(1)
        .map(std::ffi::OsString::into_string)
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(v) => v,
        Err(_) => {
            attach_parent_console();
            eprintln!("参数错误: 命令行参数包含非 UTF-8 字节，已中止执行以避免路径写偏。");
            std::process::exit(cli::EXIT_USAGE_ERROR);
        }
    };
    let cmd = match cli::parse_cli_args(raw_args) {
        Ok(c) => c,
        Err(e) => {
            attach_parent_console();
            eprintln!("参数错误: {e}\n\n使用 `physiccraft --help` 查看完整用法。");
            std::process::exit(cli::EXIT_USAGE_ERROR);
        }
    };

    let opts = match cmd {
        cli::CliCommand::Gui(opts) => opts,
        headless => {
            attach_parent_console();
            let code = cli::run_headless(headless);
            std::process::exit(code);
        }
    };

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
