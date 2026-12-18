//! Runs Native Tensa Studio directly on the machine's native backend.

#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use clap::Parser;
#[cfg(target_os = "linux")]
use nsh_platform_linux as platform;
#[cfg(target_os = "macos")]
use nsh_platform_macos as platform;
#[cfg(target_os = "windows")]
use nsh_platform_windows as platform;
use tensa_studio_native::store::{DEFAULT_SERVER, Launch};

/// What `main` was started with.
#[derive(Debug, Parser)]
#[command(
    name = "tensa-studio",
    version,
    about = "Native Tensa Studio: the tensa serve desktop client"
)]
struct Args {
    /// The `tensa serve` base URL.
    #[arg(long, env = "TENSA_SERVER_URL", default_value = DEFAULT_SERVER)]
    server: String,

    /// The key sent as `Authorization: Bearer`, when the server wants one.
    #[arg(
        long,
        env = "TENSA_API_KEY",
        default_value = "",
        hide_env_values = true
    )]
    api_key: String,

    /// The window's width, in points.
    #[arg(long, default_value_t = 1280)]
    width: i32,

    /// The window's height, in points.
    #[arg(long, default_value_t = 820)]
    height: i32,
}

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
fn main() -> impl std::process::Termination {
    env_logger::init();
    let args = Args::parse();
    let _ = tensa_studio_native::store::set_launch(Launch {
        server: args.server,
        api_key: args.api_key,
    });
    let tokens = nsh_base::tokens_of(Some(include_str!("../theme.json"))).unwrap_or_else(|error| {
        log::warn!("theme.json: {error}; using the default theme");
        nsh_base::Theme::default().into_tokens()
    });
    platform::run_app(
        platform::AppSource::Rust(
            platform::Root::of::<tensa_studio_native::App>()
                .tokens(tokens)
                .app_id("dev.tensa.studio.native"),
        ),
        platform::AppOptions {
            title: "Tensa Studio".to_owned(),
            app_id: "dev.tensa.studio.native".to_owned(),
            size: (args.width, args.height),
            ..Default::default()
        },
    )
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
compile_error!("Run this binary on macOS, Windows or Linux.");
