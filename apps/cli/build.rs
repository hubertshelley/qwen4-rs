//! Detects whether the built React UI (`apps/web/dist/index.html`) is present at compile time so
//! `qwen4` can embed it into the single binary without breaking clean-checkout Cargo builds.
// Cargo build scripts are synchronous compile-time programs with no async runtime.
#![allow(clippy::disallowed_methods)]

use std::{fs, path::Path};

fn main() {
    println!("cargo::rustc-check-cfg=cfg(qwen4_embedded_web)");
    println!("cargo::rustc-check-cfg=cfg(qwen4_embedded_web_local)");

    let local_dist = Path::new("web-dist");
    println!("cargo::rerun-if-changed=web-dist");
    if local_dist.join("index.html").is_file() {
        watch_tree(local_dist);
        println!("cargo::rustc-cfg=qwen4_embedded_web_local");
        return;
    }

    let dist_dir = Path::new("../studio/dist");
    println!("cargo::rerun-if-changed=../studio/dist");
    println!("cargo::rerun-if-changed=../studio/dist/index.html");
    if dist_dir.is_dir() {
        watch_tree(dist_dir);
    }
    if dist_dir.join("index.html").is_file() {
        println!("cargo::rustc-cfg=qwen4_embedded_web");
    }
}

fn watch_tree(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        println!("cargo::rerun-if-changed={}", path.display());
        if path.is_dir() {
            watch_tree(&path);
        }
    }
}
