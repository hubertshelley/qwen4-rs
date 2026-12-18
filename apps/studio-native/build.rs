//! Embeds an `Info.plist` in the macOS executable, so `CoreAudio` may ask for
//! the microphone (`NSMicrophoneUsageDescription`): a bare binary without it
//! is killed by the system the moment it opens an input stream. `nsh package`
//! writes the key for a packaged `.app` itself; this covers `cargo run`.

use std::{env, path::Path};

fn main() {
    println!("cargo:rerun-if-changed=Info.macos.plist");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let manifest = env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let plist = Path::new(&manifest).join("Info.macos.plist");
    if plist.is_file() {
        println!(
            "cargo:rustc-link-arg=-Wl,-sectcreate,__TEXT,__info_plist,{}",
            plist.display()
        );
    }
}
