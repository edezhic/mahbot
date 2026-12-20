//! Build script: platform steps Cargo leaves out — Windows' icon and structured-exception shim,
//! and macOS' application identity; other targets return early.
//!
//! The icon is the *file's* own, read by Explorer and the Start menu, not the program.
//! A missing resource compiler only warns and ships the generic icon.
//!
//! The shim is C: Rust cannot catch a structured exception and a foreign fault kills the process,
//! so a compile failure fails the build.
//!
//! The macOS plist is embedded in the binary (`__TEXT,__info_plist`) because the single-file
//! release has no `.app` bundle: it gives MahBot its own bundle identifier and privacy-usage
//! strings, so TCC grants belong to MahBot rather than its launcher.

/// The artwork's path.
const ICON_ICO: &str = "assets/mb-icon.ico";

/// The shim's path.
const SEH_C: &str = "src/tools/computer/windows/seh.c";

/// The macOS application identity embedded in the binary.
const MACOS_INFO_PLIST: &str = "assets/MahBot-Info.plist";

fn main() {
    // Read from the package, not generated.
    println!("cargo::rerun-if-changed={ICON_ICO}");

    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("windows") => {
            if let Err(reason) = embed_icon() {
                println!(
                    "cargo::warning=MahBot's icon is missing from this Windows build: {reason}"
                );
            }
            compile_seh();
        }
        Ok("macos") => embed_macos_identity(),
        _ => {}
    }
}

/// Embeds [`MACOS_INFO_PLIST`] in the `mahbot` binary's `__TEXT,__info_plist` section.
fn embed_macos_identity() {
    println!("cargo::rerun-if-changed={MACOS_INFO_PLIST}");
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by Cargo");
    let plist = std::path::Path::new(&manifest).join(MACOS_INFO_PLIST);
    assert!(
        plist.is_file(),
        "MahBot's macOS identity plist is missing: {}",
        plist.display()
    );
    for arg in ["-sectcreate", "__TEXT", "__info_plist"] {
        println!("cargo::rustc-link-arg-bin=mahbot={arg}");
    }
    println!("cargo::rustc-link-arg-bin=mahbot={}", plist.display());
}

/// Embeds [`ICON_ICO`] as the executable's icon.
fn embed_icon() -> Result<(), String> {
    // Prefer this host's `rc.exe`: `winresource`'s SDK registry lookup misses it on ARM64.
    if std::env::var_os("RC_PATH").is_none()
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && let Some(rc) = rc_on_path()
    {
        // SAFETY: nothing else runs before `winresource` reads it.
        unsafe { std::env::set_var("RC_PATH", rc) };
    }

    let mut resource = winresource::WindowsResource::new();
    // The name Windows shows in properties and dialogs.
    resource.set("ProductName", "MahBot");
    resource.set("FileDescription", "MahBot");
    // Absolute: `rc` runs elsewhere and may not search its include path.
    let manifest = std::env::var("CARGO_MANIFEST_DIR")
        .map_err(|_| "CARGO_MANIFEST_DIR is not set".to_string())?;
    resource.set_icon(
        &std::path::Path::new(&manifest)
            .join(ICON_ICO)
            .to_string_lossy(),
    );
    resource.compile().map_err(|e| e.to_string())
}

/// Compiles [`SEH_C`]. No fallback: a foreign fault kills the process, so a compile failure fails
/// the build.
fn compile_seh() {
    println!("cargo::rerun-if-changed={SEH_C}");
    let mut build = cc::Build::new();
    build.file(SEH_C);
    // `__try`/`__except` is an MS extension: zig cc needs the flag, mingw-w64's GCC has none, and
    // such toolchains add UBSan at debug's low optimisation, needing a runtime the link lacks.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu") {
        build
            .flag("-fms-extensions")
            .flag("-fno-sanitize=undefined");
    }
    build.compile("mahbot_seh");
}

/// `rc.exe` from this host's `PATH`.
#[cfg(windows)]
fn rc_on_path() -> Option<std::path::PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?).find_map(|dir| {
        let rc = dir.join("rc.exe");
        rc.is_file().then_some(rc)
    })
}

/// Only a Windows host runs `rc.exe`.
#[cfg(not(windows))]
fn rc_on_path() -> Option<std::path::PathBuf> {
    None
}
