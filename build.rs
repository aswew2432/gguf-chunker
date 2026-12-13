use std::{env, path::PathBuf, process::Command};
fn run(program: &str, args: &[String]) {
    let status = Command::new(program)
        .args(args)
        .status()
        .unwrap_or_else(|error| {
            panic!("failed to launch {program}: {error} (install CMake and a C++ compiler)")
        });
    assert!(status.success(), "{program} failed with status {status}");
}
fn main() {
    println!("cargo:rerun-if-changed=CMakeLists.txt");
    println!("cargo:rerun-if-changed=native/bridge.cpp");
    println!("cargo:rerun-if-changed=vendor/llama.cpp/include/llama.h");
    let source = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let build = PathBuf::from(env::var("OUT_DIR").unwrap()).join("cmake");
    let generator = if cfg!(windows) {
        "Visual Studio 17 2022"
    } else {
        "Unix Makefiles"
    };
    run(
        "cmake",
        &[
            "-S".into(),
            source.display().to_string(),
            "-B".into(),
            build.display().to_string(),
            "-G".into(),
            generator.into(),
            "-DCMAKE_BUILD_TYPE=Release".into(),
        ],
    );
    run(
        "cmake",
        &[
            "--build".into(),
            build.display().to_string(),
            "--config".into(),
            "Release".into(),
            "--target".into(),
            "gguf_chunker_bridge".into(),
            "--parallel".into(),
            "2".into(),
        ],
    );
    let lib = build.join("lib");
    let lib = if cfg!(windows) {
        lib.join("Release")
    } else {
        lib
    };
    println!("cargo:rustc-link-search=native={}", lib.display());
    for name in [
        "gguf_chunker_bridge",
        "llama",
        "ggml",
        "ggml-cpu",
        "ggml-base",
    ] {
        println!("cargo:rustc-link-lib=static={name}");
    }
    if cfg!(windows) {
        println!("cargo:rustc-link-lib=advapi32");
    }
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=m");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=pthread");
    }
}
