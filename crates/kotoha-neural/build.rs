use std::path::PathBuf;

fn env_paths(key: &str) -> Vec<PathBuf> {
    std::env::var_os(key)
        .map(|value| std::env::split_paths(&value).collect())
        .unwrap_or_default()
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/llama_shim.h");
    println!("cargo:rerun-if-changed=csrc/kotoha_nn.h");
    println!("cargo:rerun-if-changed=csrc/kotoha_nn.cpp");
    println!("cargo:rerun-if-changed=csrc/llama_shim.cpp");
    println!("cargo:rerun-if-env-changed=LLAMA_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_LIB_DIR");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17");

    let include_paths = env_paths("LLAMA_INCLUDE_DIR");
    for path in &include_paths {
        build.include(path);
    }
    if include_paths.is_empty() {
        match target_os.as_str() {
            "macos" => {
                build.include("/opt/homebrew/include");
                build.include("/usr/local/include");
            }
            "windows" => {
                // Windows installations do not have a stable system include root;
                // MSVC/MinGW users provide LLAMA_INCLUDE_DIR or use their toolchain env.
            }
            _ => {
                build.include("/usr/include");
            }
        }
    }

    build
        .file("csrc/llama_shim.cpp")
        .file("csrc/kotoha_nn.cpp")
        .compile("kotoha_llama_shim");

    let lib_paths = env_paths("LLAMA_LIB_DIR");
    for path in &lib_paths {
        println!("cargo:rustc-link-search=native={}", path.display());
    }
    if lib_paths.is_empty() {
        match target_os.as_str() {
            "macos" => {
                println!("cargo:rustc-link-search=native=/opt/homebrew/lib");
                println!("cargo:rustc-link-search=native=/usr/local/lib");
            }
            "windows" => {}
            _ => {
                println!("cargo:rustc-link-search=native=/usr/lib");
                println!("cargo:rustc-link-search=native=/usr/local/lib");
            }
        }
    }

    println!("cargo:rustc-link-lib=llama");
    println!("cargo:rustc-link-lib=ggml");
    println!("cargo:rustc-link-lib=ggml-base");
}
