use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed=asm");
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=../blood/lib.blood");
    println!("cargo:rerun-if-changed=../blood/package.blood");
    println!("cargo:rerun-if-env-changed=BLOOD");

    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        cc::Build::new().file("asm/relax.S").compile("kotoha_asm");
    }
    blood(&root.join("../blood"), &out);
    if env::var_os("CARGO_FEATURE_NEURAL").is_some() {
        cc::Build::new().file("csrc/brain.c").opt_level(3).flag("-ffast-math").warnings(true).compile("kotoha_brain");
        println!("cargo:rustc-link-lib=llama");
        println!("cargo:rustc-link-lib=ggml");
        println!("cargo:rustc-link-lib=ggml-base");
    }
}

/// Builds the romaji package into a static library with a C entry point.
fn blood(package: &std::path::Path, out: &std::path::Path) {
    // The compiler writes a store beside the package, so build a copy.
    let work = out.join("blood");
    std::fs::create_dir_all(&work).unwrap();
    for f in ["lib.blood", "package.blood"] {
        std::fs::copy(package.join(f), work.join(f)).unwrap();
    }
    let home = env::var("HOME").unwrap_or_default();
    let tool = env::var("BLOOD").unwrap_or_else(|_| format!("{home}/.blood/bin/blood"));
    let lib = out.join("libkotoha_kana.a");
    let status = Command::new(&tool)
        .current_dir(&work)
        .args(["build", "kana", "--emit", "staticlib", "-o"])
        .arg(&lib)
        .status()
        .unwrap_or_else(|e| panic!("cannot run the Blood compiler at {tool}: {e}; set BLOOD"));
    assert!(status.success(), "blood build failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=kotoha_kana");
}
