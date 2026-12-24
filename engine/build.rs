use std::env;

fn main() {
    println!("cargo:rerun-if-changed=asm");
    println!("cargo:rerun-if-changed=csrc");

    if env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64") {
        cc::Build::new().file("asm/relax.S").compile("kotoha_asm");
    }
    if env::var_os("CARGO_FEATURE_NEURAL").is_some() {
        cc::Build::new().file("csrc/brain.c").opt_level(3).flag("-ffast-math").warnings(true).compile("kotoha_brain");
        println!("cargo:rustc-link-lib=llama");
        println!("cargo:rustc-link-lib=ggml");
        println!("cargo:rustc-link-lib=ggml-base");
    }
}
