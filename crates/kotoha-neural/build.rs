fn main() {
    println!("cargo:rerun-if-changed=csrc/llama_shim.h");
    println!("cargo:rerun-if-changed=csrc/llama_shim.cpp");

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("/usr/include")
        .file("csrc/llama_shim.cpp")
        .compile("kotoha_llama_shim");

    println!("cargo:rustc-link-lib=llama");
    println!("cargo:rustc-link-lib=ggml");
    println!("cargo:rustc-link-lib=ggml-base");
}
