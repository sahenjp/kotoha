fn main() {
    // Cargo does not set a SONAME on cdylib output. Without one the linker
    // records the absolute path of the build directory in the DT_NEEDED entry
    // of every consumer, so an installed frontend would keep depending on
    // target/release. Naming the library makes the installed addon resolve it
    // through its RUNPATH like any other shared library.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libkotoha_ffi.so");
    }
}
