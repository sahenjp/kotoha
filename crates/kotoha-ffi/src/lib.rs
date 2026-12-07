pub fn crate_name() -> &'static str {
    "kotoha-ffi"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_name_smoke_test() {
        assert_eq!(crate_name(), "kotoha-ffi");
    }
}
