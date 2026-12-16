#!/bin/bash
set -euo pipefail
with_neural=false
case "${1:---no-neural}" in
    --no-neural) set -- --no-default-features ;;
    --with-neural) with_neural=true; set -- ;;
    --help) echo 'Usage: build-macos.sh [--no-neural|--with-neural]'; exit ;;
    *) echo 'Expected --no-neural or --with-neural' >&2; exit 1 ;;
esac
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
dist="$root/dist"
mkdir -p "$dist"
stage=$(mktemp -d "$dist/.kotoha-macos.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Kotoha.app"
contents="$app/Contents"
frameworks="$contents/Frameworks"
mkdir -p "$contents"/{MacOS,Resources,Helpers,Frameworks}

cargo build --release --locked --target-dir "$root/target" -p kotoha-ffi -p kotoha-cli -p kotoha-settings "$@"
release="$root/target/release"
install -m644 frontends/macos/Info.plist "$contents/Info.plist"
install -m755 "$release/libkotoha_ffi.dylib" "$frameworks/"
install_name_tool -id @rpath/libkotoha_ffi.dylib "$frameworks/libkotoha_ffi.dylib"
swiftc -swift-version 5 -O -module-name KotohaIME -I frontends/macos/Sources/CKotoha \
    -L "$frameworks" -lkotoha_ffi -framework Cocoa -framework Carbon -framework InputMethodKit \
    -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
    frontends/macos/Sources/KotohaIME/main.swift -o "$contents/MacOS/KotohaIME"
for tool in kotoha-cli kotoha-settings; do install -m755 "$release/$tool" "$contents/Helpers/$tool"; done

if "$with_neural"; then
    llama_dir=${LLAMA_LIB_DIR:-}
    if [[ -z $llama_dir ]]; then
        for candidate in /opt/homebrew/lib /usr/local/lib; do
            if compgen -G "$candidate/libllama*.dylib" >/dev/null; then
                llama_dir=$candidate
                break
            fi
        done
    fi
    [[ -n $llama_dir && -d $llama_dir ]] || { echo 'Set LLAMA_LIB_DIR for --with-neural' >&2; exit 1; }
    shopt -s nullglob
    for dylib in "$llama_dir"/libllama*.dylib "$llama_dir"/libggml*.dylib; do
        cp -a "$dylib" "$frameworks/"
    done
    shopt -u nullglob
    rewrite_dylib_deps() {
        local target=$1
        while IFS= read -r dep; do
            case "$dep" in
                /System/*|/usr/lib/*|@rpath/*|@loader_path/*|@executable_path/*|"") continue ;;
            esac
            local base=${dep##*/}
            if [[ -e $frameworks/$base ]]; then
                install_name_tool -change "$dep" "@rpath/$base" "$target"
            fi
        done < <(otool -L "$target" | tail -n +2 | awk '{print $1}')
    }
    for dylib in "$frameworks"/*.dylib; do
        [[ -L $dylib ]] && continue
        install_name_tool -id "@rpath/${dylib##*/}" "$dylib"
        install_name_tool -add_rpath @loader_path "$dylib" 2>/dev/null || true
        rewrite_dylib_deps "$dylib"
    done
    for helper in "$contents/Helpers/"*; do
        install_name_tool -add_rpath @executable_path/../Frameworks "$helper" 2>/dev/null || true
        rewrite_dylib_deps "$helper"
    done
fi

install -m644 packaging/config.json.example "$contents/Resources/"
if [[ -f data/mozc.kdict ]]; then install -m644 data/mozc.kdict "$contents/Resources/"; fi
for model in data/models/kotoha-*.gguf data/kotoha-*.gguf; do
    [[ -f $model ]] || continue
    install -m644 "$model" "$contents/Resources/"
done
for binary in "$frameworks"/*.dylib "$contents/Helpers/"*; do
    [[ -L $binary ]] && continue
    codesign --force --sign - "$binary"
done
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
otool -L "$contents/MacOS/KotohaIME" | grep -F '@rpath/libkotoha_ffi.dylib'

pkgroot="$stage/pkgroot"
mkdir -p "$pkgroot/Library/Input Methods" "$pkgroot/usr/local/bin" "$stage/dmg"
ditto "$app" "$pkgroot/Library/Input Methods/Kotoha.app"
if [[ -f $contents/Resources/mozc.kdict ]]; then
    mkdir -p "$pkgroot/Library/Application Support/kotoha"
    ln -s '/Library/Input Methods/Kotoha.app/Contents/Resources/mozc.kdict' \
        "$pkgroot/Library/Application Support/kotoha/mozc.kdict"
fi
for model in "$contents"/Resources/*.gguf; do
    [[ -f $model ]] || continue
    mkdir -p "$pkgroot/Library/Application Support/kotoha"
    ln -s "/Library/Input Methods/Kotoha.app/Contents/Resources/${model##*/}" "$pkgroot/Library/Application Support/kotoha/${model##*/}"
done
for tool in kotoha-cli kotoha-settings; do
    ln -s "/Library/Input Methods/Kotoha.app/Contents/Helpers/$tool" "$pkgroot/usr/local/bin/$tool"
done
pkgbuild --analyze --root "$pkgroot" "$stage/components.plist"
/usr/libexec/PlistBuddy -c 'Set :0:BundleIsRelocatable false' "$stage/components.plist"
pkgbuild --root "$pkgroot" --install-location / --component-plist "$stage/components.plist" \
    --identifier site.kotoha.inputmethod.Kotoha.pkg --version 0.1.0 "$stage/Kotoha-macOS.pkg"
ditto "$app" "$stage/dmg/Kotoha.app"
install -m755 packaging/macos/{install,uninstall}.sh "$stage/dmg/"
hdiutil create -srcfolder "$stage/dmg" -volname Kotoha -format UDZO "$stage/Kotoha-macOS.dmg"
if [[ -e $dist/Kotoha.app ]]; then mv "$dist/Kotoha.app" "$stage/previous.app"; fi
mv "$app" "$stage/Kotoha-macOS.pkg" "$stage/Kotoha-macOS.dmg" "$dist/"
