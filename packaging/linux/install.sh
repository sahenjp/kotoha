#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: install.sh [--prefix PATH] [--no-neural] [--dict PATH] [--skip-build]
                  [--model PATH] [--no-model] [--lite] [--no-gpu]
                  [--arch-pkg] [--dry-run] [--help]
Install Kotoha for Fcitx5. Source builds default to /usr/local. On Arch a
local package is preferred (/usr). --no-neural selects a source build.
--skip-build reuses target/release and target/fcitx5-install.
--lite or --no-gpu selects kotoha-ultra-90m-v1-Q4_K_M.gguf instead of kotoha-ultra-90m-v1-Q8_0.gguf
for automatic downloads only.
Run as your desktop user. sudo is used for system files when needed.
HELP
}
fail() { echo "install: $*" >&2; exit 1; }
root=$(cd "$(dirname "$0")/../.." && pwd)
prefix=/usr/local
explicit=false arch=false dry=false skip=false no_neural=false no_model=false
dict=
model=
release_model=kotoha-ultra-90m-v1-Q8_0.gguf
while (($#)); do
    case $1 in
        --help) usage; exit ;;
        --prefix|--dict|--model)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a path"
            if [[ $1 == --dict ]]; then dict=$(realpath -m -- "$2"); elif [[ $1 == --model ]]; then model=$(realpath -m -- "$2"); else prefix=$2; explicit=true; fi
            shift ;;
        --no-neural) no_neural=true ;;
        --no-model) no_model=true ;;
        --lite|--no-gpu) release_model=kotoha-ultra-90m-v1-Q4_K_M.gguf ;;
        --skip-build) skip=true ;;
        --arch-pkg) arch=true ;;
        --dry-run) dry=true ;;
        *) fail "unknown argument: $1" ;;
    esac
    shift
done
[[ $prefix == /* ]] || fail '--prefix must be absolute'
[[ -z $dict || -f $dict ]] || fail "dictionary does not exist: $dict"
{ ! "$no_model" || [[ -z $model ]]; } || fail '--no-model cannot be combined with --model'
run() {
    if "$dry"; then printf ' %q' "$@"; printf '\n'; else "$@"; fi
}
need() { command -v "$1" >/dev/null || fail "missing tool: $1"; }
shopt -s nullglob
packages=("$root"/data/packages/kotoha-ime-[0-9]*-"$(uname -m)".pkg.tar.zst)
if ! "$explicit" && ! "$no_neural" && (("${#packages[@]}")) && command -v pacman >/dev/null; then arch=true; fi
if "$arch"; then
    ! "$no_neural" || fail 'the Arch package enables neural support'
    { ! "$explicit" || [[ $prefix == /usr ]]; } || fail 'the Arch package installs to /usr'
    prefix=/usr
fi
sudo_cmd=()
ancestor=$prefix
while [[ ! -d $ancestor ]]; do ancestor=$(dirname "$ancestor"); done
if ((EUID != 0)) && { "$arch" || [[ ! -w $ancestor ]]; }; then sudo_cmd=(sudo); fi
target="$root/target"
release="$target/release"
build="$target/fcitx5-install"
if "$arch"; then
    need pacman
    if (("${#packages[@]}")); then
        package=$(printf '%s\n' "${packages[@]}" | sort -V | tail -1)
        if command -v git >/dev/null && head_ts=$(git -C "$root" log -1 --format=%ct HEAD 2>/dev/null); then
            pkg_ts=$(stat -c %Y -- "$package" 2>/dev/null || echo 0)
            if [[ $head_ts =~ ^[0-9]+$ && $pkg_ts =~ ^[0-9]+$ ]] && ((pkg_ts < head_ts)); then
                echo "Warning: local package $package is older than HEAD; rebuild it or pass --prefix /usr/local to build from source." >&2
            fi
        fi
        run "${sudo_cmd[@]}" pacman -U "$package"
    else
        ! "$skip" || fail 'no prebuilt Arch package'
        (cd "$root/packaging/arch" && run makepkg -si)
    fi
    cli=/usr/bin/kotoha-cli
else
    cli="$release/kotoha-cli"
    if ! "$skip"; then
        for tool in cargo cmake pkg-config; do need "$tool"; done
        pkg-config --exists Fcitx5Core || fail 'install Fcitx5Core development headers'
        fcitx_prefix=$(pkg-config --variable=prefix Fcitx5Core)
        libdir=$(pkg-config --variable=libdir Fcitx5Core)
        features=()
        if "$no_neural"; then features+=(--no-default-features); fi
        run cargo build --manifest-path "$root/Cargo.toml" --target-dir "$target" --release --locked \
            -p kotoha-ffi -p kotoha-cli -p kotoha-settings "${features[@]}"
        run cmake -S "$root/frontends/fcitx5" -B "$build" -DCMAKE_BUILD_TYPE=Release \
            -DBUILD_TESTING=OFF "-DCMAKE_INSTALL_PREFIX=$prefix" "-DCMAKE_INSTALL_LIBDIR=${libdir#"$fcitx_prefix"/}" \
            "-DKOTOHA_FFI_LIB_DIR=$release"
        run cmake --build "$build"
    elif ! "$dry"; then
        for exe in kotoha-cli kotoha-settings; do
            [[ -x $release/$exe ]] || fail "--skip-build requires $release/$exe"
        done
        for file in "$release/libkotoha_ffi.so" "$build/cmake_install.cmake" "$build/kotoha.so"; do
            [[ -f $file ]] || fail "--skip-build requires $file"
        done
    fi
fi

scratch=
trap 'if [[ -n $scratch ]]; then rm -rf -- "$scratch"; fi' EXIT
# A packaged dictionary is already installed and owned by pacman.
if [[ -z $dict ]] && "$arch" && { [[ -f /usr/share/kotoha/mozc.kdict ]] || "$dry"; }; then :
else
    if [[ -z $dict && -f $root/data/mozc.kdict ]]; then dict="$root/data/mozc.kdict"; fi
    if [[ -z $dict ]]; then
        if "$dry"; then scratch='<temporary>'; else scratch=$(mktemp -d); fi
        dict="$scratch/mozc.kdict"
        mozc_dir="$root/data/mozc_oss"
        if [[ ! -d $mozc_dir ]]; then
            if "$dry"; then
                run curl -fL --retry 3 -o "$dict" "https://github.com/sahenjp/kotoha/releases/latest/download/mozc.kdict"
            elif command -v curl >/dev/null && curl -fL --retry 3 -o "$dict.part" "https://github.com/sahenjp/kotoha/releases/latest/download/mozc.kdict"; then
                mv "$dict.part" "$dict"
            else
                rm -f "$dict.part"
                for tool in git curl unzip; do need "$tool"; done
                git clone --depth 1 https://github.com/google/mozc.git "$scratch/mozc"
                mozc_dir="$scratch/mozc/src/data/dictionary_oss"
                for rule in boundary segmenter special_pos; do
                    cp "$scratch/mozc/src/data/rules/$rule.def" "$mozc_dir/$rule.def"
                done
            fi
        fi
        if [[ -d $mozc_dir ]] || { ! "$dry" && [[ ! -f $dict ]]; }; then
            extra=()
            if [[ -d $root/data/sudachi ]]; then extra+=(--sudachi-dir "$root/data/sudachi"); fi
            for name in symbols_emoji.tsv mozc_default.tsv; do
                [[ -f $root/data/overlays/$name ]] && extra+=(--overlay "$root/data/overlays/$name")
            done
            run "$cli" compile --mozc-dir "$mozc_dir" "${extra[@]}" --out "$dict"
        fi
    fi
    dest="$prefix/share/kotoha/mozc.kdict"
    if ((EUID != 0)); then dest="${XDG_DATA_HOME:-$HOME/.local/share}/kotoha/mozc.kdict"; fi
    if [[ ! $dict -ef $dest ]]; then run install -Dm644 -- "$dict" "$dest"; fi
fi
models=()
if "$no_model"; then
    :
elif [[ -n $model ]]; then
    if [[ -d $model ]]; then models=("$model"/*.gguf)
    elif [[ -f $model && $model == *.gguf ]]; then models=("$model")
    else fail "model must be a GGUF file or directory: $model"; fi
else
    models=("$root"/data/models/*.gguf "$root"/data/*.gguf)
fi
dest_dir="$prefix/share/kotoha"
if ((EUID != 0)); then dest_dir="${XDG_DATA_HOME:-$HOME/.local/share}/kotoha"; fi
if ((${#models[@]} == 0)) && [[ -z $model ]] && ! "$no_model" && ! "$no_neural" && [[ -z $(find "$dest_dir" -maxdepth 1 -name '*.gguf' -type f -print -quit 2>/dev/null) ]]; then
    model_dest="$dest_dir/$release_model"
    model_url="https://github.com/sahenjp/kotoha/releases/latest/download/$release_model"
    if "$dry"; then
        run curl -fL --retry 3 -o "$model_dest.part" "$model_url"
    elif mkdir -p "$dest_dir" && command -v curl >/dev/null && curl -fL --retry 3 -o "$model_dest.part" "$model_url"; then
        mv "$model_dest.part" "$model_dest"
    else
        rm -f "$model_dest.part"
        echo 'Warning: model download failed; continuing without a model.' >&2
    fi
fi
for model_file in "${models[@]}"; do
    if [[ ! $model_file -ef $dest_dir/${model_file##*/} ]]; then
        run install -Dm644 -- "$model_file" "$dest_dir/${model_file##*/}"
    fi
done
if ! "$arch"; then
    run "${sudo_cmd[@]}" cmake --install "$build" --prefix "$prefix"
    for exe in kotoha-cli kotoha-settings; do
        run "${sudo_cmd[@]}" install -Dm755 "$release/$exe" "$prefix/bin/$exe"
    done
    run "${sudo_cmd[@]}" install -Dm644 "$root/packaging/kotoha-settings.desktop" "$prefix/share/applications/kotoha-settings.desktop"
fi
config="${XDG_CONFIG_HOME:-$HOME/.config}/kotoha/config.json"
if [[ ! -e $config ]]; then run install -Dm644 "$root/packaging/config.json.example" "$config"; fi
legacy_overrides=()
local_addon_conf="${XDG_DATA_HOME:-$HOME/.local/share}/fcitx5/addon/kotoha.conf"
[[ -e $local_addon_conf ]] && legacy_overrides+=("$local_addon_conf")
[[ -e $HOME/.local/lib/kotoha ]] && legacy_overrides+=("$HOME/.local/lib/kotoha")
if ((${#legacy_overrides[@]})); then
    echo 'Warning: legacy user-level override(s) may shadow the installed Kotoha addon:' >&2
    for override in "${legacy_overrides[@]}"; do echo "  $override" >&2; done
    echo "Remove them so Fcitx5 loads $prefix's kotoha.so." >&2
fi
if pgrep -u "$EUID" -x fcitx5 >/dev/null; then run fcitx5 -rd; fi
