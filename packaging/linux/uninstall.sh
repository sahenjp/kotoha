#!/usr/bin/env bash
set -euo pipefail
prefix=/usr/local
explicit=false dry=false purge=false
while (($#)); do
    case $1 in
        --help) echo 'Usage: uninstall.sh [--prefix PATH] [--remove-user-data] [--dry-run] [--help]'; exit ;;
        --dry-run) dry=true ;;
        --remove-user-data) purge=true ;;
        --prefix) prefix=${2:?--prefix requires an absolute path}; explicit=true; shift ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done
[[ $prefix == /* ]] || { echo '--prefix must be absolute' >&2; exit 1; }
run() { if "$dry"; then printf ' %q' "$@"; printf '\n'; else "$@"; fi; }
elevate=()
if ((EUID != 0)); then elevate=(sudo); fi
if { ! "$explicit" || [[ $prefix == /usr ]]; } && command -v pacman >/dev/null && pacman -Q kotoha-ime >/dev/null 2>&1; then
    run "${elevate[@]}" pacman -R kotoha-ime
else
    if [[ -w $prefix ]]; then elevate=(); fi
    shopt -s nullglob
    paths=("$prefix"/bin/kotoha-{cli,settings} "$prefix/share/applications/kotoha-settings.desktop"
        "$prefix/share/icons/hicolor/scalable/apps/fcitx-kotoha.svg"
        "$prefix/share/kotoha/mozc.kdict" "$prefix"/share/fcitx5/{addon,inputmethod}/kotoha.conf)
    for lib in "$prefix"/lib "$prefix"/lib64 "$prefix"/lib/*-linux-*; do
        [[ -d $lib ]] && paths+=("$lib/fcitx5/kotoha.so" "$lib/libkotoha_ffi.so")
    done
    theme="$prefix/share/fcitx5/themes/kotoha-dark"
    run "${elevate[@]}" rm -f -- "${paths[@]}" "$theme"/{theme.conf,check.svg,highlight.svg,next.svg,panel.svg,prev.svg}
    for dir in "$theme" "$prefix/share/kotoha"; do
        if [[ -d $dir ]]; then run "${elevate[@]}" rmdir --ignore-fail-on-non-empty "$dir"; fi
    done
fi
local_addon_conf="${XDG_DATA_HOME:-$HOME/.local/share}/fcitx5/addon/kotoha.conf"
local_lib_dir="$HOME/.local/lib/kotoha"
if "$purge"; then
    run rm -rf -- "${XDG_CONFIG_HOME:-$HOME/.config}/kotoha" \
        "${XDG_DATA_HOME:-$HOME/.local/share}/kotoha" \
        "$local_addon_conf" "$local_lib_dir"
elif [[ -e $local_addon_conf || -e $local_lib_dir ]]; then
    echo 'Warning: legacy user-level override(s) remain and may shadow a system Kotoha install:' >&2
    [[ -e $local_addon_conf ]] && echo "  $local_addon_conf" >&2
    [[ -e $local_lib_dir ]] && echo "  $local_lib_dir" >&2
    echo 'Re-run with --remove-user-data or remove them manually.' >&2
fi
