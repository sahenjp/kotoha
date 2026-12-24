#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
PATH="$HOME/.cache/kotoha-win/llvm-mingw/bin:$PATH"
tmp=$(mktemp -d /tmp/kotoha-tip.XXXXXXXX)
export WINEPREFIX="$tmp/prefix" WINEDEBUG=-all
unset DISPLAY WAYLAND_DISPLAY
export LIBGL_ALWAYS_SOFTWARE=1
trap 'wineserver -k >/dev/null 2>&1 || true; rm -rf "$tmp"' EXIT
for arch in x86_64 i686; do
    mkdir "$tmp/$arch"
    cc="$arch-w64-mingw32-clang"
    set -- -std=c17 -Wall -Wextra -Wno-unused-parameter -Werror
    "$cc" "$@" -shared *.c kotoha.def -o "$tmp/$arch/kotoha.dll" \
        -lole32 -loleaut32 -luuid -ladvapi32 -luser32 -Wl,--kill-at
    "$cc" "$@" test/host.c -o "$tmp/$arch/host.exe" -lole32 -loleaut32 -luuid -luser32
    echo "Testing $arch"
    timeout 60 wine "$tmp/$arch/host.exe"
done
