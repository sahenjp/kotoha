#!/bin/bash
set -euo pipefail
case "${1:-}" in
    --help) echo 'Usage: uninstall.sh [--remove-user-data]'; exit ;;
    ''|--remove-user-data) ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
esac
app="$HOME/Library/Input Methods/Kotoha.app"
for tool in kotoha-cli kotoha-settings; do
    path="$HOME/.local/bin/$tool"
    if [[ -L $path && $(readlink "$path") == "$app/Contents/Helpers/$tool" ]]; then rm "$path"; fi
done
rm -rf "$app"
if [[ ${1:-} == --remove-user-data ]]; then rm -rf "$HOME/Library/Application Support/kotoha"; fi
echo 'Remove Kotoha from Keyboard > Text Input if it still appears. Sign out to unload the input method.'
