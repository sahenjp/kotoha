#!/bin/bash
set -euo pipefail
model=
while (($#)); do
    case $1 in
        --model) [[ $# -ge 2 ]] || { echo '--model requires a path' >&2; exit 1; }; model=$2; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
    shift
done
if [[ -n $model && ! -d $model && ( ! -f $model || $model != *.gguf ) ]]; then
    echo "Model must be a GGUF file or directory: $model" >&2; exit 1
fi
here=$(cd "$(dirname "$0")" && pwd)
app="$here/Kotoha.app"
if [[ ! -d $app ]]; then app="$here/../../dist/Kotoha.app"; fi
[[ -x $app/Contents/MacOS/KotohaIME ]] || { echo 'Build Kotoha.app or run this script from the mounted Kotoha disk image.' >&2; exit 1; }
methods="$HOME/Library/Input Methods"
installed="$methods/Kotoha.app"
data="$HOME/Library/Application Support/kotoha"
bin="$HOME/.local/bin"
mkdir -p "$methods" "$data" "$bin"
stage=$(mktemp -d "$methods/.kotoha-install.XXXXXX")
trap 'rm -rf "$stage"' EXIT
ditto "$app" "$stage/Kotoha.app"
codesign --verify --deep --strict "$stage/Kotoha.app"
for tool in kotoha-cli kotoha-settings; do
    if [[ -e $bin/$tool || -L $bin/$tool ]]; then
        [[ -L $bin/$tool && $(readlink "$bin/$tool") == "$installed/Contents/Helpers/$tool" ]] ||
            { echo "Existing executable at $bin/$tool" >&2; exit 1; }
    fi
done
if [[ -d $installed ]]; then mv "$installed" "$stage/previous.app"; fi
if ! mv "$stage/Kotoha.app" "$installed"; then
    if [[ -d $stage/previous.app ]]; then mv "$stage/previous.app" "$installed"; fi
    exit 1
fi
for tool in kotoha-cli kotoha-settings; do
    ln -sfn "$installed/Contents/Helpers/$tool" "$bin/$tool"
done
resources="$installed/Contents/Resources"
if [[ ! -e $data/config.json ]]; then install -m600 "$resources/config.json.example" "$data/config.json"; fi
if [[ -f $resources/mozc.kdict ]]; then
    install -m644 "$resources/mozc.kdict" "$data/mozc.kdict"
elif [[ ! -f $data/mozc.kdict ]]; then
    echo "Copy a compiled mozc.kdict to $data before typing."
fi
if [[ -n $model ]]; then
    if [[ -d $model ]]; then models=("$model"/*.gguf); else models=("$model"); fi
else
    models=("$resources"/*.gguf "$here"/*.gguf)
fi
for model_file in "${models[@]}"; do
    [[ -f $model_file ]] || continue
    [[ $model_file -ef $data/${model_file##*/} ]] || install -m644 "$model_file" "$data/"
done
"$installed/Contents/MacOS/KotohaIME" --register
echo 'Open System Settings > Keyboard > Text Input > Edit, then add Kotoha under Japanese.'
