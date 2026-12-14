#!/bin/bash
set -euo pipefail
usage() {
    cat <<'HELP'
Usage: install.sh [--dict PATH] [--model PATH] [--no-model] [--lite] [--help]
Install Kotoha for macOS.
--lite selects kotoha-ultra-90m-v1-Q4_K_M.gguf instead of kotoha-ultra-90m-v1-Q8_0.gguf for automatic downloads only.
HELP
}
model=
release_model=kotoha-ultra-90m-v1-Q8_0.gguf
dict=
no_model=false
while (($#)); do
    case $1 in
        --help) usage; exit ;;
        --lite) release_model=kotoha-ultra-90m-v1-Q4_K_M.gguf ;;
        --no-model) no_model=true ;;
        --dict) [[ $# -ge 2 && -f $2 ]] || { echo '--dict requires a file' >&2; exit 1; }; dict=$2; shift ;;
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
if [[ -n $dict ]]; then
    [[ $dict -ef $data/mozc.kdict ]] || install -m644 "$dict" "$data/mozc.kdict"
elif [[ -f $resources/mozc.kdict ]]; then
    install -m644 "$resources/mozc.kdict" "$data/mozc.kdict"
elif [[ ! -f $data/mozc.kdict ]]; then
    if curl -fL --retry 3 -o "$data/mozc.kdict.part" "https://github.com/sahenjp/kotoha/releases/latest/download/mozc.kdict"; then
        mv "$data/mozc.kdict.part" "$data/mozc.kdict"
    else
        rm -f "$data/mozc.kdict.part"
        echo 'Warning: dictionary download failed; install mozc.kdict before typing.' >&2
    fi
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
existing_models=("$data"/*.gguf)
if [[ -z $model ]] && ! "$no_model" && [[ ! -f ${existing_models[0]} ]]; then
    model_dest="$data/$release_model"
    if curl -fL --retry 3 -o "$model_dest.part" "https://github.com/sahenjp/kotoha/releases/latest/download/$release_model"; then
        mv "$model_dest.part" "$model_dest"
    else
        rm -f "$model_dest.part"
        echo 'Warning: model download failed; continuing without a model.' >&2
    fi
fi
"$installed/Contents/MacOS/KotohaIME" --register
echo 'Open System Settings > Keyboard > Text Input > Edit, then add Kotoha under Japanese.'
