set -euo pipefail

fetch() {
    if [[ ! -f downloads/$1 ]]; then
        curl -fsSL --retry 3 "$2" -o "downloads/$1"
    fi
}

mkdir -p downloads data/{mozc_oss,sudachi,models}
mozc=3ad5dc3e78f4104d9ce24ab573eb0767ce87052d
fetch mozc.tar.gz "https://codeload.github.com/google/mozc/tar.gz/$mozc"
for part in small core notcore; do
    fetch "${part}_lex.zip" "https://d2ej7fkh96fzlu.cloudfront.net/sudachidict-raw/v0/20261015/${part}_lex.zip"
done
for file in LEGAL LICENSE-2.0.txt; do
    fetch "$file" "https://raw.githubusercontent.com/WorksApplications/SudachiDict/830bf9e1313f6f75235ba87ee041e144dbcad8c1/$file"
done
model=kotoha-ultra-90m-v1-Q8_0.gguf
fetch "$model" "https://github.com/sahenjp/kotoha/releases/download/v0.1.0-14/$model"
(cd downloads && sha256sum -c ../.github/actions/inputs/checksums)

tar -xzf downloads/mozc.tar.gz --strip-components=4 -C data/mozc_oss --wildcards \
    "mozc-$mozc/src/data/dictionary_oss/*.txt" "mozc-$mozc/src/data/dictionary_oss/id.def" \
    "mozc-$mozc/src/data/rules/*.def"
for part in small core notcore; do
    unzip -qo "downloads/${part}_lex.zip" "${part}_lex.csv" -d data/sudachi
done
cat downloads/LEGAL downloads/LICENSE-2.0.txt >> data/overlays/THIRD_PARTY_NOTICES.md
cp "downloads/$model" data/models/
