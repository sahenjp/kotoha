# Third-Party Dictionary Notices

The overlay files in `data/overlays/` incorporate data derived from upstream Mozc
(`google/mozc`), licensed under the BSD-3-Clause license and dictionary-specific
terms reproduced below.

## Upstream Mozc Sources Used
- `symbols_emoji.tsv`: derived from `google/mozc` `src/data/symbol/symbol.tsv`,
  `src/data/emoticon/emoticon.tsv`, and `src/data/emoji/emoji_data.tsv`, plus
  curated Japanese aliases.
- `mozc_default.tsv`: derived from `google/mozc` `src/data/single_kanji/single_kanji.tsv`,
  `src/data/dictionary_manual/words.tsv`, and `src/data/dictionary_manual/places.tsv`.

## Mozc License (BSD-3-Clause)
Copyright 2010-2026, Google Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following disclaimer
    in the documentation and/or other materials provided with the
    distribution.
  * Neither the name of Google Inc. nor the names of its
    contributors may be used to endorse or promote products derived from
    this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Other Components
- Dictionary builds may include SudachiDict (Works Applications), licensed under
  the Apache License 2.0. Its legal notices ship with the SudachiDict sources.
- `fcitx/third_party/waylandim_public.h` and `zwp_input_method_v2.h` come from
  Fcitx5 and are licensed under LGPL-2.1-or-later.
- `fcitx/third_party/input-method-unstable-v2.xml` and
  `tests/e2e/virtual-keyboard-unstable-v1.xml` carry their own permissive notices.
