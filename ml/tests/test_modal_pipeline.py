"""Unit tests for the Modal 3-stage trainer and the Mozc hard-negative harvester.

The suite runs offline without Modal. The SimPO numerical test requires
PyTorch and the converter integration test requires kotoha-cli and a dictionary.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from train import harvest_hard_negatives as harvest
from train import modal_train_kotoha as mt
from train.dataset_builder import format_kotoha_prompt, parse_kotoha_prompt

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO.parent
# The CLI + dictionary live outside the git tree; point KOTOHA_CLI / KOTOHA_KDICT
# at an existing build to run the real-conversion smoke test.
KOTOHA_CLI = Path(os.environ.get("KOTOHA_CLI") or ROOT / "target" / "release" / "kotoha-cli")
MOZC_KDICT = Path(os.environ.get("KOTOHA_KDICT") or ROOT / "data" / "mozc.kdict")
AJIMEE_FALLBACK = ROOT / "data" / "ajimee_bench" / "evaluation_items.json"
HARD_SUITE = REPO / "datasets" / "kotoha_hard.json"


def _ajimee_available() -> Path | None:
    env = os.environ.get("AJIMEE_BENCH_PATH")
    if env and Path(env).is_file():
        return Path(env)
    for candidate in (
        mt.REPO_ROOT / "data" / "ajimee_bench" / "evaluation_items.json",
        AJIMEE_FALLBACK,
    ):
        if candidate.is_file():
            return candidate
    return None


_REQUIRED = (
    "timeout", "stage1_streamed", "stage1_code_mix", "stage1_corpus_mix",
    "stage1_lr_start", "stage1_lr_end", "stage1_batch", "stage1_grad_accum",
    "stage2_count", "stage2_replay", "stage2_lr_start", "stage2_lr_end",
    "stage2_batch", "stage2_grad_accum", "stage3_rows", "stage3_lr_start",
    "stage3_lr_end", "stage3_batch", "stage3_grad_accum", "warmup_ratio",
    "simpo_beta", "simpo_gamma", "simpo_sft_anchor", "seed",
)


# --------------------------------------------------------------------------
# Rule 1: ZERO Modal persistent-storage references
# --------------------------------------------------------------------------


class TestNoVolumes:
    def test_source_has_zero_volume_references(self):
        for source in ("modal_train_kotoha.py", "harvest_hard_negatives.py"):
            text = (REPO / "train" / source).read_text(encoding="utf-8")
            assert "modal.Volume" not in text, f"{source} references Modal persistent storage"
            assert not re.search(r"modal\s*\.\s*Volume", text), (
                f"{source} references Modal persistent storage"
            )


_REQUIRED = (
    "timeout", "stage1_streamed", "stage1_code_mix", "stage1_corpus_mix",
    "stage1_lr_start", "stage1_lr_end", "stage1_batch", "stage1_grad_accum",
    "stage2_count", "stage2_replay", "stage2_lr_start", "stage2_lr_end",
    "stage2_batch", "stage2_grad_accum", "stage3_rows", "stage3_lr_start",
    "stage3_lr_end", "stage3_batch", "stage3_grad_accum", "warmup_ratio",
    "simpo_beta", "simpo_gamma", "simpo_sft_anchor", "seed",
)


# --------------------------------------------------------------------------
# Rule 2: zero benchmark contamination
# --------------------------------------------------------------------------


AJIMEE_FIXTURE = [
    {
        "index": "1",
        "context_text": "日本の経済は",
        "input": "セイチョウキョクメンノコトガオオイ",
        "expected_output": ["成長曲線が右肩上がり", "成長曲線は右肩上がり"],
        "original_text": "日本の経済は成長曲線が右肩上がりである。",
    },
]
HARD_FIXTURE = [
    {
        "id": "kh-test-001",
        "category": "homophone_context",
        "context_text": "この一か月は",
        "history": [],
        "app_domain": "generic",
        "input": "ヨクハナスキカイガナカッタ",
        "expected_output": ["よく話す機会がなかった"],
    },
]


@pytest.fixture()
def bench_fixtures(tmp_path):
    ajimee = tmp_path / "evaluation_items.json"
    hard = tmp_path / "kotoha_hard.json"
    ajimee.write_text(json.dumps(AJIMEE_FIXTURE, ensure_ascii=False), encoding="utf-8")
    hard.write_text(json.dumps(HARD_FIXTURE, ensure_ascii=False), encoding="utf-8")
    return ajimee, hard


class TestContaminationFilter:
    def test_fixture_items_are_all_banned(self, bench_fixtures):
        ajimee, hard = bench_fixtures
        banned = mt.build_contamination_set(ajimee, hard)
        for item in AJIMEE_FIXTURE:
            assert mt.normalize_text(item["input"]) in banned
            for out in item["expected_output"]:
                assert mt.normalize_text(out) in banned
            assert mt.normalize_text(item["original_text"]) in banned
        for item in HARD_FIXTURE:
            assert mt.normalize_text(item["input"]) in banned
            for out in item["expected_output"]:
                assert mt.normalize_text(out) in banned

    def test_filter_rejects_every_bench_row(self, bench_fixtures):
        ajimee, hard = bench_fixtures
        banned = mt.build_contamination_set(ajimee, hard)
        for item in AJIMEE_FIXTURE:
            assert mt.is_contaminated(item["input"], "無関係な文", banned)
            assert mt.is_contaminated("無関係なよみ", item["expected_output"][0], banned)
        for item in HARD_FIXTURE:
            assert mt.is_contaminated(item["input"], "無関係な文", banned)
            assert mt.is_contaminated("無関係なよみ", item["expected_output"][0], banned)

    def test_clean_row_passes(self, bench_fixtures):
        ajimee, hard = bench_fixtures
        banned = mt.build_contamination_set(ajimee, hard)
        assert not mt.is_contaminated("よみがな", "漢字変換", banned)

    def test_normalization_catches_fullwidth_noise(self, bench_fixtures):
        ajimee, _ = bench_fixtures
        banned = mt.build_contamination_set(ajimee, hard_path=None)
        item = AJIMEE_FIXTURE[0]
        # Full-width katakana / surrounding whitespace still matches after NFKC.
        noisy = " ﾖｸﾊﾅｽｷｶｲｶﾞﾅｶｯﾀ "
        assert mt.is_contaminated(noisy, "無関係", banned)

    @pytest.mark.parametrize("banned_reading, reading", [("ヨミ", "よみ"), ("よみ", "ヨミ")])
    def test_filter_matches_kana_scripts(self, banned_reading, reading):
        assert mt.is_contaminated(reading, "無関係", frozenset({banned_reading}))

    def test_real_kotoha_hard_fully_rejected(self):
        banned = mt.build_contamination_set(ajimee_path=None, hard_path=None)
        items = json.loads(HARD_SUITE.read_text(encoding="utf-8"))
        assert len(items) == 60
        for item in items:
            assert mt.normalize_text(item["input"]) in banned
            for out in item["expected_output"]:
                assert mt.normalize_text(out) in banned
            # A training row that is exactly this item must be rejected.
            assert mt.is_contaminated(item["input"], item["expected_output"][0], banned)

    def test_real_ajimee_fully_rejected(self):
        ajimee = _ajimee_available()
        if ajimee is None:
            pytest.skip("AJIMEE-Bench evaluation_items.json not available")
        banned = mt.build_contamination_set(ajimee, HARD_SUITE)
        items = json.loads(ajimee.read_text(encoding="utf-8"))
        assert len(items) == 200
        for item in items:
            assert mt.normalize_text(item["input"]) in banned
            for out in item["expected_output"]:
                assert mt.normalize_text(out) in banned
            assert mt.is_contaminated(item["input"], item["expected_output"][0], banned)

    def test_synthetic_rows_never_overlap_bench(self, bench_fixtures):
        ajimee, hard = bench_fixtures
        banned = mt.build_contamination_set(ajimee, hard)
        from train.dataset_builder import parse_kotoha_prompt

        stage2 = mt.build_stage2_synthetic(400, seed=11, banned=banned)
        for family, records in stage2.items():
            for record in records:
                parsed = parse_kotoha_prompt(record["prompt"])
                assert re.fullmatch(r"[\u30a0-\u30ff、！]+", parsed.reading)
                assert not mt.is_contaminated(parsed.reading, record["completion"], banned)

    def test_stage2_families_balanced(self):
        total = 400
        stage2 = mt.build_stage2_synthetic(total, seed=3, banned=frozenset())
        per_family = total // 4
        for family, records in stage2.items():
            assert abs(len(records) - per_family) <= per_family * 0.25, family
        assert set(stage2) == {"retention", "interference", "register", "rag"}

    def test_stage2_corrected_reading_target_pairs(self):
        stage2 = mt.build_stage2_synthetic(400, seed=3, banned=frozenset())
        for family, reading, target in (
            ("retention", "サンニハイシャヲタノム", "さんに配車を頼む"),
            ("interference", "ブヒンヲセイサンスル", "部品を生産する"),
            ("interference", "ケイヤクノカンリョウ", "契約の完了"),
        ):
            assert any(
                record["completion"].endswith(target)
                and parse_kotoha_prompt(record["prompt"]).reading.endswith(reading)
                for record in stage2[family]
            )

    def test_code_mix_records(self):
        records = mt.build_code_mix_records(50, seed=5, banned=frozenset())
        assert len(records) == 50
        for record in records:
            prompt = parse_kotoha_prompt(record["prompt"])
            assert prompt.domain == "code"
            assert re.fullmatch(r"[\u30a0-\u30ff]+", prompt.reading)
            assert re.search(r"[A-Za-z]", record["completion"])


# --------------------------------------------------------------------------
# Rule 3: Kotoha v1 prompt layout and trainer reading conventions
# --------------------------------------------------------------------------


class TestKotohaV1Parity:
    @pytest.mark.parametrize("domain", ["generic", "code", "chat", "mail"])
    @pytest.mark.parametrize("rag", ["", "なかの=中野; かなえ=佳苗"])
    @pytest.mark.parametrize("left_ctx", ["", "前の文です", "一行目\n二行目"])
    @pytest.mark.parametrize("target", ["", "夢を叶える"])
    def test_format_parity_with_dataset_builder(self, domain, rag, left_ctx, target):
        kwargs = dict(
            domain=domain, rag=rag, left_ctx=left_ctx,
            reading="ユメヲカナエル", target=target,
        )
        assert mt.format_kotoha_prompt(**kwargs) == format_kotoha_prompt(**kwargs)
        prompt = mt.format_kotoha_prompt(**{**kwargs, "target": ""})
        parsed = parse_kotoha_prompt(prompt)
        assert parsed.domain == domain
        assert parsed.rag == rag
        assert parsed.left_ctx == left_ctx
        assert parsed.reading == "ユメヲカナエル"
        assert parsed.target == ""
        assert parsed.format() == prompt

    def test_rag_omitted_when_empty(self):
        prompt = mt.format_kotoha_prompt(reading="ヨミ", target="読み")
        assert prompt == "<app:generic><ctx><in>ヨミ<out>読み"
        assert "<rag:" not in prompt

    def test_hira_to_kata(self):
        assert mt.hira_to_kata("ぁゔゖー、ABC123カナ") == "ァヴヶー、ABC123カナ"

    def test_hira_to_kata_iteration_marks(self):
        # kotoha_core::romaji::hira_to_kata shifts ゝ/ゞ like the 3041..3096 block.
        assert mt.hira_to_kata("ところゝゝゞ") == "トコロヽヽヾ"
        assert mt.hira_to_kata("ヽヾ、カナ") == "ヽヾ、カナ"

    def test_hira_to_kata_folds_combining_marks(self):
        # Rust composes the mark after shifting: か+3099 -> カ+3099 -> ガ.
        assert mt.hira_to_kata("か\u3099カ\u3099") == "ガガ"
        assert mt.hira_to_kata("は\u309aハ\u309a") == "パパ"

    def test_synthetic_rag_uses_hiragana_keys_and_verbatim_surfaces(self):
        stage2 = mt.build_stage2_synthetic(400, seed=3, banned=frozenset())
        for family in ("interference", "rag"):
            prompts = [parse_kotoha_prompt(record["prompt"]) for record in stage2[family]]
            rag_entries = [prompt.rag for prompt in prompts if prompt.rag]
            assert rag_entries
            for entry in rag_entries:
                key, surface = entry.split("=", 1)
                assert re.fullmatch(r"[ぁ-ゖー]+", key)
                assert surface
            if family == "rag":
                assert "かるて=KARTE" in rag_entries

    def test_stage3_normalizes_harvested_readings(self):
        pairs = [
            {"reading": reading, "chosen": "Gitで作業", "rejected": "ギットで作業",
             "left_ctx": "次はこのブランチで", "domain": "code"}
            for reading in ["ぎっとでさぎょう", "ギットデサギョウ"]
        ]
        records = mt.build_stage3_records(pairs, frozenset())
        assert len(records) == 2
        for record in records:
            assert record["reading"] == "ギットデサギョウ"
            assert record["prompt"] == "<app:code><ctx>次はこのブランチで<in>ギットデサギョウ<out>"

    def test_sanity_prompts_use_katakana_and_cli_rag_format(self):
        prompts = [parse_kotoha_prompt(prompt) for prompt in mt.SANITY_PROMPTS]
        assert all(re.fullmatch(r"[\u30a0-\u30ff]+", prompt.reading) for prompt in prompts)
        assert [prompt.rag for prompt in prompts if prompt.rag] == ["かなえ=佳苗"]


def test_stage1_streams_both_raw_jsonl_files(monkeypatch):
    requested = []
    rows = [
        {"input": "よみ", "output": "読み", "left_context": None},
        {"input": "ヨム", "output": "読む", "left_context": "図書館で"},
    ]
    payload = "\n" + "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)

    def respond(request):
        if request.url.host == "huggingface.co":
            requested.append(str(request.url))
            return httpx.Response(302, headers={"Location": "https://dataset.example/raw"})
        return httpx.Response(200, text=payload)

    preset = dict(mt.PRESETS["smoke"], stage1_streamed=4, stage1_corpus_mix=0.5)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        records, info = mt._collect_stage1_records(preset, frozenset(), seed=5)

    assert requested == [
        mt.HF_RESOLVE_URL.format(repo=mt.DATASET_REPO, file=name)
        for name in (mt.CORPUS_FILE, mt.WIKI_FILE)
    ]
    assert [record["prompt"] for record in records] == [
        "<app:generic><ctx><in>ヨミ<out>",
        "<app:generic><ctx>図書館で<in>ヨム<out>",
    ] * 2
    assert info["metrics"]["streamed"] == 4


# --------------------------------------------------------------------------
# Rule 4a: resilient HF CDN streaming (transient 5xx retry + Range resume)
# --------------------------------------------------------------------------


def _jsonl_bytes(count: int) -> bytes:
    rows = [
        {"input": f"よみ{index}", "output": f"読み{index}", "left_context": None}
        for index in range(count)
    ]
    return ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode()


class _DroppedBody:
    """Byte stream that dies mid-transfer like a dropped CDN connection."""

    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    def __iter__(self):
        yield from self._chunks
        raise httpx.ReadError("connection reset by peer")


def test_iter_hf_stream_rows_retries_502_and_resumes_with_range(monkeypatch):
    raw = _jsonl_bytes(4)
    cut = raw.index(b"\n") + 5  # mid-line, mid-codepoint: must stitch back together
    ranges: list[str | None] = []

    def respond(request):
        ranges.append(request.headers.get("range"))
        attempt = len(ranges)
        if attempt == 1:
            return httpx.Response(502, text="bad gateway")
        if attempt == 2:
            return httpx.Response(200, content=_DroppedBody([raw[:cut]]))
        return httpx.Response(206, content=raw[cut:])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        rows = list(mt._iter_hf_stream_rows(mt.WIKI_FILE, retry_delays=(0.0, 0.0, 0.0)))

    assert [row["input"] for row in rows] == ["よみ0", "よみ1", "よみ2", "よみ3"]
    assert ranges == [None, None, f"bytes={cut}-"]


def test_iter_hf_stream_rows_skips_prefix_when_server_ignores_range(monkeypatch):
    raw = _jsonl_bytes(3)
    cut = raw.index(b"\n") + 7
    ranges: list[str | None] = []

    def respond(request):
        ranges.append(request.headers.get("range"))
        if len(ranges) == 1:
            return httpx.Response(200, content=_DroppedBody([raw[:cut]]))
        return httpx.Response(200, content=raw)  # range ignored, full body again

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        rows = list(mt._iter_hf_stream_rows(mt.WIKI_FILE, retry_delays=(0.0, 0.0)))

    assert [row["input"] for row in rows] == ["よみ0", "よみ1", "よみ2"]
    assert ranges == [None, f"bytes={cut}-"]


def test_iter_hf_stream_rows_raises_after_retries_are_exhausted(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(503, text="service unavailable")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        with pytest.raises(httpx.HTTPStatusError):
            list(mt._iter_hf_stream_rows(mt.WIKI_FILE, retry_delays=(0.0, 0.0)))

    assert len(requests) == 3


def test_stage1_tops_up_wiki_failure_from_corpus(monkeypatch):
    corpus = _jsonl_bytes(4)
    requested: list[str] = []

    def respond(request):
        url = str(request.url)
        requested.append(url)
        if mt.WIKI_FILE in url:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, content=corpus)

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    preset = dict(
        mt.PRESETS["smoke"], stage1_streamed=4, stage1_corpus_mix=0.5, stage1_code_mix=0,
    )
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        records, info = mt._collect_stage1_records(preset, frozenset(), seed=5)

    assert info["metrics"]["streamed"] == 4
    assert info["metrics"]["wiki_fallback_rows"] == 2
    assert sum(mt.WIKI_FILE in url for url in requested) == 1 + len(mt._HF_RETRY_DELAYS)
    assert records


# --------------------------------------------------------------------------
# Rule 4: chunked transfer SHA-256 reassembly
# --------------------------------------------------------------------------


class TestChunkedTransfer:
    @staticmethod
    def _make_stream(payloads: dict[str, bytes], tag: str, chunk_size: int = 7):
        files = {}
        for kind, data in payloads.items():
            files[tag and kind or kind] = {
                "filename": f"kotoha-lfm2-350m-{tag}-{'Q4_K_M' if kind == 'q4' else 'Q8_0'}.gguf",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        meta = mt.build_artifact_meta(files, {"stages": {"stage1": {"rows": 3}}})
        stream: list[tuple[str, bytes]] = [("meta", meta)]
        for kind, data in payloads.items():
            for i in range(0, len(data), chunk_size):
                stream.append((kind, data[i:i + chunk_size]))
        return stream

    def test_reassembly_round_trip(self, tmp_path):
        payloads = {"q4": b"QUANT-FOUR" * 30, "q8": b"QUANT-EIGHT" * 51}
        stream = self._make_stream(payloads, "smoke")
        result = mt.consume_artifact_stream(stream, tmp_path, "smoke")
        assert Path(result["files"]["q4"]).read_bytes() == payloads["q4"]
        assert Path(result["files"]["q8"]).read_bytes() == payloads["q8"]
        metrics_path = Path(result["metrics_path"])
        assert metrics_path.name == "kotoha-lfm2-350m-smoke-metrics.json"
        assert json.loads(metrics_path.read_text(encoding="utf-8"))["stages"]

    def test_checksum_mismatch_raises(self, tmp_path):
        payload = b"A" * 33
        files = {"q4": {"filename": "x.gguf", "sha256": "0" * 64, "size": len(payload)}}
        meta = mt.build_artifact_meta(files, {})
        with pytest.raises(ValueError, match="sha256"):
            mt.consume_artifact_stream([("meta", meta), ("q4", payload)], tmp_path, "t")

    def test_size_mismatch_raises(self, tmp_path):
        payload = b"B" * 10
        files = {"q4": {"filename": "x.gguf", "sha256": hashlib.sha256(payload).hexdigest(), "size": 99}}
        meta = mt.build_artifact_meta(files, {})
        with pytest.raises(ValueError, match="size"):
            mt.consume_artifact_stream([("meta", meta), ("q4", payload)], tmp_path, "t")

    def test_missing_meta_raises(self, tmp_path):
        with pytest.raises(ValueError, match="meta"):
            mt.consume_artifact_stream([("q4", b"x")], tmp_path, "t")

    def test_unknown_tag_raises(self, tmp_path):
        meta = mt.build_artifact_meta({}, {})
        with pytest.raises(ValueError, match="unexpected tag"):
            mt.consume_artifact_stream([("meta", meta), ("q9", b"x")], tmp_path, "t")

    def test_realistic_chunk_sizes(self):
        # 8-16 MB chunking must split a 40 MB file into 3 frames.
        assert mt.CHUNK_SIZE == 16 * 1024 * 1024
        assert 8 * 1024 * 1024 <= mt.CHUNK_SIZE <= 16 * 1024 * 1024

    def test_main_consumes_remote_generator_inside_app_run(
        self, monkeypatch, tmp_path, bench_fixtures,
    ):
        ajimee, hard = bench_fixtures
        negatives = tmp_path / "negatives.jsonl"
        negatives.write_text(
            '{"reading":"かなえ","chosen":"佳苗","rejected":"叶え"}\n', encoding="utf-8",
        )
        events = []

        @contextmanager
        def enable_output():
            events.append("output")
            yield

        @contextmanager
        def run():
            events.append("started")
            yield
            events.append("stopped")

        def remote_gen(preset, banned, pairs, tag, *, budget_seconds):
            assert events == ["output", "started"]
            assert preset == tag == "smoke"
            assert banned and len(pairs) == 1
            assert budget_seconds == mt.PRESETS["smoke"]["timeout"]
            events.append("streamed")
            yield from self._make_stream({"q4": b"Q4", "q8": b"Q8"}, tag)

        monkeypatch.setattr(
            mt, "modal", SimpleNamespace(enable_output=enable_output),
        )
        monkeypatch.setattr(mt, "_app", SimpleNamespace(run=run), raising=False)
        monkeypatch.setattr(mt, "train_and_export", SimpleNamespace(remote_gen=remote_gen), raising=False)
        assert mt.main([
            "--preset", "smoke", "--hard-negatives", str(negatives), "--out-dir", str(tmp_path),
            "--ajimee-path", str(ajimee), "--hard-path", str(hard),
        ]) == 0
        assert events == ["output", "started", "streamed", "stopped"]
        assert (tmp_path / "kotoha-lfm2-350m-smoke-Q8_0.gguf").read_bytes() == b"Q8"


# --------------------------------------------------------------------------
# Rule 4: LFM2 tokenization contract
# --------------------------------------------------------------------------


class FakeTokenizer:
    """1 token/char; add_special_tokens=True prepends BOS=1; eos=2."""

    eos_token_id = 2
    pad_token_id = None

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [ord(c) for c in text]
        if add_special_tokens:
            ids = [1] + ids
        return {"input_ids": ids}


class TestTokenizationContract:
    def test_prompt_masked_target_labeled(self):
        tok = FakeTokenizer()
        encoded = mt.encode_sft_example(tok, "<app:generic><ctx><in>よみ<out>", "読み")
        assert encoded["input_ids"][0] == 1  # BOS via add_special_tokens=True
        prompt_len = encoded["prompt_len"]
        assert all(label == -100 for label in encoded["labels"][:prompt_len])
        assert all(label != -100 for label in encoded["labels"][prompt_len:])
        assert encoded["labels"][-1] == 2  # trailing eos
        assert encoded["input_ids"] == [1] + [ord(c) for c in "<app:generic><ctx><in>よみ<out>"] \
            + [ord(c) for c in "読み"] + [2]
        assert encoded["labels"] != encoded["input_ids"]  # prompt masked

    def test_missing_eos_raises(self):
        class NoEos(FakeTokenizer):
            eos_token_id = None

        with pytest.raises(ValueError, match="eos_token_id"):
            mt.encode_sft_example(NoEos(), "<app:generic><ctx><in>よみ<out>", "読み")

    def test_cosine_schedule_reaches_lr_end(self):
        lam = mt.cosine_lr_lambda(5e-5, 5e-6, total_steps=100, warmup_steps=3)
        assert lam(2) == pytest.approx(1.0)  # end of warmup
        assert lam(100) == pytest.approx(5e-6 / 5e-5, rel=1e-6)
        assert 0 < lam(50) < 1.0

    def test_cosine_schedule_rejects_zero_steps(self):
        with pytest.raises(ValueError):
            mt.cosine_lr_lambda(1e-4, 1e-5, total_steps=0, warmup_steps=3)


def test_simpo_batches_match_per_sequence_loss():
    torch = pytest.importorskip("torch")
    torch.manual_seed(3)

    class TinyCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(128, 4)
            self.head = torch.nn.Linear(4, 128)
            self.masks = []

        def forward(self, *, input_ids, attention_mask, use_cache):
            assert use_cache is False
            self.masks.append(attention_mask.tolist())
            hidden = self.embed(input_ids) * attention_mask.unsqueeze(-1)
            return SimpleNamespace(logits=self.head(hidden.cumsum(dim=1)))

    model = TinyCausalLM()
    tokenizer = FakeTokenizer()
    records = [
        {"prompt": "ab", "chosen": "x", "rejected": "xx"},
        {"prompt": "a", "chosen": "yyy", "rejected": "y"},
        {"prompt": "abc", "chosen": "z", "rejected": "zzz"},
    ]

    def sequential_mean(prompt, completion):
        prompt_ids = tokenizer(prompt)["input_ids"]
        completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] + [2]
        ids = torch.tensor([prompt_ids + completion_ids])
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        token_logprobs = logits[0, len(prompt_ids) - 1:-1].log_softmax(dim=-1)
        return token_logprobs.gather(1, torch.tensor(completion_ids).unsqueeze(1)).mean()

    beta, gamma, anchor = 2.0, 0.5, 0.15
    with torch.no_grad():
        expected_loss = sum(
            -torch.nn.functional.logsigmoid(beta * chosen - beta * rejected - gamma)
            - anchor * chosen
            for chosen, rejected in (
                (sequential_mean(row["prompt"], row["chosen"]),
                 sequential_mean(row["prompt"], row["rejected"]))
                for row in records
            )
        )
    model.masks.clear()
    old_weights = model.head.weight.detach().clone()
    stats = mt._train_simpo_stage(
        model, tokenizer, records, lr_start=1e-3, lr_end=1e-4,
        batch_size=2, grad_accum=2, warmup_ratio=0.03, deadline=time.time() + 60,
        beta=beta, gamma=gamma, sft_anchor=anchor, torch=torch,
    )
    assert stats["steps"] == 1
    # One optimizer step spans every micro-batch, and the logged loss is the
    # MEAN per-micro-batch loss (1x), never the grad_accum-inflated sum.
    assert stats["final_loss"] == pytest.approx(expected_loss.item() / 2, rel=1e-6)
    # Length-bucketed order: pairs are grouped by length and the batch order is
    # shuffled, so compare the multiset of padded masks rather than positions.
    assert sorted(len(batch) for batch in model.masks) == [1, 1, 2, 2]
    assert sorted(model.masks) == sorted([
        [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]],  # chosen: prompt "ab"/"a"
        [[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]],  # rejected: "xx"/"y"
        [[1, 1, 1, 1, 1, 1]],  # chosen: prompt "abc"
        [[1, 1, 1, 1, 1, 1, 1, 1]],  # rejected: "zzz"
    ])
    assert not torch.equal(model.head.weight, old_weights)


# --------------------------------------------------------------------------
# Rule 4b: 256-token cap + length-bucketed micro-batches (L4 VRAM budget)
# --------------------------------------------------------------------------


class TestLengthBucketing:
    def test_truncation_keeps_bos_and_completion(self):
        tokenizer = FakeTokenizer()
        encoded = mt.encode_sft_example(
            tokenizer, "<app:generic><ctx>" + "あ" * 400 + "<in>ヨミ<out>", "読み",
        )
        assert len(encoded["input_ids"]) > mt.MAX_SEQ_LEN
        fitted = mt.truncate_sft_example(encoded)
        assert len(fitted["input_ids"]) == mt.MAX_SEQ_LEN
        assert fitted["input_ids"][0] == 1  # BOS survives left trimming
        assert fitted["input_ids"][-3:] == encoded["input_ids"][-3:]  # completion + EOS
        assert fitted["labels"][fitted["prompt_len"]:] == encoded["labels"][encoded["prompt_len"]:]
        assert fitted["labels"][:fitted["prompt_len"]] == [-100] * fitted["prompt_len"]

    def test_short_example_is_untouched(self):
        tokenizer = FakeTokenizer()
        encoded = mt.encode_sft_example(tokenizer, "<app:generic><ctx><in>ヨミ<out>", "読み")
        assert mt.truncate_sft_example(encoded)["input_ids"] == encoded["input_ids"]

    def test_completion_over_budget_is_dropped(self):
        tokenizer = FakeTokenizer()
        encoded = mt.encode_sft_example(tokenizer, "", "あ" * 300)
        assert mt.truncate_sft_example(encoded) is None

    def test_micro_batches_are_contiguous_in_length_order(self):
        tokenizer = FakeTokenizer()
        records = [
            {"prompt": "a" * n, "completion": "b"} for n in (200, 10, 100, 50, 250, 20)
        ]
        micro_batches, skipped = mt.build_length_bucketed_micro_batches(
            records, tokenizer, 2,
        )
        assert skipped == 0
        assert len(micro_batches) == 3
        assert sorted(index for batch in micro_batches for index in batch) == list(range(6))
        lengths = [
            sum(mt._sft_lengths(tokenizer, row["prompt"], row["completion"]))
            for row in records
        ]
        ranking = sorted(range(len(records)), key=lambda index: lengths[index])
        position = {index: rank for rank, index in enumerate(ranking)}
        for batch in micro_batches:  # micro-batches are shuffled, membership is bucketed
            ranks = sorted(position[index] for index in batch)
            assert ranks == list(range(ranks[0], ranks[0] + len(batch)))
        for batch in micro_batches:  # padding stays within one bucket's length spread
            assert max(lengths[index] for index in batch) - min(
                lengths[index] for index in batch
            ) <= 60

    def test_outlier_examples_are_skipped(self):
        tokenizer = FakeTokenizer()
        records = [
            {"prompt": "a", "completion": "b"},
            {"prompt": "a", "completion": "c" * 300},
        ]
        micro_batches, skipped = mt.build_length_bucketed_micro_batches(records, tokenizer, 4)
        assert skipped == 1
        assert micro_batches == [[0]]

    def test_simpo_pairs_over_budget_are_dropped(self):
        tokenizer = FakeTokenizer()
        records = [
            {"prompt": "a", "chosen": "b", "rejected": "cc"},
            {"prompt": "a", "chosen": "b", "rejected": "c" * 300},
        ]
        micro_batches, skipped = mt.build_length_bucketed_pair_batches(records, tokenizer, 4)
        assert skipped == 1
        assert micro_batches == [[0]]


def test_sft_stage_caps_seq_len_and_disables_kv_cache():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    class TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(40000, 4)  # FakeTokenizer uses ord(ch)
            self.head = torch.nn.Linear(4, 40000)
            self.config = SimpleNamespace(use_cache=True)
            self.shapes: list[tuple[int, ...]] = []
            self.checkpointing: dict | None = None

        def gradient_checkpointing_enable(self, **kwargs):
            self.checkpointing = kwargs

        def forward(self, *, input_ids, attention_mask, labels, use_cache):
            assert use_cache is False
            self.shapes.append(tuple(input_ids.shape))
            hidden = self.embed(input_ids) * attention_mask.unsqueeze(-1)
            logits = self.head(hidden.cumsum(dim=1))
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100,
            )
            return SimpleNamespace(loss=loss, logits=logits)

    model = TinyLM()
    records = [
        {"prompt": "<app:generic><ctx>" + "あ" * 400 + "<in>ヨミ<out>", "completion": "読み"},
        {"prompt": "<app:generic><ctx><in>ヨミ<out>", "completion": "読み"},
        {"prompt": "<app:generic><ctx>", "completion": "い" * 300},  # outlier, dropped
    ]
    stats = mt._train_sft_stage(
        model, FakeTokenizer(), records, stage_name="stage1",
        lr_start=1e-3, lr_end=1e-4, batch_size=2, grad_accum=1,
        warmup_ratio=0.03, deadline=time.time() + 60, torch=torch,
    )
    assert model.config.use_cache is False
    assert model.checkpointing == {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
    assert max(shape[-1] for shape in model.shapes) <= mt.MAX_SEQ_LEN
    assert stats["rows"] == 3
    assert stats["trainable_rows"] == 2
    assert stats["max_seq_len"] == mt.MAX_SEQ_LEN
    assert stats["steps"] == 1


def _toy_sft_records() -> list[dict[str, str]]:
    """8 SFT rows -> 4 micro-batches at batch_size=2 (one grad_accum=4 step)."""
    return [{"prompt": f"<app:generic><ctx><in>ヨミ{index}<out>", "completion": "読み"}
            for index in range(8)]


def test_sft_stage_logs_true_1x_loss():
    """The logged loss must be the per-micro-batch mean, not grad_accum times it."""
    torch = pytest.importorskip("torch")
    constant = 2.0

    class ConstantLossLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.zeros(1))
            self.forwards = 0

        def forward(self, *, input_ids, attention_mask, labels, use_cache):
            assert use_cache is False
            self.forwards += 1
            return SimpleNamespace(loss=constant + self.scale.sum() * 0.0)

    model = ConstantLossLM()
    stats = mt._train_sft_stage(
        model, FakeTokenizer(), _toy_sft_records(), stage_name="stage1",
        lr_start=1e-3, lr_end=1e-4, batch_size=2, grad_accum=4,
        warmup_ratio=0.03, deadline=time.time() + 60, torch=torch,
    )
    assert model.forwards == 4
    assert stats["micro_batches"] == 4
    assert stats["steps"] == 1
    # 4 micro-batches of 2.0 average to 2.0; the old bug logged 8.0 here.
    assert stats["final_loss"] == pytest.approx(constant, rel=1e-6)
    assert stats["soft_deadline_reached"] is False


def test_stage_soft_deadline_flushes_pending_gradients_and_returns(monkeypatch):
    """Overrunning the soft cap flushes the partial window instead of raising."""
    torch = pytest.importorskip("torch")

    class GradLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1))
            self.config = SimpleNamespace(use_cache=True)
            self.forwards = 0

        def forward(self, *, input_ids, attention_mask, labels, use_cache):
            assert use_cache is False
            self.forwards += 1
            return SimpleNamespace(loss=self.scale.sum())

    class Clock:
        """Monotonic fake clock: 1001, 1002, 1003 ... on each read."""

        def __init__(self):
            self.now = 1000.0

        def time(self) -> float:
            self.now += 1.0
            return self.now

    model = GradLM()
    monkeypatch.setattr(mt, "time", Clock())
    stats = mt._train_sft_stage(
        model, FakeTokenizer(), _toy_sft_records(), stage_name="stage1",
        lr_start=1e-2, lr_end=1e-3, batch_size=2, grad_accum=4,
        warmup_ratio=0.03, deadline=1002.5, torch=torch,
    )
    # Two clock reads: stage start (1001) and the first micro-batch (1002) pass,
    # the second micro-batch (1003) exceeds 1002.5 and stops the stage cleanly.
    assert model.forwards == 1
    assert stats["micro_batches"] == 1
    assert stats["soft_deadline_reached"] is True
    assert stats["steps"] == 1  # the 1-of-4 partial window was flushed, not dropped
    assert model.scale.item() != pytest.approx(1.0)  # optimizer really stepped
    assert stats["final_loss"] > 0.0


def test_stage_soft_deadline_already_past_returns_with_zero_steps():
    torch = pytest.importorskip("torch")

    class ConstantLossLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.zeros(1))

        def forward(self, **kwargs):  # pragma: no cover - must never run
            raise AssertionError("no micro-batch may run past the soft deadline")

    stats = mt._train_sft_stage(
        ConstantLossLM(), FakeTokenizer(), _toy_sft_records(), stage_name="stage2",
        lr_start=1e-3, lr_end=1e-4, batch_size=2, grad_accum=4,
        warmup_ratio=0.03, deadline=time.time() - 1.0, torch=torch,
    )
    assert stats["steps"] == 0
    assert stats["micro_batches"] == 0
    assert stats["soft_deadline_reached"] is True
    assert stats["final_loss"] == 0.0


def test_grad_checkpointing_can_be_disabled_for_vram_headroom():
    torch = pytest.importorskip("torch")

    class ConstantLossLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=True)
            self.checkpointing: dict | None = None

        def gradient_checkpointing_enable(self, **kwargs):
            self.checkpointing = kwargs

        def forward(self, *, input_ids, attention_mask, labels, use_cache):
            return SimpleNamespace(loss=0.5 + self.scale.sum() * 0.0)

    model = ConstantLossLM()
    stats = mt._train_sft_stage(
        model, FakeTokenizer(), _toy_sft_records()[:2], stage_name="stage1",
        lr_start=1e-3, lr_end=1e-4, batch_size=2, grad_accum=1,
        warmup_ratio=0.03, deadline=time.time() + 60, torch=torch,
        max_seq_len=192, use_grad_checkpointing=False,
    )
    assert model.checkpointing is None  # never enabled: L4 has the VRAM headroom
    assert stats["grad_checkpointing"] is False
    assert stats["max_seq_len"] == 192
    assert model.config.use_cache is False  # KV cache still dropped


def test_gguf_sanity_runs_raw_completion_mode(monkeypatch, tmp_path):
    """``-no-cnv --temp 0`` keeps the KotohaV1 prompt out of the chat template."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    binary = bin_dir / "llama-completion"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        assert kwargs["capture_output"] is True
        assert kwargs["timeout"] == 180
        return SimpleNamespace(stdout=" 夢を叶える", stderr="", returncode=0)

    monkeypatch.setattr(mt, "LLAMA_CPP_BIN", str(bin_dir))
    monkeypatch.setattr(mt.subprocess, "run", fake_run)
    results = mt._run_gguf_sanity(tmp_path / "kotoha-q8.gguf")

    assert len(calls) == len(mt.SANITY_PROMPTS) == len(results)
    for argv, prompt in zip(calls, mt.SANITY_PROMPTS):
        assert argv[0] == str(binary)
        assert "-no-cnv" in argv
        assert argv[argv.index("--temp") + 1] == "0"
        assert argv[argv.index("-n") + 1] == "24"
        assert argv[argv.index("-p") + 1] == prompt
    assert results[0] == {"prompt": mt.SANITY_PROMPTS[0], "output": "夢を叶える", "error": ""}


# --------------------------------------------------------------------------
# Rule 5: Mozc hard-negative harvester
# --------------------------------------------------------------------------


class TestHarvester:
    def test_keep_misconversion(self):
        assert harvest.keep_misconversion("佳苗", "叶え")
        assert not harvest.keep_misconversion("佳苗", "佳苗")
        assert not harvest.keep_misconversion("佳苗", "")

    def test_build_harvest_record(self):
        record = harvest.build_harvest_record(
            "ヨクハナスキカイガナカッタ", "よく話す機会がなかった", "よく話すきかいがなかった",
            left_ctx="この一か月は", source="train_wikipedia.jsonl",
        )
        assert record["chosen"] == "よく話す機会がなかった"
        assert record["rejected"] == "よく話すきかいがなかった"
        assert record["reading"] == "ヨクハナスキカイガナカッタ"
        assert record["left_ctx"] == "この一か月は"
        assert record["source"] == "train_wikipedia.jsonl"

    def test_parse_jsonl_response(self):
        assert harvest.parse_jsonl_response('{"output": "夢を叶える"}')["output"] == "夢を叶える"
        assert harvest.parse_jsonl_response('{"output": "", "error": "boom"}')["error"] == "boom"
        with pytest.raises(ValueError):
            harvest.parse_jsonl_response("")
        with pytest.raises(json.JSONDecodeError):
            harvest.parse_jsonl_response("not json")

    def test_write_and_read_gzip_jsonl(self, tmp_path):
        records = [
            harvest.build_harvest_record("かなえ", "佳苗", "叶え", source="train_wikipedia.jsonl"),
            harvest.build_harvest_record("カナエ", "叶える", "佳苗", source="train_llm-jp-corpus-v3.jsonl"),
        ]
        out = tmp_path / "stage3_hard_negatives.jsonl.gz"
        assert harvest.write_harvest_jsonl(records, out) == 2
        loaded = mt.load_stage3_pairs(out)
        assert [r["chosen"] for r in loaded] == ["佳苗", "叶える"]

    def test_stream_row_parsing(self):
        raw = json.dumps({"input": "ヨミ", "output": "読み", "left_context": None},
                         ensure_ascii=False).encode("utf-8")
        # stream_file_rows needs network; test the line-splitting helper used by it.
        pending = raw + b"\n" + b'{"input": "x"'
        *complete, pending = pending.split(b"\n")
        assert len(complete) == 1
        assert json.loads(complete[0])["input"] == "ヨミ"
        assert pending == b'{"input": "x"'

    def test_hf_headers_token(self):
        assert harvest._hf_headers(None) == {"User-Agent": "kotoha-hard-negative-harvester/1.0"}
        assert harvest._hf_headers("hf_x")["Authorization"] == "Bearer hf_x"

    def test_harvest_with_mock_converter(self, tmp_path):
        # Gold "佳苗" but Mozc top-1 says "叶え" -> kept; gold match -> dropped.
        rows = [
            {"input": "かなえ", "output": "佳苗", "left_context": None},
            {"input": "ゆめをかなえる", "output": "夢を叶える", "left_context": None},
        ]
        harvested = []
        for reading, gold in ((r["input"], r["output"]) for r in rows):
            mozc_top = "叶え" if reading == "かなえ" else "夢を叶える"
            if harvest.keep_misconversion(gold, mozc_top):
                harvested.append(harvest.build_harvest_record(
                    reading, gold, mozc_top, source="mock",
                ))
        assert len(harvested) == 1
        assert harvested[0]["rejected"] == "叶え"
        assert harvested[0]["chosen"] == "佳苗"
        out = tmp_path / "stage3.jsonl.gz"
        assert harvest.write_harvest_jsonl(harvested, out) == 1
        with gzip.open(out, "rt", encoding="utf-8") as handle:
            assert json.loads(handle.readline())["rejected"] == "叶え"

    @pytest.mark.skipif(
        not (KOTOHA_CLI.exists() and MOZC_KDICT.exists()),
        reason="kotoha-cli or mozc.kdict not available",
    )
    def test_real_converter_harvest(self, tmp_path):
        with harvest.KotohaJsonlConverter(MOZC_KDICT, KOTOHA_CLI) as converter:
            top = converter.convert("ゆめをかなえる")
            assert top
            rows = [
                {"input": "ゆめをかなえる", "output": "夢を叶える", "left_context": None},
                {"input": "かなえ", "output": "佳苗", "left_context": None},
            ]
            harvested = []
            for row in rows:
                top = converter.convert(row["input"])
                if harvest.keep_misconversion(row["output"], top):
                    harvested.append(harvest.build_harvest_record(
                        row["input"], row["output"], top, source="real",
                    ))
        assert any(rec["rejected"] != rec["chosen"] for rec in harvested)
        out = tmp_path / "stage3_real.jsonl.gz"
        harvest.write_harvest_jsonl(harvested, out)
        assert mt.load_stage3_pairs(out)


# --------------------------------------------------------------------------
# Preset structure
# --------------------------------------------------------------------------


class TestPresets:
    def test_all_presets_complete(self):
        for name, preset in mt.PRESETS.items():
            missing = [k for k in _REQUIRED if k not in preset]
            assert not missing, f"preset {name!r} missing {missing}"

    def test_proto_400k_matches_spec(self):
        proto = mt.PRESETS["proto_400k"]
        assert proto["stage1_streamed"] == 380_000
        assert proto["stage1_code_mix"] == 20_000
        assert proto["stage2_count"] + proto["stage2_replay"] == 60_000
        assert 15_000 <= proto["stage3_rows"] <= 20_000
        assert proto["stage1_batch"] * proto["stage1_grad_accum"] == 128
        assert proto["stage3_batch"] * proto["stage3_grad_accum"] == 32
        assert proto["timeout"] == 5400
        assert proto["simpo_beta"] == 2.0
        assert proto["simpo_gamma"] == 0.5

    def test_proto_300k_matches_spec(self):
        """Budget-safe L4 preset tuned from the 100.7 rows/s smoke benchmark."""
        proto = mt.PRESETS["proto_300k"]
        assert proto["timeout"] == 2700
        assert proto["max_seq_len"] == 192
        assert proto["use_grad_checkpointing"] is False
        # Stage 1: ~3,900 optimizer steps at effective batch 64.
        assert proto["stage1_streamed"] == 240_000
        assert proto["stage1_code_mix"] == 10_000
        assert proto["stage1_corpus_mix"] == 0.75
        assert proto["stage1_batch"] == 16
        assert proto["stage1_grad_accum"] == 4
        assert proto["stage1_batch"] * proto["stage1_grad_accum"] == 64
        assert proto["stage1_lr_start"] == pytest.approx(2e-4)
        assert proto["stage1_lr_end"] == pytest.approx(1e-5)
        assert proto["stage1_time_cap"] == 1620
        # Stage 2: 6,000 rows per family + 12,000 stage 1 replay.
        assert proto["stage2_count"] == 24_000
        assert proto["stage2_replay"] == 12_000
        assert proto["stage2_batch"] * proto["stage2_grad_accum"] == 64
        assert proto["stage2_lr_start"] == pytest.approx(5e-5)
        assert proto["stage2_lr_end"] == pytest.approx(5e-6)
        assert proto["stage2_time_cap"] == 300
        # Stage 3: SimPO at effective batch 32.
        assert proto["stage3_rows"] == 6_000
        assert proto["stage3_batch"] * proto["stage3_grad_accum"] == 32
        assert proto["stage3_lr_start"] == pytest.approx(1e-5)
        assert proto["stage3_lr_end"] == pytest.approx(1e-6)
        assert proto["stage3_time_cap"] == 300
        assert proto["simpo_beta"] == 2.0
        assert proto["simpo_gamma"] == 0.5
        assert proto["simpo_sft_anchor"] == 0.15
        # Soft caps + model load + GGUF export must stay inside the L4 credit.
        soft_total = sum(proto[f"stage{n}_time_cap"] for n in (1, 2, 3))
        assert soft_total == 2220
        assert soft_total < proto["timeout"]
        budget_usd = proto["timeout"] / 3600.0 * mt.L4_USD_PER_HOUR
        assert budget_usd < 0.69

    def test_smoke_matches_spec(self):
        smoke = mt.PRESETS["smoke"]
        assert smoke["stage1_streamed"] == 3000
        assert smoke["stage2_count"] == 600
        assert smoke["stage3_rows"] == 300
        assert smoke["timeout"] == 1200

    def test_micro_batches_keep_effective_batch_sizes(self):
        """L4-safe micro-batches for the full-budget presets (128 / 128 / 32).

        ``proto_300k`` deliberately differs (16x4 = 64) so 240k rows still fit
        in the ~35 minute L4 window; it is asserted in ``test_proto_300k_matches_spec``.
        """
        for name, preset in mt.PRESETS.items():
            if name == "proto_300k":
                continue
            assert preset["stage1_batch"] == 16, name
            assert preset["stage1_grad_accum"] == 8, name
            assert preset["stage2_batch"] == 16, name
            assert preset["stage2_grad_accum"] == 8, name
            assert preset["stage3_batch"] == 4, name
            assert preset["stage3_grad_accum"] == 8, name
            assert preset["stage1_batch"] * preset["stage1_grad_accum"] == 128, name
            assert preset["stage2_batch"] * preset["stage2_grad_accum"] == 128, name
            assert preset["stage3_batch"] * preset["stage3_grad_accum"] == 32, name
