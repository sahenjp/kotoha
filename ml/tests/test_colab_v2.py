"""Unit tests for the standalone Colab v2 trainer.

Everything here runs offline. The numerical cross-entropy test needs PyTorch and
is skipped where it is missing; every other test exercises pure Python helpers,
the streaming filters, the prefetch queue and the dev-gating logic.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from train import colab_train_kotoha_v2 as ct

ML_ROOT = Path(__file__).resolve().parent.parent
SOURCE_PATH = ML_ROOT / "train" / "colab_train_kotoha_v2.py"


def _source() -> str:
    return SOURCE_PATH.read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# Standalone Colab contract
# --------------------------------------------------------------------------


class TestStandaloneContract:
    def test_source_has_no_home_paths(self):
        text = _source()
        home_marker = "/" + "home/"
        assert home_marker not in text
        assert not re.search(home_marker + r"\w", text)
        assert "Path.home()" not in text

    def test_source_has_no_persistent_storage_sdk(self):
        text = _source()
        assert "modal.Volume" not in text
        assert not re.search(r"modal\s*\.\s*Volume", text)
        assert not re.search(r"\bimport modal\b", text)
        assert "boto3" not in text

    def test_source_imports_nothing_from_the_repo(self):
        text = _source()
        imports = re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][\w.]*)", text, re.M)
        assert "train" not in imports
        assert not [name for name in imports if name.startswith("train.")]
        assert "dataset_builder" not in text
        assert "ML_ROOT" not in text

    def test_defaults_target_the_colab_upload_directory(self):
        assert ct.CONTENT_DIR == Path("/content/kotoha_v2")
        assert ct.BANNED_FILENAME == "banned_strings.json"
        assert ct.STAGE3_FILENAME == "stage3_hard_negatives.jsonl.gz"
        assert ct.BASE_MODEL == "LiquidAI/LFM2-350M-ENJP-MT"
        assert ct.SHARD_FILES == (
            "train_wikipedia.jsonl",
            "train_llm-jp-corpus-v3.jsonl",
        )

    def test_script_has_a_main_guard(self):
        assert 'if __name__ == "__main__":' in _source()
        assert callable(ct.main)

    def test_no_hardcoded_eos_constant(self):
        """The EOS id must come from the tokenizer, never from a literal."""
        text = _source()
        assert not re.search(r"\bEOS(?:_TOKEN)?_ID\s*=\s*\d", text)
        assert not re.search(r"eos_token_id\s*==\s*\d", text)


# --------------------------------------------------------------------------
# KotohaV1 formatting parity with crates/kotoha-neural/src/prompt.rs
# --------------------------------------------------------------------------


class TestKatakanaParity:
    def test_reading_becomes_katakana(self):
        assert ct.hira_to_kata("きょうはいいてんきです") == "キョウハイイテンキデス"

    def test_ascii_and_punctuation_survive(self):
        assert ct.hira_to_kata("えーすいー2.0、です") == "エースイー2.0、デス"

    def test_existing_katakana_and_ascii_are_untouched(self):
        assert ct.hira_to_kata("キョウ") == "キョウ"
        assert ct.hira_to_kata("A-b.2、") == "A-b.2、"

    def test_iteration_marks_shift_like_rust(self):
        assert ct.hira_to_kata("ゝ") == "ヽ"
        assert ct.hira_to_kata("ゞ") == "ヾ"
        assert ct.hira_to_kata("さくらゝ") == "サクラヽ"

    def test_small_kana_shift_into_the_small_katakana_block(self):
        assert ct.hira_to_kata("ぁぃぅぇぉっゃゅょ") == "ァィゥェォッャュョ"
        assert ct.hira_to_kata("\u3041") == "\u30a1"
        assert ct.hira_to_kata("\u3096") == "\u30f6"

    def test_shift_happens_before_nfc_composition(self):
        """``わ`` + dakuten has no precomposed hiragana, so only the shift folds it."""
        assert ct.hira_to_kata("わ\u3099") == "ヷ"
        assert ct.hira_to_kata("か\u3099") == "ガ"

    def test_kata_to_hira_round_trip(self):
        assert ct.kata_to_hira("キョウハ") == "きょうは"
        assert ct.kata_to_hira(ct.hira_to_kata("さくら")) == "さくら"


class TestPromptFormat:
    def test_empty_rag_and_default_domain(self):
        prompt = ct.format_kotoha_prompt(reading="キョウ", left_ctx="天気")
        assert prompt == "<app:generic><ctx>天気<in>キョウ<out>"

    def test_rag_and_domain_are_rendered_in_order(self):
        prompt = ct.format_kotoha_prompt(
            domain="editor", rag="買い物", left_ctx="天気", reading="キョウ",
        )
        assert prompt == "<app:editor><rag:買い物><ctx>天気<in>キョウ<out>"

    def test_empty_domain_falls_back_to_generic_with_rag(self):
        prompt = ct.format_kotoha_prompt(domain="", rag="買い物", reading="キョウ")
        assert prompt == "<app:generic><rag:買い物><ctx><in>キョウ<out>"

    def test_target_is_appended_after_the_out_marker(self):
        prompt = ct.format_kotoha_prompt(reading="キョウ", target="今日")
        assert prompt == "<app:generic><ctx><in>キョウ<out>今日"

    def test_rag_entry_uses_a_hiragana_key(self):
        assert ct.format_rag_entry("カナエ", "佳苗") == "かなえ=佳苗"

    def test_stop_strings_cut_generation_at_the_first_marker(self):
        assert ct.truncate_at_stop("今日は晴れ<|im_end|>次") == "今日は晴れ"
        assert ct.truncate_at_stop("今日は晴れ\n次") == "今日は晴れ"
        assert ct.truncate_at_stop("今日は晴れ") == "今日は晴れ"
        for stop in ct.KOTOHA_STOP_STRINGS:
            assert ct.truncate_at_stop(f"本文{stop}あと") == "本文"


# --------------------------------------------------------------------------
# Zero contamination
# --------------------------------------------------------------------------


AJIMEE_FIXTURE = [
    {
        "context_text": "日本の経済は",
        "input": "セイチョウキョクメンノコト",
        "expected_output": ["成長局面のこと"],
        "original_text": "日本の経済は成長局面のことが多い。",
    },
]
HARD_FIXTURE = [
    {
        "input": "ヨクハナスキカイガナカッタ",
        "expected_output": ["よく話す機会がなかった"],
        "context_text": "この一か月は",
        "history": [],
    },
]


class TestBannedStrings:
    def test_bare_list_is_accepted(self):
        banned = ct.build_banned_strings(["ヨミ", " ヨミ ", "読み"])
        assert banned == frozenset({"ヨミ", "読み"})

    def test_nested_object_is_flattened_and_ints_ignored(self):
        banned = ct.build_banned_strings({
            "count": 1077,
            "ajimee": AJIMEE_FIXTURE[0]["expected_output"],
            "kotoha_hard": {"items": [HARD_FIXTURE[0]["input"]]},
        })
        assert banned == frozenset({"成長局面のこと", "ヨクハナスキカイガナカッタ"})

    def test_empty_set_is_refused(self):
        with pytest.raises(ValueError, match="empty"):
            ct.build_banned_strings([])
        with pytest.raises(ValueError, match="empty"):
            ct.build_banned_strings({"count": 0})

    def test_load_reads_plain_and_gzipped_files(self, tmp_path):
        plain = tmp_path / "banned_strings.json"
        plain.write_text(json.dumps({"strings": ["ヨミ"]}, ensure_ascii=False), encoding="utf-8")
        assert ct.load_banned_strings(plain) == frozenset({"ヨミ"})
        gz = tmp_path / "banned_strings.json.gz"
        with gzip.open(gz, "wt", encoding="utf-8") as handle:
            json.dump(["カナ"], handle, ensure_ascii=False)
        assert ct.load_banned_strings(gz) == frozenset({"カナ"})

    def test_missing_file_is_loud(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="banned string set"):
            ct.load_banned_strings(tmp_path / "nope.json")


class TestContaminationFilter:
    banned = frozenset({"ヨクハナスキカイガナカッタ", "よく話す機会がなかった", "成長局面のこと"})

    def test_reading_match_in_katakana(self):
        assert ct.is_contaminated("ヨクハナスキカイガナカッタ", "別の出力", self.banned)

    def test_reading_match_in_hiragana(self):
        assert ct.is_contaminated("よくはなすきかいがなかった", "別の出力", self.banned)

    def test_output_match(self):
        assert ct.is_contaminated("べつのよみ", "成長局面のこと", self.banned)

    def test_clean_row_passes(self):
        assert not ct.is_contaminated("きょうははれ", "今日は晴れ", self.banned)


def _rows(count: int, *, prefix: str = "あ", ctx_every: int = 2) -> list[dict[str, str]]:
    """Deterministic fake shard rows (alternating with_ctx / no_ctx)."""
    return [
        {
            "input": f"{prefix}{index}のよみ",
            "output": f"読み{index}",
            "left_context": "まえのぶん" if index % ctx_every == 0 else "",
        }
        for index in range(count)
    ]


@pytest.fixture()
def fake_stream(monkeypatch):
    """Patch the HF shard stream with a per-file in-memory shard."""
    payloads: dict[str, list[dict[str, str]]] = {}

    def _stream(file_name: str, **_kwargs):
        yield from payloads.get(file_name, [])

    monkeypatch.setattr(ct, "iter_hf_stream_rows", _stream)
    return payloads


class TestZeroContaminationAcrossStages:
    def test_stage1_drops_contaminated_rows(self, fake_stream):
        clean = _rows(6)
        contaminated = [{
            "input": "ヨクハナスキカイガナカッタ",
            "output": "よく話す機会がなかった",
            "left_context": "",
        }]
        fake_stream[ct.WIKI_FILE] = contaminated + clean
        fake_stream[ct.CORPUS_FILE] = clean
        banned = ct.build_banned_strings([
            "ヨクハナスキカイガナカッタ", "よく話す機会がなかった",
        ])
        stats = ct.StreamStats()
        records = list(ct.iter_stage1_records(
            streamed=12, code_mix=0, banned=banned, stats=stats,
        ))
        assert records, "the stream must still produce clean rows"
        assert stats.contaminated >= 1
        for record in records:
            assert "ヨクハナスキカイガナカッタ" not in record["prompt"]
            assert record["completion"] not in banned

    def test_stage2_synthetic_never_touches_banned_strings(self):
        """Banned register/RAG targets force the generators onto clean rows only."""
        register_targets = [target for _, target in ct.REGISTER_POOL["code"][:2]]
        rag_targets = [row[3] for row in ct.RAG_PROPER_NOUN_POOL[:2]]
        banned = ct.build_banned_strings(register_targets + rag_targets)
        for family in ct.STAGE2_FAMILIES:
            records = list(ct.iter_stage2_synthetic(
                family, 20, seed=11, banned=banned,
            ))
            assert records
            for record in records:
                assert record["completion"] not in banned
                assert not ct.is_contaminated(
                    record["prompt"].rsplit("<in>", 1)[-1].split("<out>")[0],
                    record["completion"],
                    banned,
                )

    def test_stage3_drops_contaminated_pairs(self):
        banned = ct.build_banned_strings(["キョウハハレ", "今日は晴れ"])
        pairs = [
            {"reading": "キョウハハレ", "chosen": "今日は晴れ", "rejected": "京は晴れ"},
            {"reading": "アスハアメ", "chosen": "明日は雨", "rejected": "飛鳥は雨"},
            {"reading": "アサハヤイ", "chosen": "朝は早い", "rejected": "朝は早い"},
        ]
        records = list(ct.iter_stage3_records(pairs, banned=banned))
        assert [record["chosen"] for record in records] == ["明日は雨"]

    def test_dev_rows_are_filtered_before_reservation(self):
        rows = [
            {"input": "ヨクハナスキカイガナカッタ", "output": "よく話す機会がなかった", "left_context": ""},
            {"input": "きれいなはな", "output": "きれいな花", "left_context": "まえ"},
            {"input": "あめのひ", "output": "雨の日", "left_context": ""},
            {"input": "かぜがつよい", "output": "風が強い", "left_context": "まえ"},
        ]
        banned = ct.build_banned_strings(["ヨクハナスキカイガナカッタ"])
        kept = [row for row in rows if not ct.is_contaminated(
            row["input"], row["output"], banned,
        )]
        assert len(kept) == 3
        assert all("ヨクハナスキカイガナカッタ" not in row["input"] for row in kept)


class TestDevReservation:
    def test_dev_500_is_balanced_and_banned_from_training(self, fake_stream, monkeypatch):
        shard = _rows(40)
        fake_stream[ct.WIKI_FILE] = shard
        fake_stream[ct.CORPUS_FILE] = shard
        banned = frozenset({"ヨクハナスキカイガナカッタ"})

        dev_items, keys = ct.reserve_dev_set(banned=banned, per_shard=6)
        assert len(dev_items) == 12  # two shards x six rows
        assert sum(1 for item in dev_items if item["with_ctx"]) == 6
        assert sum(1 for item in dev_items if not item["with_ctx"]) == 6
        assert len(keys) == 12

        stats = ct.StreamStats()
        records = list(ct.iter_stage1_records(
            streamed=30, code_mix=0, banned=banned, held_out_keys=keys, stats=stats,
        ))
        assert stats.held_out > 0, "held-out rows must be skipped, not trained on"
        trained_prompts = {record["prompt"] for record in records}
        assert not trained_prompts & {item["prompt"] for item in dev_items}

    def test_dev_reservation_skips_contaminated_rows(self, fake_stream):
        fake_stream[ct.WIKI_FILE] = [
            {"input": "ヨクハナスキカイガナカッタ", "output": "よく話す機会がなかった", "left_context": "まえ"},
            {"input": "きれいなはな", "output": "きれいな花", "left_context": "まえ"},
            {"input": "あめのひ", "output": "雨の日", "left_context": ""},
        ]
        banned = ct.build_banned_strings(["ヨクハナスキカイガナカッタ"])
        dev_items, keys = ct.reserve_dev_set(
            banned=banned, per_shard=2, files=(ct.WIKI_FILE,),
        )
        assert len(dev_items) == 2
        assert all("ヨクハナスキカイガナカッタ" not in item["prompt"] for item in dev_items)
        assert len(keys) == 2

    def test_stage2_dev_keys_are_excluded_from_training(self):
        banned = frozenset({"ヨクハナスキカイガナカッタ"})
        held_out, keys = ct.reserve_stage2_dev(5, seed=3, banned=banned)
        assert len(held_out) == 5 * len(ct.STAGE2_FAMILIES)
        # Same seed as the dev generator, so the exclusion is what removes them.
        trained = list(ct.iter_stage2_synthetic(
            "retention", 30, seed=3 + 7919, banned=banned, exclude_keys=keys,
        ))
        trained_keys = {ct.dev_key(record["prompt"], record["completion"]) for record in trained}
        assert trained_keys
        assert not trained_keys & keys


# --------------------------------------------------------------------------
# Tokenization contract: dynamic EOS, prompt masking
# --------------------------------------------------------------------------


class FakeTokenizer:
    """1 token per char; ``add_special_tokens=True`` prepends BOS=1."""

    def __init__(self, eos_token_id: int = 2, pad_token_id: int | None = None) -> None:
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.padding_side = "right"

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = [ord(char) for char in text]
        return {"input_ids": ([1] + ids) if add_special_tokens else ids}


class TestDynamicEos:
    @pytest.mark.parametrize("eos_token_id", [2, 7])
    def test_eos_comes_from_the_tokenizer(self, eos_token_id):
        tokenizer = FakeTokenizer(eos_token_id=eos_token_id)
        encoded = ct.encode_sft_example(tokenizer, "<app:generic><ctx><in>ヨミ<out>", "読み")
        assert encoded["labels"][-1] == eos_token_id
        assert encoded["input_ids"][-1] == eos_token_id
        assert ct.resolve_eos_token_id(tokenizer) == eos_token_id

    def test_prompt_positions_are_masked(self):
        tokenizer = FakeTokenizer(eos_token_id=7)
        prompt = "<app:generic><ctx><in>ヨミ<out>"
        encoded = ct.encode_sft_example(tokenizer, prompt, "読み")
        prompt_len = encoded["prompt_len"]
        assert encoded["input_ids"][0] == 1  # BOS from add_special_tokens=True
        assert all(label == -100 for label in encoded["labels"][:prompt_len])
        assert all(label != -100 for label in encoded["labels"][prompt_len:])
        assert encoded["input_ids"] == [1] + [ord(char) for char in prompt] + [
            ord(char) for char in "読み"
        ] + [7]

    def test_missing_eos_raises(self):
        tokenizer = FakeTokenizer()
        tokenizer.eos_token_id = None
        with pytest.raises(ValueError, match="eos_token_id"):
            ct.encode_sft_example(tokenizer, "ヨミ", "読み")


class TestTruncation:
    def test_long_prompt_is_trimmed_from_the_left_keeping_bos_and_completion(self):
        tokenizer = FakeTokenizer(eos_token_id=7)
        prompt = "<app:generic><ctx>" + "あ" * 200 + "<in>キ<out>"
        encoded = ct.encode_sft_example(tokenizer, prompt, "生地")
        truncated = ct.truncate_sft_example(encoded, max_seq_len=40)
        assert truncated is not None
        assert len(truncated["input_ids"]) == 40
        assert truncated["input_ids"][0] == 1
        assert truncated["labels"][-1] == 7
        assert sum(1 for label in truncated["labels"] if label != -100) == len("生地") + 1

    def test_short_example_is_untouched(self):
        tokenizer = FakeTokenizer()
        encoded = ct.encode_sft_example(tokenizer, "ヨミ", "読み")
        assert ct.truncate_sft_example(encoded, max_seq_len=64) is encoded

    def test_completion_longer_than_budget_is_dropped(self):
        tokenizer = FakeTokenizer()
        encoded = ct.encode_sft_example(tokenizer, "<app:generic><in>", "あ" * 50)
        assert ct.truncate_sft_example(encoded, max_seq_len=20) is None


# --------------------------------------------------------------------------
# Completion-only cross entropy: numerical parity with the stock loss
# --------------------------------------------------------------------------


class TestCompletionOnlyCrossEntropy:
    @staticmethod
    def _tiny_model(torch, vocab: int = 64):
        hidden = 16

        class Trunk(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, hidden)
                self.proj = torch.nn.Linear(hidden, hidden)

            def forward(self, input_ids, attention_mask=None, use_cache=False):
                hidden_states = torch.tanh(self.proj(self.embed(input_ids)))
                return SimpleNamespace(last_hidden_state=hidden_states)

        class TinyCausalLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Trunk()
                self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
                self.head_calls = 0

            def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
                import torch.nn.functional as F

                logits = self.lm_head(self.model(input_ids, attention_mask).last_hidden_state)
                loss = F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, vocab),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                return SimpleNamespace(loss=loss, logits=logits)

        return TinyCausalLM()

    def test_matches_the_stock_loss_within_atol(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(0)
        model = self._tiny_model(torch)
        cases = []
        base = torch.randint(0, 64, (4, 11))
        masked_prompt = base.clone()
        masked_prompt[:, :6] = -100
        cases.append(masked_prompt)
        ragged = masked_prompt.clone()
        ragged[1, 9:] = -100  # row shorter than the others
        cases.append(ragged)
        fully_masked_row = masked_prompt.clone()
        fully_masked_row[2, :] = -100  # one row contributes nothing
        cases.append(fully_masked_row)
        for labels in cases:
            input_ids = base.clone()
            attention = torch.ones_like(input_ids)
            ours = float(ct.completion_only_ce_loss(
                model, input_ids, attention, labels,
            ).detach())
            reference = float(model(
                input_ids=input_ids, attention_mask=attention, labels=labels,
            ).loss.detach())
            assert ours == pytest.approx(reference, abs=1e-5, rel=1e-6)

    def test_head_sees_only_completion_positions(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(1)
        model = self._tiny_model(torch)
        seen: list[int] = []
        handle = model.lm_head.register_forward_pre_hook(
            lambda _module, inputs: seen.append(inputs[0].shape[0])
        )
        input_ids = torch.randint(0, 64, (2, 12))
        labels = input_ids.clone()
        labels[:, :10] = -100  # only 2 completion tokens per row survive
        ct.completion_only_ce_loss(model, input_ids, torch.ones_like(input_ids), labels)
        handle.remove()
        # 2 rows x 2 completion tokens = 4 rows through lm_head, vs 2 x 11 = 22.
        assert seen == [4]

    def test_wrapper_without_heads_uses_the_stock_loss(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(2)
        inner = self._tiny_model(torch)

        class Wrapper(torch.nn.Module):
            def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
                return inner(
                    input_ids=input_ids, attention_mask=attention_mask,
                    labels=labels, use_cache=use_cache,
                )

        wrapper = Wrapper()
        input_ids = torch.randint(0, 64, (2, 9))
        labels = input_ids.clone()
        labels[:, :5] = -100
        attention = torch.ones_like(input_ids)
        loss = ct.completion_only_ce_loss(wrapper, input_ids, attention, labels)
        assert torch.isfinite(loss)

    def test_batch_without_completion_raises(self):
        torch = pytest.importorskip("torch")
        model = self._tiny_model(torch)
        input_ids = torch.randint(0, 64, (2, 8))
        labels = torch.full_like(input_ids, -100)
        with pytest.raises(ValueError, match="no completion token"):
            ct.completion_only_ce_loss(model, input_ids, torch.ones_like(input_ids), labels)

    def test_transformer_trunk_and_lm_head_are_detected(self):
        model = SimpleNamespace(
            transformer=SimpleNamespace(name="gpt2-trunk"),
            lm_head=SimpleNamespace(name="lm-head"),
        )
        trunk, head = ct._split_model_head(model)
        assert trunk is model.transformer
        assert head is model.lm_head

    def test_disable_dropout_zeroes_modules_and_hf_config(self, monkeypatch):
        class FakeDropout:
            def __init__(self, p: float):
                self.p = p

        fake_torch = ModuleType("torch")
        fake_torch.nn = SimpleNamespace(Dropout=FakeDropout)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        class DropoutModel:
            def __init__(self):
                self.drop1 = FakeDropout(0.1)
                self.drop2 = FakeDropout(0.2)
                self.config = SimpleNamespace(
                    resid_pdrop=0.1,
                    embd_pdrop=0.1,
                    attn_pdrop=0.1,
                )

            def modules(self):
                return [self, self.drop1, self.drop2]

        model = DropoutModel()
        ct._disable_dropout(model)
        assert model.drop1.p == 0.0
        assert model.drop2.p == 0.0
        assert model.config.resid_pdrop == 0.0
        assert model.config.embd_pdrop == 0.0
        assert model.config.attn_pdrop == 0.0


# --------------------------------------------------------------------------
# Prefetch queue
# --------------------------------------------------------------------------


def _records(count: int) -> list[dict[str, str]]:
    return [
        {
            "prompt": "<app:generic><ctx><in>" + "ア" * (index % 7) + "<out>",
            "completion": "読" * (index % 4 + 1),
        }
        for index in range(count)
    ]


class TestPrefetchBatcher:
    def test_delivers_every_row_in_bounded_micro_batches(self):
        tokenizer = FakeTokenizer()
        batcher = ct.SftBatcher(
            _records(20), tokenizer, micro_batch=4, mega_bucket=8, name="unit",
        )
        batches = list(batcher)
        assert batcher.rows_yielded == 20
        assert sum(len(batch) for batch in batches) == 20
        assert max(len(batch) for batch in batches) <= 4
        for batch in batches:
            for example in batch:
                assert set(example) == {"input_ids", "labels", "prompt_len"}

    def test_queue_is_bounded(self):
        batcher = ct.SftBatcher(
            _records(4), FakeTokenizer(), micro_batch=2, mega_bucket=4,
        )
        assert batcher._queue.maxsize == ct.QUEUE_MAXSIZE
        assert ct.QUEUE_MAXSIZE == 32

    def test_micro_batches_are_length_sorted(self):
        tokenizer = FakeTokenizer()
        batcher = ct.SftBatcher(
            _records(16), tokenizer, micro_batch=4, mega_bucket=16, name="sorted",
        )
        lengths = [[len(example["input_ids"]) for example in batch] for batch in list(batcher)]
        for batch_lengths in lengths:
            assert batch_lengths == sorted(batch_lengths)

    def test_producer_failure_surfaces_in_the_consumer(self):
        def exploding():
            yield _records(1)[0]
            raise RuntimeError("shard died")

        batcher = ct.SftBatcher(exploding(), FakeTokenizer(), micro_batch=1)
        with pytest.raises(RuntimeError, match="shard died"):
            list(batcher)
        batcher.close()

    def test_close_stops_the_producer(self):
        batcher = ct.SftBatcher(
            _records(10_000), FakeTokenizer(), micro_batch=4, mega_bucket=8,
        )
        iterator = iter(batcher)
        assert next(iterator), "the first micro-batch must arrive"
        batcher.close()
        assert batcher._thread is None

    def test_pair_batcher_encodes_both_sides(self):
        tokenizer = FakeTokenizer()
        pairs = [{
            "prompt": "<app:generic><ctx><in>キ<out>",
            "chosen": "生", "rejected": "精算",
        }]
        batches = list(ct.PairBatcher(pairs, tokenizer, micro_batch=2, name="pairs"))
        assert len(batches) == 1
        payload = batches[0][0]
        assert payload["chosen"]["input_ids"] != payload["rejected"]["input_ids"]

    def test_interleave_prefetchers_alternates_and_stops_with_the_primary(self):
        merged = list(ct.interleave_prefetchers(["p1", "p2"], ["s1", "s2", "s3"]))
        assert merged == [
            ("primary", "p1"), ("secondary", "s1"),
            ("primary", "p2"), ("secondary", "s2"),
        ]
        assert list(ct.interleave_prefetchers([], ["s1"])) == []


# --------------------------------------------------------------------------
# Scoring and dev gating
# --------------------------------------------------------------------------


class TestCharacterErrorRate:
    def test_exact_match(self):
        assert ct.char_error_rate("今日は晴れ", "今日は晴れ") == 0.0

    def test_substitution(self):
        assert ct.char_error_rate("abcd", "abxd") == pytest.approx(0.25)

    def test_insertion_and_deletion(self):
        assert ct.char_error_rate("abc", "abcd") == pytest.approx(1 / 3)
        assert ct.char_error_rate("abcd", "abc") == pytest.approx(0.25)

    def test_empty_reference(self):
        assert ct.char_error_rate("", "") == 0.0
        assert ct.char_error_rate("", "あ") == 1.0


class TestDevGate:
    def test_picks_the_higher_accuracy(self):
        winner = ct.select_best_checkpoint({
            "ckpt_stage2": {"acc1": 0.42, "cer": 0.10},
            "ckpt_stage3": {"acc1": 0.47, "cer": 0.12},
        })
        assert winner == "ckpt_stage3"

    def test_keeps_stage2_when_simpo_hurts_accuracy(self):
        winner = ct.select_best_checkpoint({
            "ckpt_stage2": {"acc1": 0.50, "cer": 0.11},
            "ckpt_stage3": {"acc1": 0.48, "cer": 0.09},
        })
        assert winner == "ckpt_stage2"

    def test_ties_break_on_lower_cer(self):
        winner = ct.select_best_checkpoint({
            "ckpt_stage2": {"acc1": 0.50, "cer": 0.20},
            "ckpt_stage3": {"acc1": 0.50, "cer": 0.15},
        })
        assert winner == "ckpt_stage3"

    def test_identical_scores_keep_the_earlier_checkpoint(self):
        winner = ct.select_best_checkpoint({
            "ckpt_stage2": {"acc1": 0.5, "cer": 0.2},
            "ckpt_stage3": {"acc1": 0.5, "cer": 0.2},
        })
        assert winner == "ckpt_stage2"

    def test_empty_metrics_raise(self):
        with pytest.raises(ValueError, match="no checkpoint"):
            ct.select_best_checkpoint({})


class CharTokenizer:
    """Character-level tokenizer with configurable padding for ``evaluate_dev``."""

    def __init__(self, eos_token_id: int = 7) -> None:
        self.eos_token_id = eos_token_id
        self.pad_token_id = 0
        self.padding_side = "right"

    def __call__(self, texts, add_special_tokens=True, return_tensors=None, padding=False):
        import torch

        single = isinstance(texts, str)
        if single:
            texts = [texts]
        sequences = [
            ([1] if add_special_tokens else []) + [ord(char) for char in text]
            for text in texts
        ]
        if return_tensors != "pt":
            return {"input_ids": sequences[0] if single else sequences}
        width = max(len(sequence) for sequence in sequences)
        ids = torch.full((len(sequences), width), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(sequences), width), dtype=torch.long)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
            attention[row, :len(sequence)] = 1
        return {"input_ids": ids, "attention_mask": attention}

    def batch_decode(self, rows, skip_special_tokens=True):
        return ["".join(chr(int(token)) for token in row) for row in rows]


class TestEvaluateDev:
    def test_perfect_generation_scores_one(self):
        torch = pytest.importorskip("torch")
        target = "読み"
        appended = [ord(char) for char in target]

        class EchoModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.training = True

            def generate(self, input_ids, attention_mask=None, **_kwargs):
                extra = torch.tensor(appended, dtype=input_ids.dtype).expand(
                    input_ids.shape[0], len(appended),
                )
                return torch.cat([input_ids, extra], dim=1)

        model = EchoModel()
        items = [
            {"prompt": "<app:generic><ctx><in>ヨミ<out>", "target": target},
            {"prompt": "<app:chat><ctx><in>カナ<out>", "target": target},
        ]
        result = ct.evaluate_dev(model, CharTokenizer(), items, batch_size=2)
        assert result["items"] == 2
        assert result["acc1"] == 1.0
        assert result["cer"] == 0.0
        assert model.training, "evaluate_dev must restore the training mode"

    def test_empty_dev_set_is_zero(self):
        assert ct.evaluate_dev(None, None, [])["items"] == 0

    def test_default_max_new_tokens_allows_longer_wikipedia_targets(self):
        parameter = inspect.signature(ct.evaluate_dev).parameters["max_new_tokens"]
        assert parameter.default == 64


# --------------------------------------------------------------------------
# Streaming helpers
# --------------------------------------------------------------------------


class TestStreamingResilience:
    def test_blank_and_non_object_lines_are_skipped(self):
        assert ct._decode_stream_line(b"   ") is None
        assert ct._decode_stream_line(b"[1, 2]") is None
        assert ct._decode_stream_line('{"input": "あ"}'.encode()) == {"input": "あ"}

    def test_balanced_ctx_rows_alternate(self):
        rows = [
            {"input": "a", "left_context": "x"},
            {"input": "b", "left_context": ""},
            {"input": "c", "left_context": "y"},
            {"input": "d", "left_context": ""},
            {"input": "e", "left_context": ""},
        ]
        balanced = list(ct.iter_balanced_ctx_rows(rows))
        assert sum(1 for row in balanced if row["left_context"]) == 2
        assert len(balanced) == 5

    @staticmethod
    def _fake_httpx(monkeypatch, responses, headers_seen):
        """Serve scripted responses; a chunk that is an Exception is raised mid-stream."""
        import httpx

        class FakeResponse:
            def __init__(self, chunks, status_code):
                self._chunks = chunks
                self.status_code = status_code

            def raise_for_status(self):
                return None

            def iter_bytes(self):
                for chunk in self._chunks:
                    if isinstance(chunk, BaseException):
                        raise chunk
                    yield chunk

        class FakeStream:
            def __init__(self, response):
                self._response = response

            def __enter__(self):
                return self._response

            def __exit__(self, *_exc):
                return False

        queue = list(responses)

        def fake_stream(method, url, headers=None, **_kwargs):
            headers_seen.append(dict(headers or {}))
            chunks, status_code = queue.pop(0)
            if isinstance(chunks, BaseException):
                raise chunks
            return FakeStream(FakeResponse(chunks, status_code))

        monkeypatch.setattr(httpx, "stream", fake_stream)

    def test_range_resume_after_disconnect(self, monkeypatch):
        import httpx

        payload = (
            '{"input": "あい", "output": "愛"}\n'
            '{"input": "かき", "output": "柿"}\n'
        ).encode("utf-8")
        split = payload.index(b"\n") + 1
        headers_seen: list[dict[str, str]] = []
        self._fake_httpx(monkeypatch, [
            ([payload[:split], httpx.ReadError("connection dropped")], 200),
            ([payload[split:]], 206),
        ], headers_seen)
        rows = list(ct.iter_hf_stream_rows(ct.WIKI_FILE, retry_delays=(0.0,)))
        assert [row["output"] for row in rows] == ["愛", "柿"]
        assert headers_seen[0] == {"Accept-Encoding": "identity"}
        assert headers_seen[1]["Range"] == f"bytes={split}-"

    def test_forward_progress_disconnects_do_not_exhaust_retry_budget(self, monkeypatch):
        """Byte progress on every attempt must reset the consecutive-failure count."""
        import httpx

        payload = b"".join(
            f'{{"input": "r{index}", "output": "o{index}"}}\n'.encode()
            for index in range(12)
        )
        responses = []
        position = 0
        for _ in range(11):
            end = position + 17
            responses.append((
                [payload[position:end], httpx.ReadError("dropped")],
                200 if position == 0 else 206,
            ))
            position = end
        responses.append(([payload[position:]], 206))
        headers_seen: list[dict[str, str]] = []
        self._fake_httpx(monkeypatch, responses, headers_seen)

        rows = list(ct.iter_hf_stream_rows(ct.WIKI_FILE, retry_delays=(0.0, 0.0)))

        assert [row["output"] for row in rows] == [f"o{index}" for index in range(12)]
        assert len(headers_seen) == 12
        assert headers_seen[0] == {"Accept-Encoding": "identity"}
        assert [
            headers["Range"] for headers in headers_seen[1:]
        ] == [f"bytes={17 * index}-" for index in range(1, 12)]

    def test_zero_progress_disconnects_still_exhaust_retry_budget_after_progress(
        self, monkeypatch,
    ):
        """Progress resets the budget, but consecutive zero-byte retries still raise."""
        import httpx

        payload = b'{"input": "a", "output": "A"}\n{"input": "b", "output": "B"}\n'
        split = payload.index(b"\n") + 1
        headers_seen: list[dict[str, str]] = []
        self._fake_httpx(monkeypatch, [
            ([payload[:split], httpx.ReadError("dropped")], 200),
            (httpx.ConnectError("no route"), None),
            (httpx.ConnectError("no route"), None),
        ], headers_seen)

        with pytest.raises(httpx.ConnectError):
            list(ct.iter_hf_stream_rows(ct.WIKI_FILE, retry_delays=(0.0,)))

        assert len(headers_seen) == 3
        assert headers_seen[1]["Range"] == f"bytes={split}-"
        assert headers_seen[2]["Range"] == f"bytes={split}-"

    def test_server_ignoring_the_range_does_not_duplicate_rows(self, monkeypatch):
        """A 200 on the retry must skip the bytes we already parsed."""
        import httpx

        payload = (
            b'{"input": "a", "output": "A"}\n'
            b'{"input": "b", "output": "B"}\n'
        )
        split = payload.index(b"\n") + 1
        headers_seen: list[dict[str, str]] = []
        self._fake_httpx(monkeypatch, [
            ([payload[:split], httpx.ReadError("dropped")], 200),
            ([payload], 200),  # range ignored: full body, no 206
        ], headers_seen)
        rows = list(ct.iter_hf_stream_rows(ct.WIKI_FILE, retry_delays=(0.0,)))
        assert [row["output"] for row in rows] == ["A", "B"]

    def test_transient_error_is_retried_and_permanent_error_is_raised(self, monkeypatch):
        import httpx

        headers_seen: list[dict[str, str]] = []
        self._fake_httpx(monkeypatch, [
            (httpx.ConnectError("no route"), None),
            ([b'{"input": "a", "output": "A"}\n'], 206),
        ], headers_seen)
        assert len(list(ct.iter_hf_stream_rows(ct.WIKI_FILE, retry_delays=(0.0,)))) == 1

        self._fake_httpx(
            monkeypatch, [(httpx.ConnectError("no route"), None)] * 2, headers_seen,
        )
        with pytest.raises(httpx.ConnectError):
            list(ct.iter_hf_stream_rows(ct.WIKI_FILE, retry_delays=(0.0,)))


# --------------------------------------------------------------------------
# Presets and budget
# --------------------------------------------------------------------------


class TestPresets:
    def test_every_preset_validates(self):
        for name in ct.PRESETS:
            preset = ct.validate_preset(name)
            assert preset["micro_batch"] * preset["grad_accum"] == ct.TARGET_EFFECTIVE_BATCH

    def test_unknown_preset_is_rejected(self):
        with pytest.raises(ValueError, match="unknown preset"):
            ct.validate_preset("v2_does_not_exist")

    def test_a100_6m_matches_the_spec(self):
        preset = ct.validate_preset("v2_a100_6m")
        assert preset["base_model"] == "LiquidAI/LFM2-350M-ENJP-MT"
        assert preset["max_seq_len"] == 192
        assert preset["micro_batch"] == 64
        assert preset["grad_accum"] == 2
        assert preset["mega_bucket"] == 4096
        # Stage 1: 5.5M streamed + 100k code-mix.
        assert preset["stage1_streamed"] == 5_500_000
        assert preset["stage1_code_mix"] == 100_000
        assert preset["stage1_lr_start"] == pytest.approx(1.5e-4)
        assert preset["stage1_lr_end"] == pytest.approx(1.5e-5)
        assert preset["stage1_eval_every"] == 1_000_000
        assert preset["warmup_ratio"] == pytest.approx(0.02)
        # Stage 2: 400k rows, 80% real replay.
        assert preset["stage2_total"] == 400_000
        assert preset["stage2_replay"] == 320_000
        assert preset["stage2_replay"] / preset["stage2_total"] == pytest.approx(0.8)
        assert preset["stage2_families"] == {
            "retention": 25_000, "interference": 25_000,
            "register": 15_000, "rag": 15_000,
        }
        assert preset["stage2_lr_start"] == pytest.approx(2.5e-5)
        assert preset["stage2_lr_end"] == pytest.approx(2.5e-6)
        # Stage 3: 20k real Mozc pairs at 50/50 with replay.
        assert preset["stage3_pairs"] == 20_000
        assert preset["stage3_replay"] == preset["stage3_pairs"]
        assert preset["stage3_lr_start"] == pytest.approx(3e-6)
        assert preset["stage3_lr_end"] == pytest.approx(3e-7)
        assert preset["simpo_beta"] == pytest.approx(1.0)
        assert preset["simpo_gamma"] == pytest.approx(0.3)
        assert preset["simpo_sft_anchor"] == pytest.approx(0.5)
        # dev_500 = 250 rows per shard x 2 shards.
        assert preset["dev_items_per_shard"] * 2 == 500

    def test_l4_3m_matches_the_spec(self):
        preset = ct.validate_preset("v2_l4_3m")
        assert preset["micro_batch"] == 32
        assert preset["grad_accum"] == 4
        assert preset["stage1_streamed"] == 2_800_000
        assert preset["stage2_total"] == 250_000
        assert preset["stage3_pairs"] == 12_000
        assert sum(preset["stage2_families"].values()) == 50_000

    def test_smoke_matches_the_spec(self):
        preset = ct.validate_preset("v2_smoke")
        assert preset["stage1_streamed"] == 2_000
        assert preset["stage2_total"] == 500
        assert preset["stage3_pairs"] == 200
        assert preset["dev_items_per_shard"] * 2 == 50

    def test_broken_family_quotas_are_rejected(self, monkeypatch):
        broken = json.loads(json.dumps(ct.PRESETS["v2_smoke"]))
        broken["stage2_families"] = {"retention": 1, "interference": 1, "register": 1, "rag": 1}
        monkeypatch.setitem(ct.PRESETS, "broken_families", broken)
        with pytest.raises(ValueError, match="family quotas"):
            ct.validate_preset("broken_families")

    def test_broken_effective_batch_is_rejected(self, monkeypatch):
        broken = json.loads(json.dumps(ct.PRESETS["v2_smoke"]))
        broken["grad_accum"] = 3
        monkeypatch.setitem(ct.PRESETS, "broken_batch", broken)
        with pytest.raises(ValueError, match="effective batch"):
            ct.validate_preset("broken_batch")

    def test_rising_learning_rate_is_rejected(self, monkeypatch):
        broken = json.loads(json.dumps(ct.PRESETS["v2_smoke"]))
        broken["stage1_lr_end"] = 1.0
        monkeypatch.setitem(ct.PRESETS, "broken_lr", broken)
        with pytest.raises(ValueError, match="LR must decay"):
            ct.validate_preset("broken_lr")

    def test_dry_run_plan_resolves_paths_under_the_content_dir(self):
        plan = ct.resolve_plan(ct.build_arg_parser().parse_args(
            ["--dry-run", "--preset", "v2_a100_6m", "--content-dir", "/content/kotoha_v2"],
        ))
        assert plan["banned_path"] == "/content/kotoha_v2/banned_strings.json"
        assert plan["stage3_path"] == "/content/kotoha_v2/stage3_hard_negatives.jsonl.gz"
        assert plan["dev_items"] == 500
        assert plan["effective_batch"] == 128
        assert plan["max_minutes"] == pytest.approx(110.0)


class TestBudget:
    def test_remaining_shrinks_and_export_is_reserved(self):
        budget = ct.Budget(1.0, reserve_minutes=0.2)
        assert budget.remaining() > 0
        assert budget.deadline - budget.train_deadline == pytest.approx(12.0)
        assert budget.stage_deadline(0.5) <= budget.train_deadline + 1e-6

    def test_expired_budget_reports_zero(self):
        budget = ct.Budget(0.0)
        assert budget.expired()
        assert budget.remaining() == 0.0


# --------------------------------------------------------------------------
# Synthetic corpus composition
# --------------------------------------------------------------------------


class TestCorpusComposition:
    def test_stage1_interleaves_code_mix(self, fake_stream):
        fake_stream[ct.WIKI_FILE] = _rows(100)
        fake_stream[ct.CORPUS_FILE] = _rows(100)
        records = list(ct.iter_stage1_records(
            streamed=50, code_mix=5, banned=frozenset(),
        ))
        assert sum(1 for record in records if record["family"] == "code_mix") == 5
        assert sum(1 for record in records if record["family"] == "streamed") == 50
        # Code mix is spread out instead of clustered at the end.
        positions = [
            index for index, record in enumerate(records)
            if record["family"] == "code_mix"
        ]
        assert positions == sorted(positions)
        assert positions[0] == 10, "the first code-mix row lands on the stride"
        assert len(positions) == 5

    def test_stage2_is_eighty_percent_real_replay(self, fake_stream):
        fake_stream[ct.WIKI_FILE] = _rows(200)
        fake_stream[ct.CORPUS_FILE] = _rows(200)
        families = {"retention": 5, "interference": 5, "register": 5, "rag": 5}
        records = list(ct.iter_stage2_records(
            total=120, replay=100, families=families, banned=frozenset(),
        ))
        assert len(records) == 120
        assert sum(1 for record in records if record["family"] == "streamed") == 100
        synthetic = [record for record in records if record["family"] != "streamed"]
        assert len(synthetic) == 20
        assert {record["family"] for record in synthetic} == set(ct.STAGE2_FAMILIES)

    def test_code_mix_records_cover_all_pools(self):
        records = list(ct.build_code_mix_records(300, 5, frozenset()))
        assert len(records) == 300
        assert all(record["prompt"].startswith("<app:code>") for record in records)
        assert any(ascii_word in record["completion"] for record in records
                   for _, ascii_word in ct.CODE_MIX_LOANWORDS)

    def test_synthetic_pools_are_deep_enough(self):
        assert len(ct.NAME_POOL) >= 80, "history retention needs 80+ name variants"
        assert len(ct.RETENTION_FRAMES) >= 8
        assert len(ct.NUMERIC_DATE_POOL) >= 8
        assert set(ct.REGISTER_POOL) == {"code", "chat", "mail", "terminal"}


# --------------------------------------------------------------------------
# GGUF export plumbing (no compiler, no model)
# --------------------------------------------------------------------------


class TestExportPlumbing:
    def test_sanity_prompts_cover_every_domain(self):
        prompts = ct.sanity_prompts()
        assert len(prompts) == 10
        domains = {re.match(r"<app:([^>]*)>", prompt).group(1) for prompt in prompts}
        assert {"generic", "chat", "code", "mail", "terminal"} <= domains
        assert sum(1 for prompt in prompts if "<rag:" in prompt) >= 2

    def test_artifact_sha256_and_metrics_round_trip(self, tmp_path):
        sample = tmp_path / "sample.bin"
        sample.write_bytes(b"kotoha")
        assert ct.file_sha256(sample) == hashlib.sha256(b"kotoha").hexdigest()
        metrics_path = ct.write_metrics(tmp_path / "m.json", {"tag": "v2", "か": 1})
        assert json.loads(metrics_path.read_text(encoding="utf-8"))["か"] == 1

    def test_quantize_names_are_stable(self):
        # The published artifact names are part of the contract with the app.
        names = [f"kotoha-lfm2-350m-{'v2'}-{kind}.gguf" for kind in ("Q4_K_M", "Q8_0")]
        assert names == [
            "kotoha-lfm2-350m-v2-Q4_K_M.gguf",
            "kotoha-lfm2-350m-v2-Q8_0.gguf",
        ]


class TestSubprocessDecoding:
    def test_run_command_replaces_non_utf8_stderr(self):
        proc = ct.run_command([
            sys.executable, "-c",
            "import sys; sys.stderr.buffer.write(b'\\xc4')",
        ])
        assert "\ufffd" in proc.stderr

    def test_run_gguf_sanity_replaces_non_utf8_output_and_error(self, tmp_path):
        binary_dir = tmp_path / "bin"
        binary_dir.mkdir()
        binary = binary_dir / "llama-completion"
        binary.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "sys.stdout.buffer.write(b'out\\xc4')\n"
            "sys.stderr.buffer.write(b'err\\xc4')\n"
            "sys.exit(1)\n",
            encoding="utf-8",
        )
        binary.chmod(0o755)

        results = ct.run_gguf_sanity(
            tmp_path / "model.gguf", binary_dir, prompts=["prompt"], timeout=5.0,
        )
        assert "\ufffd" in results[0]["output"]
        assert "\ufffd" in results[0]["error"]


# --------------------------------------------------------------------------
# Local GPU adaptation and optimizer selection
# --------------------------------------------------------------------------


def _fake_torch_with_vram(vram_gb: float | None, bf16_supported: bool = True):
    """Minimal torch CUDA facade for runtime-config tests (no PyTorch needed)."""
    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return vram_gb is not None

        @staticmethod
        def is_bf16_supported() -> bool:
            return bf16_supported

        @staticmethod
        def get_device_properties(_index: int):
            return SimpleNamespace(total_memory=int(vram_gb * 1e9))

    return SimpleNamespace(cuda=FakeCuda)


def _fake_torch_with_capability(capability: tuple[int, int], bf16_supported: bool):
    """Minimal torch CUDA facade exposing a hardware compute capability."""
    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def is_bf16_supported() -> bool:
            return bf16_supported

        @staticmethod
        def get_device_capability(_index: int) -> tuple[int, int]:
            return capability

    return SimpleNamespace(cuda=FakeCuda)


class TestGpuRuntimeAdaptation:
    def test_a100_class_gpu_keeps_the_preset_shape(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(preset, _fake_torch_with_vram(40.0), None)
        assert config["micro_batch"] == 64
        assert config["grad_accum"] == 2
        assert config["use_grad_checkpointing"] is False
        assert config["optimizer"] == "adamw"
        assert config["vram_gb"] == pytest.approx(40.0)

    def test_l4_class_gpu_caps_micro_batch_and_preserves_effective_batch(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(preset, _fake_torch_with_vram(24.0), None)
        assert config["micro_batch"] == 32
        assert config["grad_accum"] == 4
        assert config["micro_batch"] * config["grad_accum"] == ct.TARGET_EFFECTIVE_BATCH
        assert config["use_grad_checkpointing"] is False
        assert config["optimizer"] == "adamw"

    def test_twelve_gb_boundary_is_medium_not_tiny(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(preset, _fake_torch_with_vram(12.0), None)
        assert config["micro_batch"] == 32
        assert config["grad_accum"] == 4
        assert config["use_grad_checkpointing"] is False
        assert config["optimizer"] == "adamw"

    def test_eight_gb_gpu_enables_checkpointing_and_adamw8bit(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(preset, _fake_torch_with_vram(8.0), None)
        assert config["micro_batch"] == 16
        assert config["grad_accum"] == 8
        assert config["micro_batch"] * config["grad_accum"] == ct.TARGET_EFFECTIVE_BATCH
        assert config["use_grad_checkpointing"] is True
        assert config["optimizer"] == "adamw8bit"

    def test_explicit_micro_batch_is_not_capped_but_accumulation_is_rebalanced(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(preset, _fake_torch_with_vram(8.0), 32)
        assert config["micro_batch"] == 32
        assert config["grad_accum"] == 4
        assert config["use_grad_checkpointing"] is True
        assert config["optimizer"] == "adamw8bit"

    def test_explicit_optimizer_overrides_low_vram_auto_selection(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(
            preset, _fake_torch_with_vram(8.0), None, optimizer="adamw",
        )
        assert config["optimizer"] == "adamw"

    def test_grad_checkpointing_flag_forces_checkpointing_on_large_gpus(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(
            preset, _fake_torch_with_vram(40.0), None, force_grad_checkpointing=True,
        )
        assert config["micro_batch"] == 64
        assert config["grad_accum"] == 2
        assert config["use_grad_checkpointing"] is True

    def test_no_grad_checkpointing_disables_tiny_gpu_auto_checkpointing(self):
        preset = ct.validate_preset("v2_a100_6m")
        config = ct._resolve_gpu_runtime_config(
            preset, _fake_torch_with_vram(8.0), None, disable_grad_checkpointing=True,
        )
        assert config["micro_batch"] == 16
        assert config["use_grad_checkpointing"] is False
        assert config["optimizer"] == "adamw8bit"

    def test_conflicting_checkpointing_overrides_are_rejected(self):
        preset = ct.validate_preset("v2_a100_6m")
        with pytest.raises(ValueError, match="both forced and disabled"):
            ct._resolve_gpu_runtime_config(
                preset, _fake_torch_with_vram(8.0), None,
                force_grad_checkpointing=True, disable_grad_checkpointing=True,
            )


class TestAmpMode:
    def test_cuda_with_bf16_support_uses_the_existing_bf16_path(self):
        assert ct._detect_amp_mode(_fake_torch_with_vram(40.0, bf16_supported=True)) == "bf16"

    def test_tesla_t4_cuda_without_bf16_support_uses_fp16(self):
        assert ct._detect_amp_mode(_fake_torch_with_vram(15.36, bf16_supported=False)) == "fp16"

    def test_hardware_capability_overrides_software_emulated_bf16(self):
        assert ct._detect_amp_mode(_fake_torch_with_capability((7, 5), bf16_supported=True)) == "fp16"
        assert ct._detect_amp_mode(_fake_torch_with_capability((8, 0), bf16_supported=True)) == "bf16"

    def test_cpu_uses_fp32(self):
        assert ct._detect_amp_mode(_fake_torch_with_vram(None)) == "fp32"

    def test_t4_fp16_auto_shape_is_16x8_without_checkpointing(self):
        preset = ct.validate_preset("v2_a100_6m")
        fake_torch = _fake_torch_with_vram(15.36, bf16_supported=False)
        amp_mode = ct._detect_amp_mode(fake_torch)
        config = ct._resolve_gpu_runtime_config(
            preset, fake_torch, None, amp_mode=amp_mode,
        )
        assert amp_mode == "fp16"
        assert config["micro_batch"] == 16
        assert config["grad_accum"] == 8
        assert config["micro_batch"] * config["grad_accum"] == ct.TARGET_EFFECTIVE_BATCH
        assert config["use_grad_checkpointing"] is False
        assert config["optimizer"] == "adamw"
        assert config["amp_mode"] == "fp16"

    def test_training_and_eval_entry_points_expose_amp_mode(self):
        assert inspect.signature(ct.evaluate_dev).parameters["amp_mode"].default == "bf16"
        assert inspect.signature(ct.train_sft_stage).parameters["amp_mode"].default == "bf16"
        assert inspect.signature(ct.train_simpo_stage).parameters["amp_mode"].default == "bf16"


class _FakeParameter:
    def __init__(self, device_type: str):
        self.device = SimpleNamespace(type=device_type)


class _FakeModel:
    def __init__(self, device_type: str = "cpu"):
        self._params = [_FakeParameter(device_type)]

    def parameters(self):
        return iter(self._params)


def _install_fake_torch(monkeypatch):
    calls: list[dict[str, object]] = []

    class FakeAdamW:
        def __init__(self, params, **kwargs):
            self.params = list(params)
            self.kwargs = kwargs
            calls.append(kwargs)

    fake_torch = ModuleType("torch")
    fake_torch.optim = SimpleNamespace(AdamW=FakeAdamW)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    return FakeAdamW, calls


class TestBuildOptimizer:
    def test_adamw8bit_dispatches_to_bitsandbytes_with_training_hyperparams(self, monkeypatch):
        _install_fake_torch(monkeypatch)
        bnb = ModuleType("bitsandbytes")
        bnb_optim = ModuleType("bitsandbytes.optim")
        captured: dict[str, object] = {}

        class FakeAdamW8bit:
            def __init__(self, params, **kwargs):
                captured["params"] = list(params)
                captured["kwargs"] = kwargs

        bnb_optim.AdamW8bit = FakeAdamW8bit
        bnb.optim = bnb_optim
        monkeypatch.setitem(sys.modules, "bitsandbytes", bnb)
        monkeypatch.setitem(sys.modules, "bitsandbytes.optim", bnb_optim)

        optimizer = ct._build_optimizer(_FakeModel("cuda"), 1.5e-4, "adamw8bit")
        assert isinstance(optimizer, FakeAdamW8bit)
        assert captured["kwargs"] == {
            "lr": 1.5e-4,
            "betas": (0.9, 0.95),
            "weight_decay": 0.01,
        }

    def test_adamw8bit_falls_back_to_cpu_adamw_without_bitsandbytes(self, monkeypatch):
        FakeAdamW, calls = _install_fake_torch(monkeypatch)
        monkeypatch.setitem(sys.modules, "bitsandbytes", None)
        monkeypatch.delitem(sys.modules, "bitsandbytes.optim", raising=False)
        messages: list[str] = []
        monkeypatch.setattr(ct, "_LOGGER", messages.append)

        optimizer = ct._build_optimizer(_FakeModel("cpu"), 2.5e-5, "adamw8bit")
        assert isinstance(optimizer, FakeAdamW)
        assert calls[-1]["fused"] is False
        assert calls[-1]["betas"] == (0.9, 0.95)
        assert calls[-1]["weight_decay"] == 0.01
        assert any("bitsandbytes" in message and "falling back" in message for message in messages)

    def test_regular_adamw_uses_fused_only_on_cuda(self, monkeypatch):
        FakeAdamW, calls = _install_fake_torch(monkeypatch)
        cpu_optimizer = ct._build_optimizer(_FakeModel("cpu"), 1e-4, "adamw")
        cuda_optimizer = ct._build_optimizer(_FakeModel("cuda"), 1e-4, "adamw")
        assert isinstance(cpu_optimizer, FakeAdamW)
        assert isinstance(cuda_optimizer, FakeAdamW)
        assert calls[0]["fused"] is False
        assert calls[1]["fused"] is True

    def test_training_loops_route_through_the_optimizer_factory(self):
        source = _source()
        assert source.count("optimizer = _build_optimizer(model, lr_start, optimizer_kind)") == 2


class TestFp32CpuTrainingLoops:
    """Small CPU smoke tests for the explicit non-autocast precision path."""

    @staticmethod
    def _tokenizer_and_model(torch):
        tokenizer = CharTokenizer()
        model = TestCompletionOnlyCrossEntropy._tiny_model(torch, vocab=256)
        return tokenizer, model

    def test_train_sft_stage_accepts_fp32_on_cpu(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(3)
        tokenizer, model = self._tokenizer_and_model(torch)
        records = [
            {"prompt": "p", "completion": "x"},
            {"prompt": "q", "completion": "y"},
        ]
        stats = ct.train_sft_stage(
            model, tokenizer, records,
            stage_name="cpu-fp32-smoke",
            planned_rows=len(records),
            lr_start=1e-3,
            lr_end=1e-4,
            micro_batch=1,
            grad_accum=1,
            warmup_ratio=0.0,
            deadline=1e12,
            max_seq_len=32,
            amp_mode="fp32",
        )
        assert stats["rows_seen"] == len(records)
        assert stats["steps"] == len(records)
        assert stats["final_loss"] == pytest.approx(stats["final_loss"])

    def test_train_simpo_stage_accepts_fp32_on_cpu(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(4)
        tokenizer, model = self._tokenizer_and_model(torch)
        pairs = [{"prompt": "p", "chosen": "x", "rejected": "y"}]
        replay = [{"prompt": "r", "completion": "z"}]
        stats = ct.train_simpo_stage(
            model, tokenizer, pairs, replay,
            planned_rows=2,
            lr_start=1e-3,
            lr_end=1e-4,
            micro_batch=1,
            grad_accum=1,
            warmup_ratio=0.0,
            deadline=1e12,
            beta=10.0,
            gamma=0.5,
            sft_anchor=0.1,
            max_seq_len=32,
            amp_mode="fp32",
        )
        assert stats["pairs_scored"] == 1
        assert stats["replay_rows_scored"] == 1
        assert stats["steps"] == 2
        assert stats["final_loss"] == pytest.approx(stats["final_loss"])


# --------------------------------------------------------------------------
# CLI overrides
# --------------------------------------------------------------------------


class TestCliOverrides:
    def test_stage1_rows_optimizer_and_checkpointing_are_in_the_plan(self):
        args = ct.build_arg_parser().parse_args([
            "--dry-run", "--preset", "v2_smoke", "--stage1-rows", "1234",
            "--optimizer", "adamw8bit", "--grad-checkpointing",
        ])
        plan = ct.resolve_plan(args)
        assert plan["stage1"]["streamed"] == 1234
        assert plan["optimizer"] == "adamw8bit"
        assert plan["grad_checkpointing"] is True

    def test_stage1_rows_defaults_to_the_preset(self):
        args = ct.build_arg_parser().parse_args(["--dry-run", "--preset", "v2_smoke"])
        plan = ct.resolve_plan(args)
        assert plan["stage1"]["streamed"] == 2_000
        assert plan["optimizer"] == "auto"
        assert plan["grad_checkpointing"] is False
        assert plan["no_grad_checkpointing"] is False
        assert plan["stage1"]["eval_every_rows"] == 1_000

    def test_no_grad_checkpointing_and_stage1_eval_every_are_in_the_plan(self):
        args = ct.build_arg_parser().parse_args([
            "--dry-run", "--preset", "v2_smoke",
            "--no-grad-checkpointing", "--stage1-eval-every", "250",
        ])
        plan = ct.resolve_plan(args)
        assert plan["grad_checkpointing"] is False
        assert plan["no_grad_checkpointing"] is True
        assert plan["stage1"]["eval_every_rows"] == 250

    def test_grad_checkpointing_flags_are_mutually_exclusive(self):
        with pytest.raises(SystemExit):
            ct.build_arg_parser().parse_args([
                "--grad-checkpointing", "--no-grad-checkpointing",
            ])


# --------------------------------------------------------------------------
# llama.cpp location and local fast path
# --------------------------------------------------------------------------


class TestLlamaCppResolution:
    def test_environment_override_wins(self, monkeypatch, tmp_path):
        override = tmp_path / "custom-llama"
        monkeypatch.setenv("LLAMA_CPP_DIR", str(override))
        assert ct.resolve_llama_cpp_dir(tmp_path / "work") == override

    def test_local_fallback_uses_workdir_when_content_is_unwritable(self, monkeypatch, tmp_path):
        monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
        monkeypatch.setattr(ct.os, "access", lambda _path, _mode: False)
        workdir = tmp_path / "work"
        assert ct.resolve_llama_cpp_dir(workdir) == workdir / "llama.cpp"

    def test_convert_uses_the_resolved_workdir_checkout(self, monkeypatch, tmp_path):
        monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
        monkeypatch.setattr(ct.os, "access", lambda _path, _mode: False)
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        workdir = tmp_path / "work"
        commands: list[list[str]] = []

        def fake_run(command, **_kwargs):
            commands.append([str(part) for part in command])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(ct, "run_command", fake_run)
        ct.convert_to_gguf_f16(model_dir, workdir)
        assert commands
        expected_script = workdir / "llama.cpp" / "convert_hf_to_gguf.py"
        assert commands[0][1] == str(expected_script)
        assert "/content/llama.cpp" not in commands[0][1]

    def test_kotoha_v1_conversion_invokes_the_converter_script_directly(
        self, monkeypatch, tmp_path,
    ):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        workdir = tmp_path / "work"
        commands: list[list[str]] = []

        def fake_run(command, **_kwargs):
            commands.append([str(part) for part in command])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(ct, "run_command", fake_run)
        ct.convert_to_gguf_f16(
            model_dir, workdir, prompt_style=ct.PROMPT_STYLE_KOTOHA_V1,
        )
        assert len(commands) == 1
        command = commands[0]
        assert command[0] == sys.executable
        assert command[1].endswith("convert_hf_to_gguf.py")
        assert command[2:] == [
            str(model_dir), "--outfile", str(workdir / "kotoha-lfm2-350m-v2-f16.gguf"),
            "--outtype", "f16",
        ]

    def test_zenz_kotoha_conversion_uses_the_gpt2_fallback_wrapper(
        self, monkeypatch, tmp_path,
    ):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}", encoding="utf-8")
        workdir = tmp_path / "work"
        commands: list[list[str]] = []

        def fake_run(command, **_kwargs):
            commands.append([str(part) for part in command])
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr(ct, "run_command", fake_run)
        ct.convert_to_gguf_f16(
            model_dir, workdir, prompt_style=ct.PROMPT_STYLE_ZENZ_KOTOHA,
        )
        assert len(commands) == 1
        command = commands[0]
        assert command[:2] == [sys.executable, "-c"]
        assert len(command) == 3
        wrapper = command[2]
        assert 'sys.path[:0] = [str(root), str(root / "gguf-py")]' in wrapper
        assert "except NotImplementedError:" in wrapper
        assert 'return "gpt-2"' in wrapper
        assert (
            'sys.argv = ["convert_hf_to_gguf.py", str(model_dir), "--outfile", '
            'str(out), "--outtype", "f16"]'
        ) in wrapper
        assert "convert_hf_to_gguf.main()" in wrapper
        assert str(model_dir) in wrapper
        assert str(workdir / "kotoha-lfm2-350m-v2-f16.gguf") in wrapper

    def test_gpt2_fallback_preserves_recognized_values_and_other_errors(self):
        assert ct.gpt2_pre_tokenizer_fallback(lambda: "qwen2") == "qwen2"

        def unrecognized() -> str:
            raise NotImplementedError("BPE pre-tokenizer was not recognized")

        assert ct.gpt2_pre_tokenizer_fallback(unrecognized) == "gpt-2"

        def broken() -> str:
            raise ValueError("tokenizer file is malformed")

        with pytest.raises(ValueError, match="malformed"):
            ct.gpt2_pre_tokenizer_fallback(broken)

    def test_export_passes_the_resolved_checkout_dir_to_the_converter(
        self, monkeypatch, tmp_path,
    ):
        root = tmp_path / "resolved-llama.cpp"
        monkeypatch.setenv("LLAMA_CPP_DIR", str(root))
        model_dir = tmp_path / "model"
        workdir = tmp_path / "work"
        out_dir = tmp_path / "out"
        model_dir.mkdir()
        binary_dir = tmp_path / "bin"
        captured: dict[str, object] = {}

        monkeypatch.setattr(ct, "ensure_llama_cpp", lambda _workdir: binary_dir)

        def fake_convert(model, work, llama_cpp_dir):
            captured["model"] = model
            captured["workdir"] = work
            captured["llama_cpp_dir"] = llama_cpp_dir
            return workdir / "model-f16.gguf"

        def fake_quantize(_binary_dir, _source, out, _qtype):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"gguf")
            return out

        monkeypatch.setattr(ct, "convert_to_gguf_f16", fake_convert)
        monkeypatch.setattr(ct, "quantize_gguf", fake_quantize)
        monkeypatch.setattr(ct, "run_gguf_sanity", lambda *_args, **_kwargs: [])

        result = ct.export_gguf(model_dir, workdir, out_dir)
        assert captured["llama_cpp_dir"] == root
        assert captured["model"] == model_dir
        assert captured["workdir"] == workdir
        assert set(result["quants"]) == {"Q4_K_M", "Q8_0"}

    def test_system_binaries_fast_path_skips_cmake_and_clone_when_script_exists(
        self, monkeypatch, tmp_path,
    ):
        root = tmp_path / "llama.cpp"
        root.mkdir()
        (root / "convert_hf_to_gguf.py").write_text("# converter\n", encoding="utf-8")
        monkeypatch.setenv("LLAMA_CPP_DIR", str(root))
        binary_dir = tmp_path / "system-bin"
        binary_dir.mkdir()
        monkeypatch.setattr(
            ct.shutil, "which",
            lambda name: str(binary_dir / name)
            if name in {"llama-quantize", "llama-completion"} else None,
        )
        commands: list[list[str]] = []
        monkeypatch.setattr(
            ct, "run_command",
            lambda command, **_: commands.append([str(part) for part in command]),
        )

        assert ct.ensure_llama_cpp(tmp_path / "work") == binary_dir
        assert commands == []

    def test_system_binaries_fast_path_shallow_clones_only_missing_converter(
        self, monkeypatch, tmp_path,
    ):
        root = tmp_path / "llama.cpp"
        monkeypatch.setenv("LLAMA_CPP_DIR", str(root))
        binary_dir = tmp_path / "system-bin"
        binary_dir.mkdir()
        monkeypatch.setattr(
            ct.shutil, "which",
            lambda name: str(binary_dir / name)
            if name in {"llama-quantize", "llama-completion"} else None,
        )
        commands: list[list[str]] = []
        monkeypatch.setattr(
            ct, "run_command",
            lambda command, **_: commands.append([str(part) for part in command]),
        )

        assert ct.ensure_llama_cpp(tmp_path / "work") == binary_dir
        assert len(commands) == 1
        assert commands[0][:3] == ["git", "clone", "--depth"]
        assert str(root) in commands[0]
        assert all("cmake" not in command[0] for command in commands)

    def test_without_system_binaries_cmake_build_is_kept(self, monkeypatch, tmp_path):
        root = tmp_path / "llama.cpp"
        (root / ".git").mkdir(parents=True)
        monkeypatch.setenv("LLAMA_CPP_DIR", str(root))
        monkeypatch.setattr(ct.shutil, "which", lambda _name: None)
        commands: list[list[str]] = []
        monkeypatch.setattr(
            ct, "run_command",
            lambda command, **_: commands.append([str(part) for part in command]),
        )

        assert ct.ensure_llama_cpp(tmp_path / "work") == root / "build" / "bin"
        cmake_commands = [command for command in commands if command[0] == "cmake"]
        assert len(cmake_commands) == 2
        assert cmake_commands[0][1:3] == ["-S", str(root)]
        assert "llama-quantize" in cmake_commands[1]


# --------------------------------------------------------------------------
# Zenz-Kotoha continual fine-tuning additions
# --------------------------------------------------------------------------


class TestZenzKotohaPromptFormat:
    def test_context_marker_is_always_present_without_metadata(self):
        prompt = ct.format_kotoha_prompt(
            reading="キョウ", prompt_style=ct.PROMPT_STYLE_ZENZ_KOTOHA,
        )
        assert prompt == "\uEE02\uEE00キョウ\uEE01"

    def test_left_context_uses_native_private_use_markers(self):
        prompt = ct.format_kotoha_prompt(
            reading="キョウ", left_ctx="昨日は雨", prompt_style="zenz-kotoha",
        )
        assert prompt == "\uEE02昨日は雨\uEE00キョウ\uEE01"

    def test_non_generic_domain_and_rag_are_encoded_as_metadata(self):
        prompt = ct.format_kotoha_prompt(
            domain="chat", rag="かなえ=佳苗", left_ctx="昨日", reading="キョウ",
            prompt_style="zenz-kotoha",
        )
        assert prompt == "\uEE03app=chat;rag=かなえ=佳苗\uEE02昨日\uEE00キョウ\uEE01"

    def test_generic_domain_is_omitted_from_metadata(self):
        prompt = ct.format_kotoha_prompt(
            domain="generic", rag="かなえ=佳苗", reading="キョウ",
            prompt_style="zenz-kotoha",
        )
        assert prompt == "\uEE03rag=かなえ=佳苗\uEE02\uEE00キョウ\uEE01"

    def test_target_is_appended_after_the_output_marker(self):
        prompt = ct.format_kotoha_prompt(
            reading="キョウ", target="今日", prompt_style="zenz-kotoha",
        )
        assert prompt == "\uEE02\uEE00キョウ\uEE01今日"

    def test_zenz_stop_strings_cut_control_tokens_newline_and_eos_text(self):
        for stop in ("\uEE00", "\uEE01", "\uEE02", "\n", "</s>"):
            assert ct.truncate_at_stop(f"今日{stop}次", "zenz-kotoha") == "今日"
        assert ct.prompt_adds_bos("zenz-kotoha") is False
        assert ct.prompt_adds_bos("kotoha-v1") is True

    def test_zenz_tokenization_does_not_inject_bos_but_appends_explicit_eos(self):
        tokenizer = FakeTokenizer(eos_token_id=9)
        prompt = "\uEE02\uEE00キョウ\uEE01"
        encoded = ct.encode_sft_example(
            tokenizer, prompt, "今日", prompt_style="zenz-kotoha",
        )
        assert encoded["input_ids"] == [ord(char) for char in prompt + "今日"] + [9]
        assert encoded["input_ids"][0] != 1
        assert encoded["labels"][-1] == 9

    def test_streamed_and_stage3_records_follow_the_selected_style(self):
        streamed = ct.record_from_row(
            {"input": "きょう", "output": "今日", "left_context": "昨日"},
            banned=frozenset(), prompt_style="zenz-kotoha",
        )
        assert streamed is not None
        assert streamed["prompt"] == "\uEE02昨日\uEE00キョウ\uEE01"
        pair = next(ct.iter_stage3_records(
            [{"reading": "きょう", "chosen": "今日", "rejected": "教訓", "left_ctx": "昨日"}],
            banned=frozenset(), prompt_style="zenz-kotoha",
        ))
        assert pair["prompt"] == "\uEE02昨日\uEE00キョウ\uEE01"


class TestUltraL4Preset:
    def test_ultra_l4_600k_matches_the_continual_ft_spec(self):
        preset = ct.validate_preset("ultra_l4_600k")
        assert preset["base_model"] == "Miwa-Keita/zenz-v2.5-medium"
        assert preset["prompt_style"] == "zenz-kotoha"
        assert preset["max_seq_len"] == 256
        assert preset["micro_batch"] == 32
        assert preset["grad_accum"] == 4
        assert preset["mega_bucket"] == 4096
        assert preset["stage1_streamed"] == 240_000
        assert preset["stage1_code_mix"] == 40_000
        assert preset["stage1_lr_start"] == pytest.approx(2e-5)
        assert preset["stage1_lr_end"] == pytest.approx(5e-6)
        assert preset["stage1_eval_every"] == 140_000
        assert preset["stage2_total"] == 200_000
        assert preset["stage2_replay"] == 150_000
        assert preset["stage2_families"] == {
            "retention": 12_500, "interference": 12_500,
            "register": 12_500, "rag": 12_500,
        }
        assert preset["stage2_lr_start"] == pytest.approx(1e-5)
        assert preset["stage2_lr_end"] == pytest.approx(2e-6)
        assert preset["stage3_pairs"] == 12_000
        assert preset["stage3_replay"] == 12_000
        assert preset["stage3_lr_start"] == pytest.approx(2e-6)
        assert preset["stage3_lr_end"] == pytest.approx(2e-7)
        assert preset["dev_items_per_shard"] == 250

    def test_ultra_plan_uses_zenz_by_default_and_cli_can_override_it(self):
        default_plan = ct.resolve_plan(ct.build_arg_parser().parse_args([
            "--dry-run", "--preset", "ultra_l4_600k",
        ]))
        assert default_plan["prompt_style"] == "zenz-kotoha"
        override_plan = ct.resolve_plan(ct.build_arg_parser().parse_args([
            "--dry-run", "--preset", "ultra_l4_600k", "--prompt-style", "kotoha-v1",
        ]))
        assert override_plan["prompt_style"] == "kotoha-v1"
        v2_plan = ct.resolve_plan(ct.build_arg_parser().parse_args([
            "--dry-run", "--preset", "v2_smoke",
        ]))
        assert v2_plan["prompt_style"] == "kotoha-v1"

    def test_train_and_export_disables_dropout_before_zenz_training(
        self, monkeypatch, tmp_path,
    ):
        transformers = ModuleType("transformers")
        tokenizer = SimpleNamespace(
            pad_token_id=None,
            eos_token="</s>",
            eos_token_id=2,
            bos_token_id=None,
        )
        transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda _base: tokenizer)
        transformers.AutoModelForCausalLM = object()
        monkeypatch.setitem(sys.modules, "transformers", transformers)

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return False

        fake_torch = SimpleNamespace(cuda=FakeCuda, float32=object())
        model = SimpleNamespace()
        model.to = lambda _device: model
        monkeypatch.setattr(ct, "_setup_runtime", lambda _seed: fake_torch)
        monkeypatch.setattr(ct, "_detect_amp_mode", lambda _torch: "fp32")
        monkeypatch.setattr(
            ct, "_resolve_gpu_runtime_config",
            lambda *_args, **_kwargs: {
                "micro_batch": 32,
                "grad_accum": 4,
                "optimizer": "adamw",
                "use_grad_checkpointing": False,
            },
        )
        monkeypatch.setattr(
            ct, "_from_pretrained_with_dtype",
            lambda *_args, **_kwargs: model,
        )
        disabled: list[object] = []
        monkeypatch.setattr(ct, "_disable_dropout", disabled.append)

        def stop_after_wiring(**_kwargs):
            raise RuntimeError("stop after wiring")

        monkeypatch.setattr(ct, "reserve_dev_set", stop_after_wiring)
        messages: list[str] = []
        with pytest.raises(RuntimeError, match="stop after wiring"):
            ct.train_and_export(
                preset_name="ultra_l4_600k",
                banned=frozenset(),
                stage3_pairs=[],
                out_dir=tmp_path / "out",
                work_dir=tmp_path / "work",
                log=messages.append,
            )
        assert disabled == [model]
        assert "zero-dropout enabled for zenz-kotoha continual fine-tuning" in messages


class TestStage3VramGuard:
    def test_twenty_four_gb_halves_micro_batch_and_enables_checkpointing(self):
        assert ct._stage3_simpo_vram_shape(32, 4, False, 24.0) == (16, 8, True, True)

    def test_twenty_eight_gb_boundary_applies_and_large_gpu_does_not(self):
        assert ct._stage3_simpo_vram_shape(32, 4, False, 28.0) == (16, 8, True, True)
        assert ct._stage3_simpo_vram_shape(32, 4, False, 28.1) == (32, 4, False, False)

    def test_no_grad_checkpointing_disables_only_stage3_checkpointing(self):
        assert ct._stage3_simpo_vram_shape(
            32, 4, False, 24.0, disable_grad_checkpointing=True,
        ) == (16, 8, False, True)

    def test_training_stage_applies_the_guard_before_batching(self):
        source = _source()
        assert "_stage3_simpo_vram_shape(" in source
        assert "disable_grad_checkpointing=disable_grad_checkpointing" in source
        assert '"stage3_vram_guard": stage3_vram_guard' in source
        assert '"stage3_micro_batch": micro_batch' in source
        assert '"stage3_grad_accum": grad_accum' in source


class TestZenzArtifactNames:
    def test_output_stem_follows_the_prompt_family(self):
        assert ct.gguf_output_stem("v3", "zenz-kotoha") == "kotoha-ultra-310m-v3"
        assert ct.gguf_output_stem("v2", "kotoha-v1") == "kotoha-lfm2-350m-v2"

    def test_export_quantized_filenames_use_the_ultra_stem(self, monkeypatch, tmp_path):
        model_dir = tmp_path / "model"
        workdir = tmp_path / "work"
        out_dir = tmp_path / "out"
        model_dir.mkdir()
        binary_dir = tmp_path / "bin"
        quantized: list[Path] = []
        sanity_kwargs: dict[str, object] = {}

        monkeypatch.setattr(ct, "ensure_llama_cpp", lambda _workdir: binary_dir)
        monkeypatch.setattr(
            ct, "convert_to_gguf_f16",
            lambda *_args, **_kwargs: workdir / "model-f16.gguf",
        )

        def fake_quantize(_binary_dir, _source, out, _qtype):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"gguf")
            quantized.append(out)
            return out

        def fake_sanity(*_args, **kwargs):
            sanity_kwargs.update(kwargs)
            return []

        monkeypatch.setattr(ct, "quantize_gguf", fake_quantize)
        monkeypatch.setattr(ct, "run_gguf_sanity", fake_sanity)
        result = ct.export_gguf(
            model_dir, workdir, out_dir, tag="v3", prompt_style="zenz-kotoha",
        )
        assert [path.name for path in quantized] == [
            "kotoha-ultra-310m-v3-Q4_K_M.gguf",
            "kotoha-ultra-310m-v3-Q8_0.gguf",
        ]
        assert result["quants"]["Q4_K_M"]["filename"] == "kotoha-ultra-310m-v3-Q4_K_M.gguf"
        assert sanity_kwargs["prompt_style"] == "zenz-kotoha"

    def test_zenz_sanity_prompts_use_private_use_markers(self):
        prompts = ct.sanity_prompts("zenz-kotoha")
        assert len(prompts) == 10
        assert all("\uEE02" in prompt and "\uEE00" in prompt and "\uEE01" in prompt
                   for prompt in prompts)
        assert not any(prompt.startswith("<app:") for prompt in prompts)
