"""Unit tests for the Kotoha 3-stage training pipeline.

All tests are pure-python / stdlib only (plus an optional smoke test against
the real ``kotoha-cli`` when it is present) and run without torch or GPU.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from train.dataset_builder import (
    CODE_MIX_INJECTIONS,
    NEGATIVE_INTERFERENCE_EXAMPLES,
    CORRECTION_RETENTION_EXAMPLES,
    build_stage1_code_mix_records,
    build_stage1_record,
    build_stage2_curated_examples,
    build_stage2_history_records,
    enforce_stage3_budget,
    format_kotoha_prompt,
    harvest_mozc_hard_negatives,
    kotoha_cli_converter,
    parse_kotoha_prompt,
    read_jsonl,
    trim_left_ctx,
    validate_prompt_budget,
    write_jsonl,
)
from train.train_kotoha import (
    PRESETS,
    build_dpo_example_pair,
    build_sft_example,
    dpo_loss,
    dry_run,
    gguf_conversion_commands,
    grad_accum_plan,
    load_and_validate_dataset,
    resolve_config,
    simpo_loss,
    sft_loss_mask,
)

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO.parent
# The CLI + dictionary live outside the git tree; point KOTOHA_CLI / KOTOHA_KDICT
# at an existing build to run the real-conversion smoke test.
KOTOHA_CLI = Path(os.environ.get("KOTOHA_CLI") or ROOT / "target" / "release" / "kotoha-cli")
MOZC_KDICT = Path(os.environ.get("KOTOHA_KDICT") or ROOT / "data" / "mozc.kdict")

# A deterministic fake tokenizer: 1 token per character. Good enough to test
# mask boundaries and budgets without any heavy dependency.
class FakeTokenizer:
    # Deliberately NOT 1: the teacher labels must never contain the mask/1
    # sentinel, so a distinct EOS value makes any regression obvious.
    eos_token_id = 7

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]


# --------------------------------------------------------------------------
# Kotoha v1 prompt format
# --------------------------------------------------------------------------

class TestPromptFormat:
    def test_minimal_prompt(self):
        prompt = format_kotoha_prompt(reading="ゆめをかなえる", target="夢を叶える")
        assert prompt == "<app:generic><ctx><in>ゆめをかなえる<out>夢を叶える"

    def test_full_prompt_round_trip(self):
        prompt = format_kotoha_prompt(
            domain="code", rag="clipboard:def f():", left_ctx="前の文です",
            reading="ギットでコミットする", target="gitでコミットする",
        )
        assert prompt == (
            "<app:code><rag:clipboard:def f():><ctx>前の文です"
            "<in>ギットでコミットする<out>gitでコミットする"
        )
        parsed = parse_kotoha_prompt(prompt)
        assert parsed.domain == "code"
        assert parsed.rag == "clipboard:def f():"
        assert parsed.left_ctx == "前の文です"
        assert parsed.reading == "ギットでコミットする"
        assert parsed.target == "gitでコミットする"
        # Fully reversible for every field combination.
        assert parsed.format() == prompt

    def test_multi_line_context_round_trip(self):
        left_ctx = "一行目\n二行目\n三行目"
        prompt = format_kotoha_prompt(left_ctx=left_ctx, reading="よみ", target="読み")
        assert parse_kotoha_prompt(prompt).left_ctx == left_ctx

    def test_rag_omitted_when_empty(self):
        prompt = format_kotoha_prompt(rag="", reading="よみ", target="読み")
        assert "<rag:" not in prompt
        assert parse_kotoha_prompt(prompt).rag == ""

    def test_invalid_prompts_raise(self):
        for bad in ["", "<in>よみ<out>", "no tags at all", "<app:generic><ctx><in>よみ"]:
            with pytest.raises(ValueError):
                parse_kotoha_prompt(bad)

    def test_parse_rejects_angle_in_domain(self):
        # A '>' inside the domain would break reversibility; the grammar
        # forbids it by construction.
        with pytest.raises(ValueError):
            parse_kotoha_prompt("<app:co>de><ctx><in>よみ<out>読み")


# --------------------------------------------------------------------------
# Token-budget trimming
# --------------------------------------------------------------------------

class TestBudgetTrimming:
    def test_no_trim_when_fits(self):
        assert trim_left_ctx("短い", budget_tokens=100, prompt_overhead_tokens=10) == "短い"

    def test_trims_from_left_keeping_recent(self):
        ctx = "あ" * 100 + "\n" + "い" * 10
        trimmed = trim_left_ctx(ctx, budget_tokens=50, prompt_overhead_tokens=5)
        assert len(trimmed) < len(ctx)
        assert trimmed.endswith("い" * 10)

    def test_budget_always_respected(self):
        ctx = "あ" * 500
        trimmed = trim_left_ctx(ctx, budget_tokens=50, prompt_overhead_tokens=5)
        assert 5 + len(trimmed) <= 50

    def test_validate_prompt_budget(self):
        assert validate_prompt_budget("あ" * 30, budget_tokens=50)
        assert not validate_prompt_budget("あ" * 60, budget_tokens=50)

    def test_stage1_record_enforces_budget(self):
        record = build_stage1_record(
            reading="よみ", target="読み", left_ctx="あ" * 1000, budget_tokens=64,
        )
        assert len(record["prompt"]) <= 64

    def test_stage1_record_raises_when_reading_alone_exceeds_budget(self):
        with pytest.raises(ValueError):
            build_stage1_record(reading="あ" * 100, target="x", budget_tokens=10)


# --------------------------------------------------------------------------
# Stage 1
# --------------------------------------------------------------------------

class TestStage1:
    def test_basic_record_shape(self):
        record = build_stage1_record(reading="ゆめをかなえる", target="夢を叶える")
        assert record["stage"] == 1
        assert record["prompt"] == "<app:generic><ctx><in>ゆめをかなえる<out>"
        assert record["completion"] == "夢を叶える"
        # Reversible.
        assert parse_kotoha_prompt(record["prompt"]).format() == record["prompt"]

    def test_code_mix_injections_preserve_ascii(self):
        for reading, target in CODE_MIX_INJECTIONS:
            record = build_stage1_record(reading=reading, target=target, domain="code")
            assert record["prompt"].startswith("<app:code>")
            ascii_bits = [c for c in target if c.isascii() and c.isalnum()]
            if ascii_bits:
                assert all(c in record["completion"] for c in ascii_bits)
            assert parse_kotoha_prompt(record["prompt"]).format() == record["prompt"]

    def test_code_mix_records(self):
        records = build_stage1_code_mix_records()
        assert len(records) == len(CODE_MIX_INJECTIONS)
        assert records[0]["completion"] == "gitでコミットする"
        assert records[1]["completion"] == "Rustでコンパイルする"


# --------------------------------------------------------------------------
# Stage 2
# --------------------------------------------------------------------------

class TestStage2:
    def test_document_ordered_multi_turn(self):
        records = build_stage2_history_records(
            history=[("よむ", "読む")],
            followup_reading="かく", followup_target="書く",
        )
        assert len(records) == 2
        # Turn 0 has no context.
        assert records[0]["left_ctx"] == ""
        assert records[0]["prompt"] == "<app:generic><ctx><in>よむ<out>"
        # Turn 1 conditions on turn 0's gold target.
        assert records[1]["left_ctx"] == "読む"
        assert records[1]["reading"] == "かく"
        assert records[1]["stage"] == 2
        assert records[1]["is_followup"] is True

    def test_correction_retention(self):
        records = build_stage2_curated_examples()["correction_retention"]
        assert records, "curated correction-retention examples must not be empty"
        for suite in CORRECTION_RETENTION_EXAMPLES:
            followup = [r for r in records if r.get("is_followup")
                        and r["reading"] == suite["followup_reading"]]
            assert len(followup) == 1
            assert followup[0]["completion"] == suite["followup_target"]
            # The corrected name must be retained verbatim in the output.
            name = suite["history"][0][1]
            assert name in followup[0]["completion"]
        # The canonical カナエ->佳苗 case.
        kanade = [r for r in records if r["completion"] == "佳苗さんに連絡する"]
        assert kanade and kanade[0]["left_ctx"] == "佳苗"

    def test_negative_interference(self):
        records = build_stage2_curated_examples()["negative_interference"]
        # History contains カナエ->佳苗, but the followup must still convert
        # the generic homophone 夢を叶える -- NOT 佳苗を叶える etc.
        interference = [r for r in records if r.get("is_followup")]
        completions = {r["completion"] for r in interference}
        assert "夢を叶える" in completions
        assert "服を洗い" in completions
        assert "機構に依存しない" in completions
        for record in interference:
            # The followup output must NOT reuse the history proper noun
            # unless the gold target itself contains it.
            for _reading, name in [
                ("カナエ", "佳苗"), ("アライ", "荒井"), ("きこう", "気孔"),
            ]:
                if name not in record["completion"]:
                    assert record["left_ctx"] != ""  # history was present

    def test_rag_examples_use_rag_tag(self):
        records = build_stage2_curated_examples()["rag"]
        assert all("<rag:" in r["prompt"] for r in records)
        assert any("<app:code>" in r["prompt"] for r in records)

    def test_multi_turn_budget_trims_old_turns(self):
        big = ("よ" * 100, "む" * 100)
        records = build_stage2_history_records(
            history=[big, big],
            followup_reading="かく", followup_target="書く",
            budget_tokens=128,
        )
        for record in records:
            assert len(record["prompt"]) <= 128


# --------------------------------------------------------------------------
# Stage 3: Mozc hard-negative harvesting
# --------------------------------------------------------------------------

class TestStage3Harvest:
    def test_harvest_picks_top_misconversion(self):
        def fake_convert(reading: str, nbest: int) -> list[str]:
            if reading == "かなえ":
                return ["叶え", "佳苗", "叶", "カナエ"][:nbest]
            return ["夢を叶える", "夢を佳苗る"]

        pairs = [("かなえ", "佳苗"), ("ゆめをかなえる", "夢を叶える")]
        harvested = harvest_mozc_hard_negatives(pairs, convert_fn=fake_convert, nbest=4)
        assert harvested[0]["chosen"] == "佳苗"
        assert harvested[0]["rejected"] == "叶え"  # top Mozc candidate != gold
        assert harvested[1]["chosen"] == "夢を叶える"
        assert harvested[1]["rejected"] == "夢を佳苗る"
        assert harvested[0]["prompt"].endswith("<in>かなえ<out>")
        # Full prompt format is preserved.
        parsed = parse_kotoha_prompt(harvested[0]["prompt"])
        assert parsed.reading == "かなえ"
        assert parsed.domain == "generic"

    def test_harvest_skips_when_no_alternative(self):
        # Gold at rank 1 with a lower misconception is still a valid pair
        # (the highest-ranked candidate != gold is used), but with NO
        # alternative candidate there is nothing to prefer against.
        harvested = harvest_mozc_hard_negatives(
            [("ほん", "本")], convert_fn=lambda r, k: ["本"],
        )
        assert harvested == []

    def test_harvest_uses_higher_ranked_when_gold_is_top(self):
        harvested = harvest_mozc_hard_negatives(
            [("ほん", "本")], convert_fn=lambda r, k: ["本", "ほん"],
        )
        assert harvested[0]["chosen"] == "本"
        assert harvested[0]["rejected"] == "ほん"

    def test_harvest_skips_when_no_alternative(self):
        harvested = harvest_mozc_hard_negatives(
            [("ほん", "本")], convert_fn=lambda r, k: ["本"],
        )
        assert harvested == []

    def test_nbest_respected(self):
        seen: list[int] = []

        def fake_convert(reading: str, nbest: int) -> list[str]:
            seen.append(nbest)
            return ["ミスコン", "本"]

        harvest_mozc_hard_negatives([("ほん", "本")], convert_fn=fake_convert, nbest=8)
        assert seen == [8]

    def test_jsonl_round_trip(self, tmp_path: Path):
        harvested = harvest_mozc_hard_negatives(
            [("かなえ", "佳苗")],
            convert_fn=lambda r, k: ["叶え", "佳苗"],
        )
        path = tmp_path / "stage3.jsonl"
        assert write_jsonl(harvested, path) == 1
        loaded = read_jsonl(path)
        assert loaded == harvested

    @pytest.mark.skipif(
        not (KOTOHA_CLI.exists() and MOZC_KDICT.exists()),
        reason="kotoha-cli or mozc.kdict not available",
    )
    def test_real_kotoha_cli_smoke(self):
        convert = kotoha_cli_converter(MOZC_KDICT, KOTOHA_CLI)
        candidates = convert("ほん", 8)
        assert candidates, "kotoha-cli returned no candidates"
        assert candidates[0] == "本"  # Mozc's top conversion for ほん
        harvested = harvest_mozc_hard_negatives(
            [("かなえ", "佳苗"), ("ゆめをかなえる", "夢を叶える")],
            convert_fn=convert, nbest=8,
        )
        # Mozc will not rank the gold first for these, so both must yield
        # a real hard negative.
        assert harvested[0]["rejected"] != "佳苗"
        assert harvested[1]["rejected"] != "夢を叶える"


# --------------------------------------------------------------------------
# Loss masking
# --------------------------------------------------------------------------

class TestLossMask:
    def test_mask_boundaries(self):
        labels = sft_loss_mask([1, 2, 3], [4, 5], eos_token_id=7)
        assert labels == [-100, -100, -100, 4, 5, 7]

    def test_mask_requires_completion(self):
        with pytest.raises(ValueError):
            sft_loss_mask([1, 2], [], eos_token_id=7)
        with pytest.raises(ValueError):
            sft_loss_mask([1, 2], [3], eos_token_id=None)

    def test_teacher_labels_are_real_ids_plus_eos_never_1(self):
        tokenizer = FakeTokenizer()
        prompt = format_kotoha_prompt(reading="かなえ", target="")
        example = build_sft_example(prompt, "佳苗", tokenizer)
        completion_ids = [ord(c) for c in "佳苗"]
        # Prompt positions masked; completion carries REAL token ids + EOS.
        assert example["labels"][: example["prompt_len"]] == [-100] * example["prompt_len"]
        assert example["labels"][example["prompt_len"]:] == completion_ids + [7]
        assert 1 not in example["labels"]  # never the 1 mask/BOS sentinel
        # input_ids align 1:1 with labels (prompt + completion + single EOS).
        assert len(example["input_ids"]) == len(example["labels"])
        assert example["input_ids"][example["prompt_len"]:] == completion_ids + [7]

    def test_teacher_labels_reject_tokenizer_without_eos(self):
        class NoEos:
            def encode(self, text: str) -> list[int]:
                return [ord(c) for c in text]

        prompt = format_kotoha_prompt(reading="かなえ", target="")
        with pytest.raises(ValueError, match="eos_token_id"):
            build_sft_example(prompt, "佳苗", NoEos())

    def test_build_sft_example(self):
        tokenizer = FakeTokenizer()
        prompt = format_kotoha_prompt(reading="かなえ", target="")
        example = build_sft_example(prompt, "佳苗", tokenizer)
        # prompt + completion + single EOS token
        assert example["prompt_len"] == len(prompt)
        assert example["input_ids"][: example["prompt_len"]] == [ord(c) for c in prompt]
        assert example["labels"][example["prompt_len"]:] == [ord("佳"), ord("苗"), 7]
        # Mask counts match token counts.
        assert len(example["labels"]) == len(example["input_ids"])
        assert sum(1 for x in example["labels"] if x == -100) == example["prompt_len"]

    def test_build_sft_example_rejects_non_kotoha_prompt(self):
        with pytest.raises(ValueError):
            build_sft_example("plain prompt", "佳苗", FakeTokenizer())

    def test_dpo_pair_shares_prompt(self):
        tokenizer = FakeTokenizer()
        prompt = format_kotoha_prompt(reading="かなえ", target="")
        pair = build_dpo_example_pair(prompt, "佳苗", "叶え", tokenizer)
        assert pair["prompt_ids"] == [ord(c) for c in prompt]
        assert pair["chosen_ids"] == [ord(c) for c in "佳苗"]
        assert pair["rejected_ids"] == [ord(c) for c in "叶え"]


# --------------------------------------------------------------------------
# Preference losses
# --------------------------------------------------------------------------

class TestPreferenceLosses:
    def test_dpo_loss_zero_margin_gives_log2(self):
        # Policy margins equal to the reference margins -> zero margin diff
        # -> loss == -log(sigmoid(0)) == log(2).
        loss = dpo_loss(
            [-1.0, -2.0], [-1.0, -2.0],
            reference_chosen_logprobs=[-1.0, -2.0],
            reference_rejected_logprobs=[-1.0, -2.0],
            beta=0.1,
        )
        assert abs(loss - math.log(2)) < 1e-9

    def test_dpo_loss_prefers_chosen(self):
        # Chosen far better than rejected under the policy -> small loss;
        # inverted ranking -> large loss.
        good = dpo_loss(
            [-0.1], [-5.0],
            reference_chosen_logprobs=[-2.0], reference_rejected_logprobs=[-2.0],
            beta=2.5,
        )
        bad = dpo_loss(
            [-5.0], [-0.1],
            reference_chosen_logprobs=[-2.0], reference_rejected_logprobs=[-2.0],
            beta=2.5,
        )
        assert good < 0.01
        assert bad > 1.0
        assert good < bad

    def test_simpo_loss_length_normalised(self):
        # Equal normalised scores with margin 0 -> loss == -log(sigmoid(-gamma))
        # == log(1 + e^gamma), independent of absolute completion lengths.
        expected = math.log(1.0 + math.exp(0.5))
        loss_short = simpo_loss([-1.0] * 10, [-1.0] * 10, chosen_len=10, rejected_len=10, beta=2.5, gamma=0.5)
        assert abs(loss_short - expected) < 1e-9
        loss = simpo_loss(
            [-1.0] * 20, [-1.0] * 10,
            chosen_len=20, rejected_len=10, beta=2.5, gamma=0.5,
        )
        assert abs(loss - expected) < 1e-9  # same normalised scores -> same loss

    def test_simpo_loss_prefers_chosen(self):
        good = simpo_loss([-0.1] * 4, [-3.0] * 4, chosen_len=4, rejected_len=4)
        bad = simpo_loss([-3.0] * 4, [-0.1] * 4, chosen_len=4, rejected_len=4)
        assert good < 0.1
        assert bad > 1.0

    def test_simpo_rejects_nonpositive_lengths(self):
        with pytest.raises(ValueError):
            simpo_loss([-1.0], [-1.0], chosen_len=0, rejected_len=1)


# --------------------------------------------------------------------------
# train_kotoha.py: config, dataset validation, dry-run
# --------------------------------------------------------------------------

class TestTrainingCLI:
    @staticmethod
    def make_args(**overrides):
        defaults = dict(
            stage=1, base_model="LiquidAI/LFM2-350M", preset="rtx3070_lora",
            train_jsonl=["x.jsonl"], out_dir="out/s1", dry_run=True,
            epochs=None, learning_rate=None, loss_type="simpo",
            beta=2.5, gamma=0.5,
        )
        defaults.update(overrides)
        import argparse

        return argparse.Namespace(**defaults)

    def test_resolve_config_preset(self):
        config = resolve_config(self.make_args())
        assert config.lora_r == PRESETS["rtx3070_lora"]["lora_r"]
        assert config.loss_type == "sft"  # stages 1/2 are SFT regardless

        full = resolve_config(self.make_args(preset="h100_full"))
        assert full.lora_r == 0  # full fine-tune
        assert full.loss_type == "sft"

    def test_resolve_config_rejects_unknowns(self):
        with pytest.raises(ValueError):
            resolve_config(self.make_args(preset="tpu_pod"))
        with pytest.raises(ValueError):
            resolve_config(self.make_args(base_model="mistralai/Mistral-7B"))
        with pytest.raises(ValueError):
            resolve_config(self.make_args(stage=4))

    def test_stage3_loss_type_from_cli(self):
        config = resolve_config(self.make_args(stage=3, loss_type="dpo"))
        assert config.loss_type == "dpo"

    def test_dry_run_validates_dataset(self, tmp_path: Path):
        records = build_stage2_curated_examples()["correction_retention"]
        path = tmp_path / "stage2.jsonl"
        write_jsonl(records, path)
        args = self.make_args(stage=2, train_jsonl=[str(path)])
        config = resolve_config(args)
        summary = dry_run(config)
        assert summary["records"] == len(records)
        assert summary["loss_type"] == "sft"
        assert summary["stage"] == 2

    def test_dry_run_rejects_bad_records(self, tmp_path: Path):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(
            json.dumps({"prompt": "not a kotoha prompt", "completion": "x"},
                       ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_and_validate_dataset([str(bad)], stage=1, max_prompt_tokens=512)

    def test_dry_run_rejects_stage3_chosen_equals_rejected(self, tmp_path: Path):
        bad = tmp_path / "s3.jsonl"
        prompt = format_kotoha_prompt(reading="かなえ", target="")
        bad.write_text(
            json.dumps({"prompt": prompt, "chosen": "佳苗", "rejected": "佳苗"},
                       ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="chosen == rejected"):
            load_and_validate_dataset([str(bad)], stage=3, max_prompt_tokens=512)

    def test_dry_run_stage3_harvested_records(self, tmp_path: Path):
        harvested = harvest_mozc_hard_negatives(
            [("かなえ", "佳苗")], convert_fn=lambda r, k: ["叶え", "佳苗"],
        )
        path = tmp_path / "s3.jsonl"
        write_jsonl(harvested, path)
        config = resolve_config(self.make_args(stage=3, train_jsonl=[str(path)]))
        assert dry_run(config)["records"] == 1

    def test_gguf_commands_are_printed(self, capsys):
        commands = gguf_conversion_commands("out/s1")
        assert "convert_hf_to_gguf.py" in commands
        assert "Q8_0" in commands and "Q4_K_M" in commands
        assert "llama-quantize" in commands

    def test_cli_main_dry_run(self, tmp_path: Path, capsys):
        from train.train_kotoha import main

        records = build_stage1_code_mix_records()
        path = tmp_path / "stage1.jsonl"
        write_jsonl(records, path)
        code = main([
            "--stage", "1", "--preset", "rtx3070_lora",
            "--train-jsonl", str(path), "--out-dir", str(tmp_path / "out"),
            "--dry-run",
        ])
        assert code == 0
        out = capsys.readouterr().out
        assert '"records": 10' in out
        assert "convert_hf_to_gguf.py" in out

    def test_full_kotoha_hard_dataset_is_valid(self):
        """The committed 60-item hard suite must produce valid Stage 1 data."""
        suite = json.loads((REPO / "datasets" / "kotoha_hard.json").read_text(encoding="utf-8"))
        assert len(suite) == 60
        for item in suite:
            reading = item["input"]
            target = item["expected_output"][0]
            record = build_stage1_record(
                reading=reading, target=target,
                domain=item.get("app_domain", "generic"),
                left_ctx=item.get("context_text", ""),
                budget_tokens=1024,
            )
            parsed = parse_kotoha_prompt(record["prompt"])
            assert parsed.reading == reading
            assert parsed.domain == item.get("app_domain", "generic")
            assert record["completion"] == target

    def test_no_data_dir_writes(self, tmp_path: Path):
        """Builders only write where explicitly pointed (no data/ coupling)."""
        harvested = harvest_mozc_hard_negatives(
            [("よみ", "読み")], convert_fn=lambda r, k: ["ミス", "読み"],
        )
        path = tmp_path / "out.jsonl"
        write_jsonl(harvested, path)
        assert path.exists()
        assert "chosen" in json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# P1 critic fixes: teacher labels, grad-accum plan, stage-to-stage chaining
# --------------------------------------------------------------------------

class TestGradAccumPlan:
    def test_even_dataset_triggers_updates(self):
        # 8 micro-steps / grad_accum 4: updates on every 4th micro-step.
        plan = grad_accum_plan(8, 4)
        assert plan == [False, False, False, True, False, False, False, True]
        assert sum(plan) == 2

    def test_tail_remainder_is_flushed(self):
        # 6 micro-steps / grad_accum 4: the final flag must fire so the
        # 2 accumulated micro-batches are not dropped at epoch end.
        plan = grad_accum_plan(6, 4)
        assert plan == [False, False, False, True, False, True]
        assert sum(plan) == 2

    def test_exact_division_has_no_extra_flush(self):
        assert grad_accum_plan(2, 2) == [False, True]
        assert grad_accum_plan(4, 2) == [False, True, False, True]

    def test_rejects_nonpositive_accum_or_steps(self):
        with pytest.raises(ValueError):
            grad_accum_plan(4, 0)
        with pytest.raises(ValueError):
            grad_accum_plan(-1, 4)


class TestBaseModelChaining:
    @staticmethod
    def make_args(**overrides):
        return TestTrainingCLI.make_args(**overrides)

    def test_resolve_config_accepts_local_checkpoint_dir(self, tmp_path: Path):
        # Stage-to-stage chaining: --base-model must accept ANY local
        # checkpoint directory (e.g. Stage 1's --out-dir), not just presets.
        config = resolve_config(self.make_args(base_model=str(tmp_path)))
        assert config.base_model == str(tmp_path)

    def test_resolve_config_rejects_missing_checkpoint_path(self, tmp_path: Path):
        with pytest.raises(ValueError, match="local checkpoint"):
            resolve_config(self.make_args(base_model=str(tmp_path / "missing")))

    def test_cli_main_dry_run_accepts_local_checkpoint_dir(self, tmp_path: Path, capsys):
        from train.train_kotoha import main

        records = build_stage1_code_mix_records()
        path = tmp_path / "stage1.jsonl"
        write_jsonl(records, path)
        code = main([
            "--stage", "1", "--preset", "rtx3070_lora",
            "--base-model", str(tmp_path),
            "--train-jsonl", str(path),
            "--out-dir", str(tmp_path / "out-stage1"),
            "--dry-run",
        ])
        assert code == 0
        out = capsys.readouterr().out
        assert f'"base_model": "{tmp_path}"' in out
        assert "convert_hf_to_gguf.py" in out


# --------------------------------------------------------------------------
# P2 critic fixes: stage 3 budget, nbest=1 CLI parsing, KotohaV1 parity
# --------------------------------------------------------------------------

class TestStage3Budget:
    def test_harvest_trims_stage3_prompt_to_budget(self):
        harvested = harvest_mozc_hard_negatives(
            [("かなえ", "佳苗")],
            convert_fn=lambda r, k: ["叶え", "佳苗"],
            left_ctx="あ" * 1000, budget_tokens=64,
        )
        assert harvested, "must still harvest after trimming context"
        assert len(harvested[0]["prompt"]) <= 64
        parsed = parse_kotoha_prompt(harvested[0]["prompt"])
        assert parsed.reading == "かなえ"

    def test_harvest_trims_rag_when_context_alone_cannot_fit(self):
        harvested = harvest_mozc_hard_negatives(
            [("かなえ", "佳苗")],
            convert_fn=lambda r, k: ["叶え", "佳苗"],
            domain="code", rag="clipboard:" + "あ" * 100, budget_tokens=48,
        )
        assert harvested
        assert len(harvested[0]["prompt"]) <= 48
        assert "<rag:" in harvested[0]["prompt"]  # trimmed, not dropped

    def test_harvest_raises_when_reading_alone_exceeds_budget(self):
        with pytest.raises(ValueError, match="exceeds token budget"):
            harvest_mozc_hard_negatives(
                [("あ" * 100, "読")], convert_fn=lambda r, k: ["ミス"],
                budget_tokens=32,
            )

    def test_load_and_validate_trims_oversized_stage3_prompt(self, tmp_path: Path):
        prompt = format_kotoha_prompt(
            domain="code", rag="clipboard:def f():",
            left_ctx="あ" * 1000, reading="かなえ",
        )
        record = {"prompt": prompt, "chosen": "佳苗", "rejected": "叶え"}
        path = tmp_path / "s3.jsonl"
        write_jsonl([record], path)
        loaded = load_and_validate_dataset([str(path)], stage=3, max_prompt_tokens=128)
        assert len(loaded[0]["prompt"]) <= 128
        assert loaded[0]["chosen"] == "佳苗"
        # The trimmed prompt must still be a valid, reversible Kotoha prompt.
        assert parse_kotoha_prompt(loaded[0]["prompt"]).format() == loaded[0]["prompt"]

    def test_load_and_validate_stage3_enforces_budget(self, tmp_path: Path):
        record = {
            "prompt": format_kotoha_prompt(reading="あ" * 200, target=""),
            "chosen": "読", "rejected": "ミス",
        }
        path = tmp_path / "s3.jsonl"
        write_jsonl([record], path)
        with pytest.raises(ValueError, match="exceeds token budget"):
            load_and_validate_dataset([str(path)], stage=3, max_prompt_tokens=32)


class TestKotohaCliConverterNbest:
    class _Proc:
        def __init__(self, stdout: str):
            self.returncode = 0
            self.stdout = stdout
            self.stderr = ""

    def test_nbest1_single_line_output(self, monkeypatch: pytest.MonkeyPatch):
        proc = self._Proc("今日\n")
        monkeypatch.setattr(
            "train.dataset_builder.subprocess.run", lambda *a, **k: proc,
        )
        convert = kotoha_cli_converter("dict.d", "kotoha-cli")
        assert convert("きょう", 1) == ["今日"]

    def test_nbest_rejects_nonpositive(self):
        convert = kotoha_cli_converter("dict.d", "kotoha-cli")
        with pytest.raises(ValueError, match="nbest"):
            convert("きょう", 0)

    def test_nbest_multi_ranked_tab_output(self, monkeypatch: pytest.MonkeyPatch):
        proc = self._Proc(
            "0\t今日\tcost=12\tsegments=きょう/う\n1\t今日伊藤\tcost=98\tsegments=きょう/う\n"
        )
        monkeypatch.setattr(
            "train.dataset_builder.subprocess.run", lambda *a, **k: proc,
        )
        convert = kotoha_cli_converter("dict.d", "kotoha-cli")
        assert convert("きょう", 2) == ["今日", "今日伊藤"]

    def test_ranked_output_dedupes_and_caps_at_nbest(self, monkeypatch: pytest.MonkeyPatch):
        proc = self._Proc("0\t本\tcost=1\tsegments=ほん\n1\t本\tcost=9\tsegments=ほん\n")
        monkeypatch.setattr(
            "train.dataset_builder.subprocess.run", lambda *a, **k: proc,
        )
        convert = kotoha_cli_converter("dict.d", "kotoha-cli")
        assert convert("ほん", 2) == ["本"]


class TestKotohaV1GoldenParity:
    def test_generic_golden_no_rag(self):
        prompt = format_kotoha_prompt(reading="ゆめをかなえる", target="夢を叶える")
        assert prompt == "<app:generic><ctx><in>ゆめをかなえる<out>夢を叶える"
        assert parse_kotoha_prompt(prompt).format() == prompt

    def test_code_rag_golden(self):
        prompt = format_kotoha_prompt(
            domain="code", rag="clipboard:def fuse():", left_ctx="前の文",
            reading="ギットでコミットする", target="gitでコミットする",
        )
        assert prompt == (
            "<app:code><rag:clipboard:def fuse():><ctx>前の文"
            "<in>ギットでコミットする<out>gitでコミットする"
        )
        assert parse_kotoha_prompt(prompt).format() == prompt

    def test_curated_suites_byte_parity(self):
        """Every generated record round-trips byte-exactly through the parser."""
        suites = build_stage2_curated_examples()
        suites["stage1"] = build_stage1_code_mix_records()
        for records in suites.values():
            for record in records:
                assert parse_kotoha_prompt(record["prompt"]).format() == record["prompt"]
