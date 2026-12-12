"""Tests for run provenance, exact hit counts and dataset fingerprints.

Everything here runs against synthetic items and a stub conversion binary, so
no real model, dictionary or AJIMEE corpus is needed.
"""

from __future__ import annotations

import hashlib
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from bench import eval_runner
from bench.backends import Prediction
from bench.datasets import HARD_SUITE_PATH, BenchItem
from bench.eval_runner import (
    backend_provenance,
    build_parser,
    file_sha256,
    run_suite,
    suite_dataset_path,
)

STUB_ECHO = """\
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    sys.stdout.write(json.dumps({"output": "X" + request["input"]}, ensure_ascii=False) + "\\n")
    sys.stdout.flush()
"""


def _make_stub(tmp_path: Path, name: str, body: str) -> Path:
    script = tmp_path / f"{name}.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    wrapper = tmp_path / name
    wrapper.write_text(
        f"#!/bin/sh\nexec {sys.executable} {script} \"$@\"\n", encoding="utf-8"
    )
    wrapper.chmod(0o755)
    return wrapper


@pytest.fixture()
def stub_cli(tmp_path: Path) -> Path:
    return _make_stub(tmp_path, "kotoha-echo", STUB_ECHO)


def _kotoha_args(*extra: str) -> list[str]:
    return ["--backend", "kotoha_cli", "--binary", "/opt/kotoha/kotoha-cli", *extra]


class TestKotohaProvenance:
    """``kotoha_cli`` runs report the child CLI's settings, not llama-server's."""

    def test_default_lattice_leaves_neural_settings_unset(self) -> None:
        args = build_parser().parse_args(_kotoha_args())
        provenance = backend_provenance(args)
        assert provenance["binary"] == "/opt/kotoha/kotoha-cli"
        assert provenance["model"] is None
        assert provenance["model_name"] is None
        assert provenance["mode"] == "lattice"
        assert provenance["mode_source"] == "cli-default"
        assert provenance["ngl"] is None
        assert provenance["ngl_source"] is None
        assert provenance["threads"] is None
        assert provenance["threads_source"] is None
        assert provenance["device"] is None
        assert provenance["extra_args"] == []
        assert provenance["send_metadata"] is False

    def test_runner_server_flags_are_not_attributed_to_kotoha(self) -> None:
        args = build_parser().parse_args(
            _kotoha_args(
                "--extra-arg=--model=/data/synth.gguf",
                "--ngl", "0", "--threads", "8", "--device", "Vulkan0",
            )
        )
        provenance = backend_provenance(args)
        assert provenance["ngl"] == 99
        assert provenance["threads"] == 4
        assert provenance["device"] is None

    def test_explicit_lattice_keeps_raw_args_and_clears_neural_settings(self) -> None:
        extra_args = ["--model", "/data/synth.gguf", "--mode=lattice", "--ngl=0", "--threads", "8"]
        args = build_parser().parse_args(_kotoha_args(*(f"--extra-arg={arg}" for arg in extra_args)))
        provenance = backend_provenance(args)

        assert (provenance["mode"], provenance["mode_source"]) == ("lattice", "cli-arg")
        assert provenance["extra_args"] == args.extra_args == extra_args
        for field in ("model", "model_name", "ngl", "ngl_source", "threads", "threads_source"):
            assert provenance[field] is None

    def test_model_separate_value_form(self) -> None:
        args = build_parser().parse_args(
            _kotoha_args(
                "--extra-arg=--dict",
                "--extra-arg=/data/mozc.kdict",
                "--extra-arg=--model",
                "--extra-arg=/data/models/kotoha-ultra-310m-v1-s3-Q8_0.gguf",
                "--extra-arg=--ngl",
                "--extra-arg=99",
                "--extra-arg=--threads",
                "--extra-arg=12",
            )
        )
        provenance = backend_provenance(args)
        assert provenance["model"] == "/data/models/kotoha-ultra-310m-v1-s3-Q8_0.gguf"
        assert provenance["model_name"] == "kotoha-ultra-310m-v1-s3-Q8_0.gguf"
        assert provenance["dict"] == "/data/mozc.kdict"
        assert provenance["mode"] == "speculative"
        assert provenance["mode_source"] == "cli-default"
        assert (provenance["ngl"], provenance["ngl_source"]) == (99, "cli-arg")
        assert (provenance["threads"], provenance["threads_source"]) == (12, "cli-arg")
        assert provenance["extra_args"] == [
            "--dict",
            "/data/mozc.kdict",
            "--model",
            "/data/models/kotoha-ultra-310m-v1-s3-Q8_0.gguf",
            "--ngl",
            "99",
            "--threads",
            "12",
        ]

    def test_model_equals_form(self) -> None:
        args = build_parser().parse_args(
            _kotoha_args(
                "--extra-arg=--model=/data/models/synth.gguf",
                "--extra-arg=--mode=rescore",
                "--extra-arg=--ngl=42",
            )
        )
        provenance = backend_provenance(args)
        assert provenance["model"] == "/data/models/synth.gguf"
        assert provenance["model_name"] == "synth.gguf"
        assert provenance["mode"] == "rescore"
        assert provenance["mode_source"] == "cli-arg"
        assert provenance["ngl"] == 42

    def test_mode_prefix_does_not_match_model(self) -> None:
        args = build_parser().parse_args(_kotoha_args("--extra-arg=--mode=hybrid"))
        provenance = backend_provenance(args)
        assert provenance["model"] is None
        assert provenance["mode"] == "hybrid"

    def test_repeated_flag_keeps_the_last_value(self) -> None:
        args = build_parser().parse_args(
            _kotoha_args(
                "--extra-arg=--model",
                "--extra-arg=/data/first.gguf",
                "--extra-arg=--model=/data/second.gguf",
            )
        )
        assert backend_provenance(args)["model"] == "/data/second.gguf"

    def test_send_metadata_is_recorded(self) -> None:
        args = build_parser().parse_args(_kotoha_args("--send-metadata"))
        assert backend_provenance(args)["send_metadata"] is True

    def test_non_integer_ngl_is_rejected(self) -> None:
        args = build_parser().parse_args(_kotoha_args("--extra-arg=--ngl", "--extra-arg=all"))
        with pytest.raises(ValueError, match="--ngl"):
            backend_provenance(args)


class TestLlamaProvenance:
    def test_runner_settings_describe_llama_server(self) -> None:
        args = build_parser().parse_args(
            [
                "--backend",
                "llama_zenz",
                "--model",
                "/data/models/zenz-v3.2-small-Q5_K_M.gguf",
                "--ngl",
                "99",
                "--threads",
                "4",
                "--device",
                "Vulkan0",
            ]
        )
        provenance = backend_provenance(args)
        assert provenance == {
            "model": "/data/models/zenz-v3.2-small-Q5_K_M.gguf",
            "model_name": "zenz-v3.2-small-Q5_K_M.gguf",
            "ngl": 99,
            "threads": 4,
            "device": "Vulkan0",
        }


class _FixedBackend:
    """Backend stub whose predictions are decided by the reading."""

    name = "stub"

    def __init__(self, answers: dict[str, str]) -> None:
        self.answers = answers

    def predict(self, reading: str, context_text: str = "", **_: Any) -> Prediction:
        return Prediction(text=self.answers.get(reading, ""), latency_ms=1.0)

    def warmup(self, rounds: int = 3) -> None:
        return None


def _item(item_id: str, reading: str, expected: str, subgroup: str) -> BenchItem:
    return BenchItem(
        id=item_id,
        context_text="",
        input=reading,
        expected_output=(expected,),
        suite="ajimee",
        subgroup=subgroup,
    )


class TestExactHitCount:
    def test_overall_and_subgroup_hit_counts(self) -> None:
        items = [
            _item("1", "ア", "亜", "ajimee_no_ctx"),
            _item("2", "イ", "井", "ajimee_no_ctx"),
            _item("3", "ウ", "宇", "ajimee_with_ctx"),
        ]
        backend = _FixedBackend({"ア": "亜", "イ": "違", "ウ": "宇"})
        run = run_suite(backend, items)  # type: ignore[arg-type]
        assert run.overall["exact"] == 2
        assert run.overall["acc_at_1"] == pytest.approx(2 / 3)
        assert run.overall["count"] == 3
        assert run.overall["cer"] is not None
        assert run.subgroups["ajimee_no_ctx"]["exact"] == 1
        assert run.subgroups["ajimee_with_ctx"]["exact"] == 1
        assert [record["prediction"] for record in run.items] == ["亜", "違", "宇"]


class TestDatasetFingerprint:
    def test_sha256_of_file_bytes(self, tmp_path: Path) -> None:
        corpus = tmp_path / "evaluation_items.json"
        corpus.write_text('[{"input": "ア"}]', encoding="utf-8")
        assert file_sha256(corpus) == hashlib.sha256(corpus.read_bytes()).hexdigest()

    def test_ajimee_path_uses_existing_resolution(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus = tmp_path / "evaluation_items.json"
        corpus.write_text("[]", encoding="utf-8")
        monkeypatch.setenv("AJIMEE_BENCH_PATH", str(corpus))
        assert suite_dataset_path("ajimee") == corpus
        assert suite_dataset_path("ajimee", corpus) == corpus

    def test_hard_suite_path_is_the_committed_corpus(self) -> None:
        assert suite_dataset_path("kotoha_hard") == HARD_SUITE_PATH


SYNTHETIC_AJIMEE = [
    {"index": 0, "context_text": "", "input": "ア", "expected_output": ["Xア"]},
    {"index": 1, "context_text": "まえのぶん", "input": "イ", "expected_output": ["Xイ"]},
]


class TestRunResultJSON:
    def test_provenance_hits_and_corpus_hash(
        self, tmp_path: Path, stub_cli: Path
    ) -> None:
        corpus = tmp_path / "evaluation_items.json"
        corpus.write_text(
            json.dumps(SYNTHETIC_AJIMEE, ensure_ascii=False), encoding="utf-8"
        )
        out = tmp_path / "results" / "ajimee.json"
        args = build_parser().parse_args(
            [
                "--suite",
                "ajimee",
                "--backend",
                "kotoha_cli",
                "--binary",
                str(stub_cli),
                "--warmup",
                "0",
                "--ajimee-path",
                str(corpus),
                "--extra-arg=--dict",
                f"--extra-arg={tmp_path}/mozc.kdict",
                "--extra-arg=--model",
                "--extra-arg=/data/models/synth.gguf",
                "--extra-arg=--mode",
                "--extra-arg=speculative",
                "--extra-arg=--ngl",
                "--extra-arg=99",
                "--out",
                str(out),
            ]
        )

        payload = eval_runner.run(args)
        assert json.loads(out.read_text(encoding="utf-8")) == payload

        dataset = payload["datasets"]["ajimee"]
        assert dataset["sha256"] == hashlib.sha256(corpus.read_bytes()).hexdigest()
        assert dataset["items"] == len(SYNTHETIC_AJIMEE)
        assert dataset["path"] == str(corpus)

        config = payload["config"]
        assert config["backend"] == "kotoha_cli"
        assert config["binary"] == str(stub_cli)
        assert config["model"] == "/data/models/synth.gguf"
        assert config["model_name"] == "synth.gguf"
        assert config["mode"] == "speculative"
        assert config["mode_source"] == "cli-arg"
        assert config["dict"] == f"{tmp_path}/mozc.kdict"
        assert config["send_metadata"] is False
        assert (config["ngl"], config["ngl_source"]) == (99, "cli-arg")
        assert (config["threads"], config["threads_source"]) == (4, "cli-default")
        assert config["device"] is None

        overall = payload["suites"]["ajimee"]["overall"]
        assert overall["exact"] == len(SYNTHETIC_AJIMEE)
        assert overall["acc_at_1"] == pytest.approx(1.0)
        assert overall["cer"] == pytest.approx(0.0)
        assert overall["count"] == len(SYNTHETIC_AJIMEE)
        legacy = {"acc_at_1", "cer", "count", "p50_ms", "p95_ms", "mean_ms", "ms_per_char"}
        assert legacy <= set(overall)

        records = payload["suites"]["ajimee"]["items"]
        assert [record["prediction"] for record in records] == ["Xア", "Xイ"]
        assert [record["expected_output"] for record in records] == [["Xア"], ["Xイ"]]
