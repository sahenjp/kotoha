"""Tests for zenz prompt construction and the backend processes."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

from bench import eval_runner
from bench.backends import KotohaCliBackend, create_backend, find_free_port
from bench.datasets import BenchItem, load_kotoha_hard
from bench.eval_runner import build_parser
from bench.prompts import (
    CONTEXT_BEGIN,
    INPUT_BEGIN,
    INPUT_END,
    build_prompt,
    build_prompt_for_item,
    n_predict_for,
)
from bench.datasets import load_kotoha_hard


class TestPrompts:
    def test_context_free_prompt(self) -> None:
        prompt = build_prompt("キョウハイイテンキデス", "")
        assert prompt == "\uee00キョウハイイテンキデス\uee01"
        assert prompt[0] == INPUT_BEGIN
        assert prompt[-1] == INPUT_END

    def test_context_prompt(self) -> None:
        prompt = build_prompt("ノイライガクルヨウニ", "きっかけで、漫画の仕事")
        assert prompt == "\uee02きっかけで、漫画の仕事\uee00ノイライガクルヨウニ\uee01"
        assert prompt.startswith(CONTEXT_BEGIN)

    def test_sentinels_are_private_use_area(self) -> None:
        assert [hex(ord(token)) for token in (INPUT_BEGIN, INPUT_END, CONTEXT_BEGIN)] == [
            "0xee00",
            "0xee01",
            "0xee02",
        ]

    def test_prompt_from_item(self) -> None:
        items = {item.id: item for item in load_kotoha_hard()}
        item = items["kh-int-001"]
        assert build_prompt_for_item(item) == (
            "\uee02いつか必ず\uee00ユメヲカナエル\uee01"
        )

    def test_n_predict_floor_and_scaling(self) -> None:
        assert n_predict_for("ア") == 32
        assert n_predict_for("ア" * 16) == 32
        assert n_predict_for("ア" * 20) == 40


STUB_ECHO = """\
import json
import sys

for line in sys.stdin:
    request = json.loads(line)
    sys.stdout.write(json.dumps({"output": "X" + request["input"]}, ensure_ascii=False) + "\\n")
    sys.stdout.flush()
"""

STUB_CRASH = """\
import sys

sys.stderr.write("boom\\n")
sys.stderr.flush()
sys.exit(3)
"""

STUB_GARBAGE = """\
print("not json", flush=True)
for _line in sys.stdin:
    pass
"""

STUB_RECORD = """\
import json
import os
import sys

with open(os.environ["KOTOHA_ARGV_RECORD"], "w", encoding="utf-8") as handle:
    json.dump(sys.argv[1:], handle)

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


@pytest.fixture()
def crashing_cli(tmp_path: Path) -> Path:
    return _make_stub(tmp_path, "kotoha-crash", STUB_CRASH)


@pytest.fixture()
def garbage_cli(tmp_path: Path) -> Path:
    return _make_stub(tmp_path, "kotoha-garbage", STUB_GARBAGE)


class TestKotohaCliBackend:
    def test_round_trip_with_jsonl(self, stub_cli: Path) -> None:
        with KotohaCliBackend(stub_cli) as backend:
            first = backend.predict("キョウワイイテンキ", "ほんとうに")
            second = backend.predict("アシタハアメ")
        assert first.text == "Xキョウワイイテンキ"
        assert second.text == "Xアシタハアメ"
        assert first.latency_ms >= 0.0

    def test_metadata_is_optional(self, stub_cli: Path) -> None:
        with KotohaCliBackend(stub_cli) as backend:
            plain = backend.predict("ア", "イ")
        assert plain.raw.get("output") == "Xア"

    def test_missing_binary_is_reported(self) -> None:
        with pytest.raises(FileNotFoundError):
            KotohaCliBackend("/nonexistent/kotoha")

    def test_crash_mid_stream_raises_with_stderr(self, crashing_cli: Path) -> None:
        with pytest.raises(RuntimeError) as excinfo:
            with KotohaCliBackend(crashing_cli) as backend:
                backend.predict("ア")
        assert "kotoha CLI" in str(excinfo.value)

    def test_invalid_json_response_raises(self, garbage_cli: Path) -> None:
        with pytest.raises(RuntimeError) as excinfo:
            with KotohaCliBackend(garbage_cli) as backend:
                backend.predict("ア")
        assert "invalid JSON" in str(excinfo.value)


class TestExtraArgs:
    """``--extra-arg`` must reach the spawned kotoha CLI subprocess."""

    def test_repeated_flag_is_collected(self) -> None:
        args = build_parser().parse_args(
            [
                "--backend",
                "kotoha_cli",
                "--binary",
                "/nonexistent/kotoha",
                "--extra-arg=--dict",
                "--extra-arg=/tmp/mozc.kdict",
            ]
        )
        assert args.extra_args == ["--dict", "/tmp/mozc.kdict"]

    def test_extra_args_reach_the_subprocess(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = tmp_path / "argv.json"
        monkeypatch.setenv("KOTOHA_ARGV_RECORD", str(record))
        stub = _make_stub(tmp_path, "kotoha-record", STUB_RECORD)
        with create_backend(
            "kotoha_cli", binary=stub, extra_args=["--dict", "/tmp/mozc.kdict"]
        ) as backend:
            assert backend.predict("ア").text == "Xア"
        assert json.loads(record.read_text(encoding="utf-8")) == [
            "convert",
            "--jsonl",
            "--dict",
            "/tmp/mozc.kdict",
        ]

    def test_runner_forwards_parsed_extra_args(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        record = tmp_path / "argv.json"
        monkeypatch.setenv("KOTOHA_ARGV_RECORD", str(record))
        stub = _make_stub(tmp_path, "kotoha-record", STUB_RECORD)
        item = BenchItem(
            id="x",
            context_text="",
            input="ア",
            expected_output=("亜",),
            suite="kotoha_hard",
        )
        monkeypatch.setattr(eval_runner, "load_suite", lambda *a, **k: [item])
        args = build_parser().parse_args(
            [
                "--suite",
                "kotoha_hard",
                "--backend",
                "kotoha_cli",
                "--binary",
                str(stub),
                "--warmup",
                "0",
                "--extra-arg=--dict",
                "--extra-arg=/tmp/mozc.kdict",
            ]
        )
        eval_runner.run(args)
        assert json.loads(record.read_text(encoding="utf-8")) == [
            "convert",
            "--jsonl",
            "--dict",
            "/tmp/mozc.kdict",
        ]


class TestPortAllocation:
    def test_free_port_is_bindable(self) -> None:
        import socket

        port = find_free_port()
        assert 1024 <= port <= 65535
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
