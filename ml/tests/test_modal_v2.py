"""Offline unit tests for the zero-Volume Modal v2 wrapper.

The suite runs without Modal installed and without touching the network: it
validates the source-level zero-persistent-storage rule, CLI argument
forwarding into the container, GPU normalization, artifact collection and the
local write-out helper.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import pytest

from train import modal_train_kotoha_v2 as mv2

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "train" / "modal_train_kotoha_v2.py"


# --------------------------------------------------------------------------
# Rule 1: ZERO Modal persistent-storage references
# --------------------------------------------------------------------------


class TestNoVolumes:
    def test_source_has_zero_volume_references(self):
        text = SOURCE.read_text(encoding="utf-8")
        assert "modal.Volume" not in text
        assert not re.search(r"modal\s*\.\s*Volume", text)
        assert not re.search(r"modal\s+volume\s+create", text, flags=re.IGNORECASE)

    def test_passes_data_as_bytes_not_mounts(self):
        text = SOURCE.read_text(encoding="utf-8")
        assert "banned_bytes: bytes" in text
        assert "stage3_bytes: bytes" in text
        assert "modal.Mount" not in text
        assert "NetworkFileSystem" not in text

    def test_llama_cpp_prebuilt_in_image(self):
        text = SOURCE.read_text(encoding="utf-8")
        assert "llama-quantize" in text
        assert "llama-completion" in text
        assert 'LLAMA_CPP_DIR = "/opt/llama.cpp"' in text
        assert '"LLAMA_CPP_DIR": LLAMA_CPP_DIR' in text

    def test_image_preinstalls_required_packages(self):
        text = SOURCE.read_text(encoding="utf-8")
        for package in (
            "torch", "transformers", "accelerate", "sentencepiece",
            "gguf", "httpx", "mistral-common", "protobuf",
        ):
            assert package in text, f"{package} missing from the Modal image"

    def test_two_gpu_functions_with_required_resources(self):
        text = SOURCE.read_text(encoding="utf-8")
        assert 'gpu="A100-40GB"' in text
        assert 'gpu="L4"' in text
        assert "timeout=7200" in text or "MODAL_TIMEOUT = 7200" in text
        assert "cpu=8" in text or "MODAL_CPU = 8" in text
        assert "memory=32768" in text or "MODAL_MEMORY = 32768" in text


# --------------------------------------------------------------------------
# CLI argument forwarding
# --------------------------------------------------------------------------


class TestRemoteArgv:
    def test_minimal_argv(self):
        argv = mv2.build_remote_argv(preset="v2_a100_6m", max_minutes=110.0, tag="v2")
        joined = " ".join(argv)
        assert argv[1] == mv2.REMOTE_SCRIPT
        assert "--preset v2_a100_6m" in joined
        assert "--max-minutes 110.0" in joined
        assert "--tag v2" in joined
        assert "--stage1-eval-every" not in argv

    def test_full_forwarding(self):
        argv = mv2.build_remote_argv(
            preset="v2_smoke",
            max_minutes=25.5,
            tag="smoke-l4",
            stage1_eval_every=2000,
        )
        def value_of(flag: str) -> str:
            return argv[argv.index(flag) + 1]

        assert value_of("--preset") == "v2_smoke"
        assert value_of("--max-minutes") == "25.5"
        assert value_of("--tag") == "smoke-l4"
        assert value_of("--stage1-eval-every") == "2000"
        assert value_of("--content-dir") == mv2.REMOTE_DIR
        assert value_of("--out-dir") == f"{mv2.REMOTE_DIR}/out"
        assert value_of("--work-dir") == f"{mv2.REMOTE_DIR}/work"

    def test_base_model_and_extra_args(self):
        argv = mv2.build_remote_argv(
            preset="v2_smoke", max_minutes=10, tag="t",
            base_model="LiquidAI/LFM2-350M-ENJP-MT",
            extra_args=["--compile", "--seed", "7"],
        )
        assert "--base-model" in argv
        assert argv[-3:] == ["--compile", "--seed", "7"]


class TestGpuNormalization:
    def test_defaults_and_aliases(self):
        assert mv2.normalize_gpu("A100-40GB") == "A100-40GB"
        assert mv2.normalize_gpu("a100") == "A100-40GB"
        assert mv2.normalize_gpu("L4") == "L4"
        assert mv2.normalize_gpu("l4") == "L4"

    def test_rejects_unknown_gpu(self):
        with pytest.raises(ValueError):
            mv2.normalize_gpu("H200")

    def test_parser_has_required_flags(self):
        parser = mv2.build_parser()
        args = parser.parse_args([
            "--preset", "v2_smoke", "--max-minutes", "30",
            "--stage1-eval-every", "500", "--tag", "x",
            "--gpu", "L4", "--out-dir", "/tmp/out",
        ])
        assert args.preset == "v2_smoke"
        assert args.max_minutes == 30.0
        assert args.stage1_eval_every == 500
        assert args.tag == "x"
        assert args.gpu == "L4"
        assert args.out_dir == "/tmp/out"

    def test_dry_run_cli(self, capsys):
        rc = mv2.main(["--preset", "v2_smoke", "--gpu", "l4", "--dry-run"])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["gpu"] == "L4"
        assert plan["modal"]["timeout"] == 7200

    def test_cli_rejects_bad_gpu(self, capsys):
        rc = mv2.main(["--gpu", "H200", "--dry-run"])
        assert rc == 2
        assert "unsupported gpu" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Artifact collection + local write-out
# --------------------------------------------------------------------------


@pytest.fixture()
def fake_out_dir(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    tag = "unit"
    (out / f"kotoha-lfm2-350m-{tag}-metrics.json").write_text(
        json.dumps({"best_checkpoint": "ckpt_stage3", "wall_minutes": 1.5}),
        encoding="utf-8",
    )
    (out / f"kotoha-lfm2-350m-{tag}-Q4_K_M.gguf").write_bytes(b"Q4" * 128)
    (out / f"kotoha-lfm2-350m-{tag}-Q8_0.gguf").write_bytes(b"Q8" * 128)
    return out


class TestCollectArtifacts:
    def test_collects_all_files(self, fake_out_dir: Path):
        result = mv2.collect_artifacts(fake_out_dir, "unit")
        assert result["tag"] == "unit"
        assert result["q4_gguf"] == b"Q4" * 128
        assert result["q8_gguf"] == b"Q8" * 128
        metrics = json.loads(result["metrics_json"].decode("utf-8"))
        assert metrics["best_checkpoint"] == "ckpt_stage3"

    def test_missing_gguf_yields_none(self, fake_out_dir: Path):
        (fake_out_dir / "kotoha-lfm2-350m-unit-Q8_0.gguf").unlink()
        result = mv2.collect_artifacts(fake_out_dir, "unit")
        assert result["q8_gguf"] is None
        assert result["q4_gguf"] is not None

    def test_missing_metrics_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            mv2.collect_artifacts(tmp_path, "nope")


class TestWriteArtifacts:
    def test_round_trip(self, tmp_path: Path):
        result = {
            "tag": "roundtrip",
            "metrics_json": json.dumps({"ok": True}).encode("utf-8"),
            "q4_gguf": b"q4-bytes",
            "q8_gguf": b"q8-bytes",
        }
        written = mv2.write_artifacts(result, tmp_path / "models")
        assert Path(written["Q4_K_M"]).read_bytes() == b"q4-bytes"
        assert Path(written["Q8_0"]).read_bytes() == b"q8-bytes"
        metrics = json.loads(Path(written["metrics"]).read_text(encoding="utf-8"))
        assert metrics == {"ok": True}
        assert "Q4_K_M" in written["Q4_K_M"]
        assert "roundtrip" in written["metrics"]

    def test_missing_q8_is_skipped(self, tmp_path: Path):
        result = {
            "tag": "partial",
            "metrics_json": b"{}",
            "q4_gguf": b"q4",
            "q8_gguf": None,
        }
        written = mv2.write_artifacts(result, tmp_path)
        assert "Q4_K_M" in written
        assert "Q8_0" not in written
        assert not (tmp_path / "kotoha-lfm2-350m-partial-Q8_0.gguf").exists()

    def test_creates_out_dir(self, tmp_path: Path):
        target = tmp_path / "deep" / "nested"
        written = mv2.write_artifacts(
            {"tag": "t", "metrics_json": b"{}", "q4_gguf": None, "q8_gguf": None},
            target,
        )
        assert target.is_dir()
        assert Path(written["metrics"]).is_file()


# --------------------------------------------------------------------------
# Container-side runner (offline: exercise with a stub trainer script)
# --------------------------------------------------------------------------


class TestRunRemoteImpl:
    def test_data_files_written_and_artifacts_collected(self, tmp_path: Path):
        remote = tmp_path / "kotoha_v2"
        out = remote / "out"

        # Stub trainer: emulates colab_train_kotoha_v2.py by writing artifacts.
        stub = tmp_path / "stub_trainer.py"
        stub.write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv\n"
            "out = Path(argv[argv.index('--out-dir') + 1])\n"
            "tag = argv[argv.index('--tag') + 1]\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "(out / f'kotoha-lfm2-350m-{tag}-metrics.json').write_text('{\"ok\": true}')\n"
            "(out / f'kotoha-lfm2-350m-{tag}-Q4_K_M.gguf').write_bytes(b'q4')\n"
            "(out / f'kotoha-lfm2-350m-{tag}-Q8_0.gguf').write_bytes(b'q8')\n"
            "print('stub trainer ran')\n",
            encoding="utf-8",
        )

        banned = json.dumps(["テスト"]).encode("utf-8")
        stage3 = gzip.compress(b'{"prompt": "p"}\n')
        # Use the current interpreter explicitly: the stub is local, unlike
        # the in-container REMOTE_SCRIPT path.
        argv = [
            sys.executable, str(stub),
            "--content-dir", str(remote),
            "--out-dir", str(out),
            "--tag", "stub",
        ]

        result = mv2.run_remote_impl(banned, stage3, argv, remote_dir=remote)

        assert (remote / "banned_strings.json").read_bytes() == banned
        assert (remote / "stage3_hard_negatives.jsonl.gz").read_bytes() == stage3
        assert result["tag"] == "stub"
        assert result["q4_gguf"] == b"q4"
        assert result["q8_gguf"] == b"q8"

    def test_nonzero_exit_raises(self, tmp_path: Path):
        remote = tmp_path / "r"
        argv = [sys.executable, "-c", "import sys; sys.exit(3)", "--tag", "x"]
        with pytest.raises(RuntimeError, match="exited with code 3"):
            mv2.run_remote_impl(b"{}", b"", argv, remote_dir=remote)
