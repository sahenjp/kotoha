"""Offline unit tests for the zero-Volume Modal v2 wrapper.

The suite runs without Modal installed and without touching the network: it
validates the source-level zero-persistent-storage rule, CLI argument
forwarding into the container, GPU normalization, chunked artifact streaming
and the local SHA-256-verifying reassembly helper.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from train import modal_train_kotoha_v2 as mv2

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "train" / "modal_train_kotoha_v2.py"


def make_stream(
    payloads: dict[str, bytes],
    tag: str,
    metrics: dict | None = None,
    chunk_size: int = 7,
) -> list[tuple[str, bytes]]:
    files = {}
    for kind, data in payloads.items():
        qtype = "Q4_K_M" if kind == "q4" else "Q8_0"
        files[kind] = {
            "filename": mv2.artifact_gguf_filename(tag, qtype),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
    manifest = mv2.build_artifact_meta(files, metrics or {"ok": True})
    stream: list[tuple[str, bytes]] = [("sha256", manifest)]
    for kind, data in payloads.items():
        for index in range(0, len(data), chunk_size):
            stream.append((kind, data[index:index + chunk_size]))
    return stream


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

    def test_remote_generator_transfer_is_wired(self):
        text = SOURCE.read_text(encoding="utf-8")
        assert "CHUNK_SIZE = 16 * 1024 * 1024" in text
        assert "is_generator=True" in text
        assert ".remote_gen(" in text
        assert not re.search(r"\.remote\(", text)
        assert '("sha256", build_artifact_meta' in text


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

    def test_prefixed_tag_is_canonicalized_before_forwarding(self):
        argv = mv2.build_remote_argv(
            preset="v2_smoke", max_minutes=10, tag="kotoha-lfm2-350m-v2",
        )
        assert argv[argv.index("--tag") + 1] == "v2"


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
        assert "remote_gen" in plan["modal"]["persistent_storage"]

    def test_dry_run_reports_canonical_remote_tag(self, capsys):
        rc = mv2.main([
            "--preset", "v2_smoke", "--tag", "kotoha-lfm2-350m-v2", "--dry-run",
        ])
        assert rc == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan["tag"] == "kotoha-lfm2-350m-v2"
        assert plan["remote_tag"] == "v2"
        assert plan["remote_argv"][plan["remote_argv"].index("--tag") + 1] == "v2"

    def test_cli_rejects_bad_gpu(self, capsys):
        rc = mv2.main(["--gpu", "H200", "--dry-run"])
        assert rc == 2
        assert "unsupported gpu" in capsys.readouterr().err


# --------------------------------------------------------------------------
# Artifact filenames: no double prefixing
# --------------------------------------------------------------------------


class TestArtifactFilenames:
    def test_short_tag_gets_single_prefix(self):
        assert mv2.artifact_gguf_filename("v2", "Q4_K_M") == (
            "kotoha-lfm2-350m-v2-Q4_K_M.gguf"
        )
        assert mv2.artifact_metrics_filename("v2") == (
            "kotoha-lfm2-350m-v2-metrics.json"
        )

    def test_prefixed_tag_does_not_double_prefix(self):
        tag = "kotoha-lfm2-350m-v2"
        assert mv2.normalize_artifact_tag(tag) == "v2"
        assert mv2.artifact_gguf_filename(tag, "Q8_0") == (
            "kotoha-lfm2-350m-v2-Q8_0.gguf"
        )
        assert "kotoha-lfm2-350m-kotoha-lfm2-350m" not in mv2.artifact_metrics_filename(tag)

    def test_empty_tag_is_rejected(self):
        with pytest.raises(ValueError):
            mv2.normalize_artifact_tag("kotoha-lfm2-350m-")


# --------------------------------------------------------------------------
# Artifact collection + SHA-256-verifying local reassembly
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
    def test_streams_manifest_then_all_files(self, fake_out_dir: Path):
        frames = list(mv2.collect_artifacts(fake_out_dir, "unit"))
        assert frames[0][0] == "sha256"
        manifest = json.loads(frames[0][1].decode("utf-8"))
        assert manifest["metrics"]["best_checkpoint"] == "ckpt_stage3"
        assert manifest["files"]["q4"]["filename"] == (
            "kotoha-lfm2-350m-unit-Q4_K_M.gguf"
        )
        assert manifest["files"]["q4"]["size"] == len(b"Q4" * 128)
        assert manifest["files"]["q4"]["sha256"] == hashlib.sha256(b"Q4" * 128).hexdigest()

        q4 = b"".join(payload for kind, payload in frames[1:] if kind == "q4")
        q8 = b"".join(payload for kind, payload in frames[1:] if kind == "q8")
        assert q4 == b"Q4" * 128
        assert q8 == b"Q8" * 128
        assert all(len(payload) <= mv2.CHUNK_SIZE for _, payload in frames[1:])

    def test_prefixed_tag_collects_the_same_canonical_files(self, fake_out_dir: Path):
        frames = list(mv2.collect_artifacts(fake_out_dir, "kotoha-lfm2-350m-unit"))
        manifest = json.loads(frames[0][1].decode("utf-8"))
        assert manifest["files"]["q4"]["filename"] == (
            "kotoha-lfm2-350m-unit-Q4_K_M.gguf"
        )

    def test_legacy_double_prefixed_trainer_output_is_found_but_canonicalized(
        self, tmp_path: Path,
    ):
        out = tmp_path / "out"
        out.mkdir()
        raw_tag = "kotoha-lfm2-350m-legacy"
        double_stem = f"kotoha-lfm2-350m-{raw_tag}"
        (out / f"{double_stem}-metrics.json").write_text("{\"ok\": true}", encoding="utf-8")
        (out / f"{double_stem}-Q4_K_M.gguf").write_bytes(b"q4")

        frames = list(mv2.collect_artifacts(out, raw_tag))
        manifest = json.loads(frames[0][1].decode("utf-8"))
        assert manifest["files"]["q4"]["filename"] == (
            "kotoha-lfm2-350m-legacy-Q4_K_M.gguf"
        )
        result = mv2.consume_artifact_stream(frames, tmp_path / "models", raw_tag)
        assert Path(result["files"]["q4"]).name == "kotoha-lfm2-350m-legacy-Q4_K_M.gguf"
        assert Path(result["metrics_path"]).name == "kotoha-lfm2-350m-legacy-metrics.json"

    def test_missing_gguf_is_omitted_from_manifest(self, fake_out_dir: Path):
        (fake_out_dir / "kotoha-lfm2-350m-unit-Q8_0.gguf").unlink()
        frames = list(mv2.collect_artifacts(fake_out_dir, "unit"))
        manifest = json.loads(frames[0][1].decode("utf-8"))
        assert "q4" in manifest["files"]
        assert "q8" not in manifest["files"]

    def test_missing_metrics_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            list(mv2.collect_artifacts(tmp_path, "nope"))

    def test_iter_file_chunks_uses_requested_size(self, tmp_path: Path):
        path = tmp_path / "blob.bin"
        path.write_bytes(b"abcdefghijklmnopqrst")
        frames = list(mv2.iter_file_chunks(path, "q4", chunk_size=7))
        assert frames == [
            ("q4", b"abcdefg"), ("q4", b"hijklmn"), ("q4", b"opqrst"),
        ]

    def test_realistic_chunk_size(self):
        assert mv2.CHUNK_SIZE == 16 * 1024 * 1024


class TestConsumeArtifactStream:
    def test_round_trip(self, tmp_path: Path):
        payloads = {"q4": b"q4-bytes" * 20, "q8": b"q8-bytes" * 20}
        metrics = {"best_checkpoint": "ckpt_stage3", "wall_minutes": 1.5}
        stream = make_stream(payloads, "roundtrip", metrics=metrics)
        result = mv2.consume_artifact_stream(stream, tmp_path / "models", "roundtrip")

        assert Path(result["files"]["q4"]).read_bytes() == payloads["q4"]
        assert Path(result["files"]["q8"]).read_bytes() == payloads["q8"]
        assert Path(result["files"]["q4"]).name == (
            "kotoha-lfm2-350m-roundtrip-Q4_K_M.gguf"
        )
        written_metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
        assert written_metrics == metrics
        assert Path(result["metrics_path"]).name == (
            "kotoha-lfm2-350m-roundtrip-metrics.json"
        )

    def test_prefixed_output_tag_still_writes_single_prefix_metrics(self, tmp_path: Path):
        stream = make_stream({"q4": b"q4"}, "v2")
        result = mv2.consume_artifact_stream(
            stream, tmp_path, "kotoha-lfm2-350m-v2",
        )
        assert Path(result["metrics_path"]).name == "kotoha-lfm2-350m-v2-metrics.json"
        assert not (tmp_path / "kotoha-lfm2-350m-kotoha-lfm2-350m-v2-metrics.json").exists()

    def test_missing_q8_is_skipped(self, tmp_path: Path):
        stream = make_stream({"q4": b"q4"}, "partial")
        result = mv2.consume_artifact_stream(stream, tmp_path, "partial")
        assert "q4" in result["files"]
        assert "q8" not in result["files"]
        assert not (tmp_path / "kotoha-lfm2-350m-partial-Q8_0.gguf").exists()

    def test_checksum_mismatch_raises(self, tmp_path: Path):
        payload = b"A" * 33
        files = {"q4": {"filename": "x.gguf", "sha256": "0" * 64, "size": len(payload)}}
        manifest = mv2.build_artifact_meta(files, {})
        with pytest.raises(ValueError, match="sha256"):
            mv2.consume_artifact_stream(
                [("sha256", manifest), ("q4", payload)], tmp_path, "t",
            )

    def test_size_mismatch_raises(self, tmp_path: Path):
        payload = b"B" * 10
        files = {
            "q4": {
                "filename": "x.gguf",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size": 99,
            },
        }
        manifest = mv2.build_artifact_meta(files, {})
        with pytest.raises(ValueError, match="size"):
            mv2.consume_artifact_stream(
                [("sha256", manifest), ("q4", payload)], tmp_path, "t",
            )

    def test_missing_manifest_raises(self, tmp_path: Path):
        with pytest.raises(ValueError, match="sha256 manifest"):
            mv2.consume_artifact_stream([("q4", b"x")], tmp_path, "t")

    def test_unknown_tag_raises(self, tmp_path: Path):
        manifest = mv2.build_artifact_meta({}, {})
        with pytest.raises(ValueError, match="unexpected tag"):
            mv2.consume_artifact_stream(
                [("sha256", manifest), ("q9", b"x")], tmp_path, "t",
            )


# --------------------------------------------------------------------------
# Container-side runner (offline: exercise with a stub trainer script)
# --------------------------------------------------------------------------


class TestRunRemoteImpl:
    def test_data_files_written_and_artifacts_stream(self, tmp_path: Path):
        remote = tmp_path / "kotoha_v2"
        out = remote / "out"

        # Stub trainer: emulates colab_train_kotoha_v2.py by writing artifacts.
        stub = tmp_path / "stub_trainer.py"
        stub.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv\n"
            "out = Path(argv[argv.index('--out-dir') + 1])\n"
            "tag = argv[argv.index('--tag') + 1]\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "(out / 'tag.txt').write_text(tag)\n"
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
            "--tag", "kotoha-lfm2-350m-stub",
        ]

        frames = list(mv2.run_remote_impl(banned, stage3, argv, remote_dir=remote))

        assert (out / "tag.txt").read_text(encoding="utf-8") == "stub"
        assert (remote / "banned_strings.json").read_bytes() == banned
        assert (remote / "stage3_hard_negatives.jsonl.gz").read_bytes() == stage3
        assert frames[0][0] == "sha256"
        manifest = json.loads(frames[0][1].decode("utf-8"))
        assert manifest["metrics"] == {"ok": True}
        assert manifest["files"]["q4"]["filename"] == (
            "kotoha-lfm2-350m-stub-Q4_K_M.gguf"
        )
        assert b"".join(payload for kind, payload in frames[1:] if kind == "q4") == b"q4"
        assert b"".join(payload for kind, payload in frames[1:] if kind == "q8") == b"q8"

    def test_nonzero_exit_raises(self, tmp_path: Path):
        remote = tmp_path / "r"
        argv = [sys.executable, "-c", "import sys; sys.exit(3)", "--tag", "x"]
        with pytest.raises(RuntimeError, match="exited with code 3"):
            list(mv2.run_remote_impl(b"{}", b"", argv, remote_dir=remote))


# --------------------------------------------------------------------------
# Local orchestration consumes the remote generator inside app.run()
# --------------------------------------------------------------------------


class TestExecuteRun:
    def test_remote_gen_stream_is_consumed_inside_app_run(
        self, monkeypatch, tmp_path: Path,
    ):
        banned = tmp_path / "banned.json"
        hard = tmp_path / "hard.jsonl.gz"
        banned.write_text("[]", encoding="utf-8")
        hard.write_bytes(gzip.compress(b"{}\n"))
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

        def remote_gen(banned_bytes, stage3_bytes, argv):
            assert events == ["output", "started"]
            assert banned_bytes == b"[]"
            assert stage3_bytes == gzip.compress(b"{}\n")
            assert argv[argv.index("--tag") + 1] == "e2e"
            events.append("streamed")
            yield from make_stream(
                {"q4": b"Q4", "q8": b"Q8"}, "e2e",
                metrics={"best_checkpoint": "ckpt_stage3", "wall_minutes": 2.0},
            )

        monkeypatch.setattr(
            mv2, "modal", SimpleNamespace(enable_output=enable_output),
        )
        monkeypatch.setattr(mv2, "_app", SimpleNamespace(run=run), raising=False)
        monkeypatch.setattr(
            mv2, "train_l4", SimpleNamespace(remote_gen=remote_gen), raising=False,
        )

        written = mv2._execute_run(
            preset="v2_smoke",
            max_minutes=5,
            stage1_eval_every=None,
            tag="kotoha-lfm2-350m-e2e",
            gpu="L4",
            out_dir=str(tmp_path / "models"),
            banned_path=str(banned),
            hard_negatives=str(hard),
        )

        assert events == ["output", "started", "streamed", "stopped"]
        models = tmp_path / "models"
        assert (models / "kotoha-lfm2-350m-e2e-Q4_K_M.gguf").read_bytes() == b"Q4"
        assert (models / "kotoha-lfm2-350m-e2e-Q8_0.gguf").read_bytes() == b"Q8"
        assert (models / "kotoha-lfm2-350m-e2e-metrics.json").is_file()
        assert not (models / "kotoha-lfm2-350m-kotoha-lfm2-350m-e2e-metrics.json").exists()
        assert written["metrics"].endswith("kotoha-lfm2-350m-e2e-metrics.json")
