"""Conversion backends for the Kotoha evaluation harness.

Two backends implement the same tiny interface (``__enter__`` / ``predict`` /
``__exit__``) so the runner does not care what is doing the conversion:

``LlamaZenzBackend``
    Runs ``llama-server`` on an ephemeral loopback port with a Zenz GGUF and
    speaks the ``/completion`` API in the zenz-v3 prompt format. Used to measure
    the current model baselines.

``KotohaCliBackend``
    Keeps a Kotoha CLI process alive in ``convert --jsonl`` mode and exchanges
    one JSON object per line with it, so Rust-side evaluation pays model load
    cost exactly once instead of once per item.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence

import httpx

from .prompts import build_prompt, n_predict_for, STOP_TOKENS

__all__ = [
    "Prediction",
    "Backend",
    "LlamaZenzBackend",
    "KotohaCliBackend",
    "create_backend",
    "find_free_port",
]

DEFAULT_SERVER_BIN = "llama-server"
HEALTH_TIMEOUT_S = 180.0
REQUEST_TIMEOUT_S = 180.0
SHUTDOWN_GRACE_S = 10.0


def _clean_env() -> dict[str, str]:
    """Environment for child processes with library-path overrides removed.

    Bundled runtimes sometimes export an ``LD_LIBRARY_PATH`` pointing at their
    own ``libstdc++``; system binaries like ``llama-server`` then fail to load
    with ``GLIBCXX_x.y.z not found``. The child gets the system loader config.
    """
    env = {key: value for key, value in os.environ.items() if key != "LD_LIBRARY_PATH"}
    env.setdefault("LC_ALL", "C.UTF-8")
    return env


def find_free_port(host: str = "127.0.0.1") -> int:
    """Ask the kernel for an unused TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@dataclass
class Prediction:
    """A single conversion result plus the timing that produced it."""

    text: str
    latency_ms: float
    raw: Mapping[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return f"Prediction({self.text!r}, {self.latency_ms:.1f}ms)"


class Backend(Protocol):
    name: str

    def __enter__(self) -> "Backend": ...

    def __exit__(self, *exc_info: object) -> None: ...

    def predict(self, reading: str, context_text: str = "", **item: Any) -> Prediction: ...

    def warmup(self, rounds: int = 3) -> None: ...


class LlamaZenzBackend:
    """Zenz GGUF backend driven through a private ``llama-server`` instance."""

    name = "llama_zenz"

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        ngl: int = 0,
        threads: int = 4,
        ctx: int = 512,
        device: str | None = None,
        server_bin: str | os.PathLike[str] = DEFAULT_SERVER_BIN,
        health_timeout: float = HEALTH_TIMEOUT_S,
        request_timeout: float = REQUEST_TIMEOUT_S,
        extra_args: Sequence[str] = (),
    ) -> None:
        self.model = Path(model).expanduser()
        if not self.model.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model}")
        resolved_bin = str(server_bin)
        if os.sep in resolved_bin:
            if not Path(resolved_bin).is_file():
                raise FileNotFoundError(f"llama-server binary not found: {resolved_bin}")
        else:
            located = shutil.which(resolved_bin)
            if located is None:
                raise FileNotFoundError(f"llama-server binary not on PATH: {resolved_bin}")
            resolved_bin = located
        self.server_bin = resolved_bin
        self.ngl = ngl
        self.threads = threads
        self.ctx = ctx
        self.device = device
        self.health_timeout = health_timeout
        self.request_timeout = request_timeout
        self.extra_args = tuple(extra_args)

        self.port = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._client: httpx.Client | None = None
        self._log: Any = None
        self._startup_ms = 0.0

    # -- lifecycle ---------------------------------------------------------

    def _build_command(self) -> list[str]:
        command = [
            self.server_bin,
            "-m",
            str(self.model),
            "-c",
            str(self.ctx),
            "-ngl",
            str(self.ngl),
            "-t",
            str(self.threads),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-webui",
        ]
        if self.device:
            command.extend(["--device", self.device])
        command.extend(self.extra_args)
        return command

    def __enter__(self) -> "LlamaZenzBackend":
        self.port = find_free_port()
        self._log = tempfile.TemporaryFile()
        started = time.perf_counter()
        self._process = subprocess.Popen(
            self._build_command(),
            stdout=self._log,
            stderr=subprocess.STDOUT,
            env=_clean_env(),
            start_new_session=True,
        )
        try:
            self._await_healthy()
        except Exception:
            self._shutdown()
            raise
        self._startup_ms = (time.perf_counter() - started) * 1000.0
        self._client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}",
            timeout=httpx.Timeout(self.request_timeout),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
        )
        return self

    def _await_healthy(self) -> None:
        assert self._process is not None
        deadline = time.monotonic() + self.health_timeout
        last_error = "no response"
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited during startup (code {self._process.returncode}):\n"
                    f"{self.log_tail()}"
                )
            try:
                response = httpx.get(
                    f"http://127.0.0.1:{self.port}/health",
                    timeout=2.0,
                    trust_env=False,
                )
                if response.status_code == 200:
                    return
                last_error = f"HTTP {response.status_code}"
            except httpx.HTTPError as error:
                last_error = str(error)
            time.sleep(0.1)
        raise TimeoutError(
            f"llama-server not healthy after {self.health_timeout:.0f}s ({last_error}):\n"
            f"{self.log_tail()}"
        )

    def log_tail(self, limit: int = 4000) -> str:
        """Return the tail of the server log, for diagnostics on failure."""
        if self._log is None:
            return ""
        with contextlib.suppress(Exception):
            self._log.flush()
            self._log.seek(0)
            data = self._log.read()
            if isinstance(data, bytes):
                return data[-limit:].decode("utf-8", "replace")
            return str(data)[-limit:]
        return ""

    def _shutdown(self) -> None:
        """Terminate the server and prove its process group is gone."""
        process = self._process
        if process is not None and process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            try:
                process.wait(timeout=SHUTDOWN_GRACE_S)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(os.getpgid(process.pid), signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=SHUTDOWN_GRACE_S)
        if process is not None:
            self._assert_process_group_gone(process.pid)
            self._process = None
        if self._log is not None:
            with contextlib.suppress(Exception):
                self._log.close()
            self._log = None

    @staticmethod
    def _assert_process_group_gone(pid: int) -> None:
        """Raise if anything still answers on the server's process group."""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                return
            time.sleep(0.05)
        raise RuntimeError(f"llama-server process group {pid} survived shutdown")

    def __exit__(self, *exc_info: object) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        self._shutdown()

    # -- inference ---------------------------------------------------------

    def predict(self, reading: str, context_text: str = "", **_: Any) -> Prediction:
        if self._client is None:
            raise RuntimeError("backend is not running; use it as a context manager")
        payload = {
            "prompt": build_prompt(reading, context_text),
            "n_predict": n_predict_for(reading),
            "temperature": 0.0,
            "top_k": 1,
            "stop": list(STOP_TOKENS),
            "cache_prompt": True,
            "stream": False,
        }
        started = time.perf_counter()
        response = self._client.post("/completion", json=payload)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.raise_for_status()
        body = response.json()
        text = str(body.get("content") or "")
        timings = body.get("timings") or {}
        return Prediction(
            text=text,
            latency_ms=elapsed_ms,
            raw={
                "prompt_n": timings.get("prompt_n"),
                "predicted_n": timings.get("predicted_n"),
                "prompt_ms": timings.get("prompt_ms"),
                "predicted_ms": timings.get("predicted_ms"),
            },
        )

    def warmup(self, rounds: int = 3) -> None:
        """Prime graphs/KV cache so measured latency excludes cold start.

        Alternates short and long-context prompts so both prompt sizes have
        been through the decoder before the first measured item.
        """
        for index in range(rounds):
            if index % 2:
                self.predict(
                    "キョウハナガイブンショウヲカクタメニキーボードヲツカッテイル",
                    "この文書は日本語の入力変換の品質を確かめるためのものである。",
                )
            else:
                self.predict("キョウハイイテンキデス", "")

    @property
    def startup_ms(self) -> float:
        return self._startup_ms


class KotohaCliBackend:
    """Persistent ``<binary> convert --jsonl`` subprocess backend.

    Protocol: one JSON object per line on stdin, one JSON object per line on
    stdout. Request ``{"input": <reading>, "context": <text>}``; response
    ``{"output": <converted text>}``. Set ``send_metadata=True`` to also send
    ``history`` and ``app_domain`` for binaries that use them.
    """

    name = "kotoha_cli"

    def __init__(
        self,
        binary: str | os.PathLike[str],
        *,
        extra_args: Sequence[str] = (),
        send_metadata: bool = False,
        request_timeout: float = REQUEST_TIMEOUT_S,
    ) -> None:
        resolved = str(binary)
        if os.sep not in resolved:
            located = shutil.which(resolved)
            if located is None:
                raise FileNotFoundError(f"kotoha binary not on PATH: {resolved}")
            resolved = located
        if not Path(resolved).is_file():
            raise FileNotFoundError(f"kotoha binary not found: {resolved}")
        self.binary = resolved
        self.extra_args = tuple(extra_args)
        self.send_metadata = send_metadata
        self.request_timeout = request_timeout
        self._process: subprocess.Popen[str] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=64)
        self._stderr_thread: threading.Thread | None = None
        self._request_id = 0

    def __enter__(self) -> "KotohaCliBackend":
        self._process = subprocess.Popen(
            [self.binary, "convert", "--jsonl", *self.extra_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=_clean_env(),
        )
        self._drain_stderr()
        return self

    def _drain_stderr(self) -> None:
        stream = self._process.stderr if self._process is not None else None
        if stream is None:
            return

        def pump() -> None:
            for line in stream:
                self._stderr_tail.append(line.rstrip("\n"))

        self._stderr_thread = threading.Thread(target=pump, name="kotoha-stderr", daemon=True)
        self._stderr_thread.start()

    def _stderr_text(self) -> str:
        return "\n".join(self._stderr_tail)

    def predict(self, reading: str, context_text: str = "", **item: Any) -> Prediction:
        process = self._process
        if process is None or process.stdin is None or process.stdout is None:
            raise RuntimeError("backend is not running; use it as a context manager")
        request: dict[str, Any] = {"input": reading, "context": context_text}
        if self.send_metadata:
            history = item.get("history") or ()
            request["history"] = [
                {"reading": pair.get("reading", ""), "surface": pair.get("surface", "")}
                for pair in history
            ]
            request["app_domain"] = item.get("app_domain") or "generic"
            request["id"] = item.get("id") or str(self._request_id)
        self._request_id += 1

        started = time.perf_counter()
        try:
            process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError(
                f"kotoha CLI pipe failed: {error}\nstderr:\n{self._stderr_text()}"
            ) from error
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        if not line:
            raise RuntimeError(
                "kotoha CLI closed its stdout (exit code "
                f"{process.poll()})\nstderr:\n{self._stderr_text()}"
            )
        try:
            body = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"kotoha CLI returned invalid JSON: {line!r}") from error
        text = body.get("output")
        if text is None:
            text = body.get("surface")
        if text is None:
            raise RuntimeError(f"kotoha CLI response has no 'output': {line!r}")
        return Prediction(text=str(text), latency_ms=elapsed_ms, raw=body)

    def warmup(self, rounds: int = 3) -> None:
        for index in range(rounds):
            if index % 2:
                self.predict(
                    "キョウハナガイブンショウヲカクタメニキーボードヲツカッテイル",
                    "この文書は日本語の入力変換の品質を確かめるためのものである。",
                )
            else:
                self.predict("キョウハイイテンキデス", "")

    def __exit__(self, *exc_info: object) -> None:
        process = self._process
        if process is None:
            return
        if process.stdin is not None:
            with contextlib.suppress(Exception):
                process.stdin.close()
        try:
            process.wait(timeout=SHUTDOWN_GRACE_S)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=SHUTDOWN_GRACE_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self._process = None


def create_backend(
    name: str,
    *,
    model: str | os.PathLike[str] | None = None,
    ngl: int = 0,
    threads: int = 4,
    device: str | None = None,
    binary: str | os.PathLike[str] | None = None,
    send_metadata: bool = False,
    extra_args: Sequence[str] = (),
) -> Backend:
    """Construct a backend by CLI name."""
    if name == "llama_zenz":
        if model is None:
            raise ValueError("llama_zenz requires --model")
        return LlamaZenzBackend(model, ngl=ngl, threads=threads, device=device)
    if name == "kotoha_cli":
        if binary is None:
            raise ValueError("kotoha_cli requires --binary")
        return KotohaCliBackend(binary, extra_args=extra_args, send_metadata=send_metadata)
    raise ValueError(f"unknown backend {name!r}; choose llama_zenz or kotoha_cli")
