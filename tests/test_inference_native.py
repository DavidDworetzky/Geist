"""Opt-in two-process native qualification against a preinstalled Qwen3 GGUF."""

import json
import os
import subprocess
import sys
import threading
from queue import Queue

import pytest

from app.inference_client import Confirm, Target, inspect_target, pair, record_path, transport


def host_command():
    binary = os.getenv("GEIST_TEST_INFERENCE_BINARY")
    return [binary] if binary else [sys.executable, "-m", "app.cli"]


def _link_model(src: str, dst) -> None:
    try:
        os.link(src, dst)
    except OSError as exc:
        try:
            dst.symlink_to(src)
        except OSError:
            pytest.skip(f"cannot link or symlink model into temp dir: {exc}")


@pytest.mark.skipif(
    not os.getenv("GEIST_TEST_INFERENCE_GGUF"), reason="requires installed Qwen3 4B and llama.cpp"
)
def test_native_memoryless_host(tmp_path, monkeypatch):
    artifact = "qwen3-4b-q4-k-m"
    root = tmp_path / "host"
    weights = root / "models" / "artifacts" / artifact / "Qwen3-4B-Q4_K_M.gguf"
    weights.parent.mkdir(parents=True)
    _link_model(os.environ["GEIST_TEST_INFERENCE_GGUF"], weights)
    blocked = tmp_path / "database-unavailable"
    blocked.write_text("Cannot create a database under a regular file")
    env = dict(
        os.environ,
        GEIST_DATA_DIR=str(root),
        SQLITE_DATABASE_PATH=str(blocked / "db.sqlite"),
        GEIST_MODEL_HOME=str(root / "models"),
        GEIST_LLAMA_CONTEXT_SIZE="2048",
    )
    monkeypatch.setenv("GEIST_DATA_DIR", str(tmp_path / "client"))
    process = subprocess.Popen(
        [
            *host_command(),
            "inference-server",
            "--model",
            artifact,
            "--host",
            "127.0.0.1",
            "--port",
            "0",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    lines = Queue()

    def read():
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    try:
        while True:
            line = lines.get(timeout=180)
            assert line is not None, "Host exited before readiness"
            if line.startswith('{"event":'):
                ready = json.loads(line)
                break
        target = Target(host="127.0.0.1", port=ready["port"])
        fingerprint = inspect_target(target)["fingerprint"]
        assert fingerprint == ready["fingerprint"]
        confirmed = Confirm(**target.model_dump(), fingerprint=fingerprint)
        pending = pair(confirmed)
        assert pending["status"] == "pending"
        process.stdin.write("approve " + pending["code"] + "\n")
        process.stdin.flush()
        while "Accepted" not in (lines.get(timeout=10) or ""):
            pass
        paired = pair(confirmed)
        assert paired["status"] == "paired"
        # This record is freshly generated in the temporary test profile.
        peer = json.loads(record_path(fingerprint).read_text())
        with transport(peer["cert"]) as client:
            client.headers["Authorization"] = "Bearer " + peer["token"]
            response = client.post(
                peer["base"] + "/v1/chat/completions",
                json={
                    "model": paired["model"],
                    "messages": [{"role": "user", "content": "Reply with Hello. /no_think"}],
                    "max_tokens": 128,
                    "temperature": 0,
                },
            )
            response.raise_for_status()
            assert response.json()["choices"][0]["message"]["content"]
        assert not list(root.rglob("*.sqlite*"))
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@pytest.mark.skipif(
    not os.getenv("GEIST_TEST_INFERENCE_GGUF"), reason="requires installed Qwen3 4B and llama.cpp"
)
def test_native_desktop_host_and_restore(tmp_path):
    import socket
    import sqlite3
    import time

    import httpx

    artifact = "qwen3-4b-q4-k-m"
    weights = tmp_path / "models" / "artifacts" / artifact / "Qwen3-4B-Q4_K_M.gguf"
    weights.parent.mkdir(parents=True)
    _link_model(os.environ["GEIST_TEST_INFERENCE_GGUF"], weights)
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    # This is a disposable normal client profile; the headless test above uses an unusable DB.
    env = dict(
        os.environ,
        GEIST_DATA_DIR=str(tmp_path),
        GEIST_MODEL_HOME=str(tmp_path / "models"),
        SQLITE_DATABASE_PATH=str(tmp_path / "geist.sqlite3"),
        GEIST_LLAMA_CONTEXT_SIZE="2048",
    )
    for var in ("DATABASE_URL", "POSTGRES_URL", "GEIST_DATABASE_PROVIDER"):
        env.pop(var, None)
    process = subprocess.Popen(
        [
            *host_command(),
            "serve",
            "--managed-stdio",
            "--api-only",
            "--data-dir",
            str(tmp_path),
        ],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    events = Queue()
    diagnostics = []

    def read():
        for line in process.stdout:
            if (
                diagnostics
                and "Traceback" in " ".join(diagnostics[-18:])
                or any(
                    word in line
                    for word in (
                        "Error",
                        "waiting",
                        "shutdown",
                        "Shutting",
                        "geist.inference.",
                        "Traceback",
                    )
                )
            ):
                diagnostics.append(line.strip()[:200])
            if line.startswith("{"):
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                events.put(event)
                if event.get("event") == "geist.inference.suspend-sync":
                    process.stdin.write("geist.sync.suspended\n")
                    process.stdin.flush()
        events.put(None)

    threading.Thread(target=read, daemon=True).start()

    def wait_state(client, expected):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            try:
                state = client.get("/api/v1/inference-hosts/status").json()
                if state.get("state") == expected:
                    return state
                assert not state.get("error"), state.get("error")
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(0.15)
        pytest.fail(f"Timed out waiting for {expected}: {diagnostics[-22:]}")

    try:
        ready = events.get(timeout=120)
        assert ready and ready["event"] == "geist.ready"
        with httpx.Client(base_url=ready["origin"], trust_env=False, timeout=120) as client:
            assert wait_state(client, "normal")
            history = '[{"role":"user","content":"private host transcript sentinel"}]'
            with sqlite3.connect(tmp_path / "geist.sqlite3") as database:
                cursor = database.execute(
                    "INSERT INTO chat_session (chat_history, memory_enabled, memory_mode, memory_revision, memory_processed_revision) VALUES (?, 0, 'private', 0, 0)",
                    (history,),
                )
                session_id = cursor.lastrowid
            result = client.post(
                "/api/v1/inference-hosts/start",
                json={"model": artifact, "host": "127.0.0.1", "port": port},
            )
            assert result.status_code == 202, result.text
            assert wait_state(client, "ready")["port"] == port
            assert client.post("/api/v1/inference-hosts/stop").is_success
            assert wait_state(client, "normal")
            assert client.get("/health/ready").is_success
            with sqlite3.connect(tmp_path / "geist.sqlite3") as database:
                assert database.execute(
                    "SELECT chat_history FROM chat_session WHERE chat_session_id = ?", (session_id,)
                ).fetchone() == (history,)
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
