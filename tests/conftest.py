"""Shared pytest fixtures: a tiny HTTP harness serving tests/mock_gambit.html.

The harness records clicks posted by the mock table (``POST /__action``) and
can push new table states to the auto-player's browser (``POST /__set`` ->
mock polls ``GET /__state`` when opened with ``?remote=1``).  That lets the
E2E tests observe real clicks from a *separate* Chromium process without ever
sharing a browser handle.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MOCK_HTML = PROJECT_ROOT / "tests" / "mock_gambit.html"


class MockGambitServer:
    """Threaded HTTP server for the mock table + telemetry/control endpoints."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.actions: list[dict[str, Any]] = []
        self.state: dict[str, Any] | None = None
        harness = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # keep pytest output clean
                return

            def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/tests/mock_gambit.html", "/mock_gambit.html", "/"):
                    self._send(200, MOCK_HTML.read_bytes(), "text/html; charset=utf-8")
                    return
                if path == "/__actions":
                    with harness.lock:
                        payload = list(harness.actions)
                    self._send(200, json.dumps(payload).encode("utf-8"))
                    return
                if path == "/__state":
                    with harness.lock:
                        payload = harness.state
                    self._send(200, json.dumps(payload).encode("utf-8"))
                    return
                self._send(404, b'{"error":"not found"}')

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    length = 0
                raw = self.rfile.read(length) if length > 0 else b""
                try:
                    data = json.loads(raw.decode("utf-8") or "null")
                except (ValueError, UnicodeDecodeError):
                    data = None
                if path == "/__action":
                    if isinstance(data, dict):
                        record = dict(data)
                        record["_received_at"] = time.time()
                        with harness.lock:
                            harness.actions.append(record)
                    self._send(200, b'{"ok":true}')
                    return
                if path == "/__set":
                    with harness.lock:
                        harness.state = data if isinstance(data, dict) else None
                    self._send(200, b'{"ok":true}')
                    return
                if path == "/__reset":
                    with harness.lock:
                        harness.actions.clear()
                        harness.state = None
                    self._send(200, b'{"ok":true}')
                    return
                self._send(404, b'{"error":"not found"}')

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    # -- URLs --------------------------------------------------------------
    def url(self, scenario: str = "flop", *, remote: bool = False, extra: str = "") -> str:
        url = f"http://127.0.0.1:{self.port}/tests/mock_gambit.html?scenario={scenario}"
        if remote:
            url += "&remote=1"
        return url + extra

    # -- telemetry / control ------------------------------------------------
    def reset(self) -> None:
        with self.lock:
            self.actions.clear()
            self.state = None

    def snapshot_actions(self) -> list[dict[str, Any]]:
        with self.lock:
            return list(self.actions)

    def set_state(self, state: dict[str, Any] | None) -> None:
        with self.lock:
            self.state = dict(state) if state is not None else None

    def wait_for_actions(self, count: int, timeout: float = 25.0) -> list[dict[str, Any]]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if len(self.actions) >= count:
                    return list(self.actions)
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {count} action(s); got {self.snapshot_actions()!r}")

    def close(self) -> None:
        try:
            self._httpd.shutdown()
        finally:
            self._httpd.server_close()
            self._thread.join(timeout=3)


@pytest.fixture()
def mock_server() -> Iterable[MockGambitServer]:
    server = MockGambitServer()
    try:
        yield server
    finally:
        server.close()


# ---------------------------------------------------------------------------
# Auto-player subprocess helpers
# ---------------------------------------------------------------------------

def bot_env(profile_dir: Path, **extra: str) -> dict[str, str]:
    """Environment for a headless, uncoloured, isolated-profile bot run."""
    profiles_path = profile_dir.parent / (profile_dir.name + "_bot_profiles.json")
    env = os.environ.copy()
    env.update(
        {
            "GAMBIT_BOT_HEADLESS": "1",
            "GAMBIT_BOT_PROFILE_DIR": str(profile_dir),
            "GAMBIT_BOT_PROFILES_PATH": str(profiles_path),
            "GAMBIT_BOT_COLOR": "0",
            "NO_COLOR": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    env.update(extra)
    return env


def bot_cmd(*args: str) -> list[str]:
    return [sys.executable, "-m", "bot.autoplayer", *args]


def run_bot(*args: str, profile_dir: Path, timeout: float = 60.0, input_text: str | None = None,
            env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run the auto-player to completion (use with --once / --inspect)."""
    env = bot_env(profile_dir, **(env_extra or {}))
    return subprocess.run(
        bot_cmd(*args),
        cwd=str(PROJECT_ROOT),
        env=env,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class RunningBot:
    """A live auto-player subprocess that can be stopped with SIGINT."""

    def __init__(self, *args: str, profile_dir: Path) -> None:
        self.started_at = time.time()
        self.proc = subprocess.Popen(
            bot_cmd(*args),
            cwd=str(PROJECT_ROOT),
            env=bot_env(profile_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def interrupt(self, timeout: float = 15.0) -> tuple[int, str]:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
        try:
            out, _ = self.proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, _ = self.proc.communicate(timeout=5)
            raise AssertionError(f"bot did not exit after SIGINT; output:\n{out}")
        return self.proc.returncode, out or ""

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            pass


def parse_json_lines(output: str) -> list[dict[str, Any]]:
    """Collect the ``JSON {...}`` lines printed by ``--json``."""
    out: list[dict[str, Any]] = []
    for line in output.splitlines():
        if line.startswith("JSON "):
            out.append(json.loads(line[5:]))
    return out
