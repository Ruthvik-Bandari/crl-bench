"""The SLURM job script, driven with stub ``apptainer`` and ``curl`` programs on PATH."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "slurm" / "vllm_serve_and_run.sbatch"
BASH = shutil.which("bash") or "bash"
pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None or shutil.which("rsync") is None, reason="needs bash and rsync"
)

APPTAINER_STUB = """#!/bin/bash
echo "$@" > "$STUB_DIR/apptainer.args"
echo $$ > "$STUB_DIR/server.pid"
[ -n "${STUB_NEVER_READY:-}" ] || touch "$STUB_DIR/ready"
exec sleep 300
"""
# curl never answers before the server stub has recorded its pid. Otherwise a short
# READY_TIMEOUT_S can expire while the stub is still starting (slow or loaded machine), the script
# kills it before server.pid exists, and the test has no pid to check. The wait is only an upper
# bound (30 s); it normally ends as soon as the file appears.
CURL_STUB = """#!/bin/bash
echo "$@" >> "$STUB_DIR/curl.args"
for _ in $(seq 300); do [ -s "$STUB_DIR/server.pid" ] && break; sleep 0.1; done
[ -f "$STUB_DIR/ready" ]
"""


class Env:
    def __init__(self, tmp: Path, port: int = 8000) -> None:
        self.stub = tmp / "stub"
        (self.stub / "bin").mkdir(parents=True)
        for name, body in (("apptainer", APPTAINER_STUB), ("curl", CURL_STUB)):
            f = self.stub / "bin" / name
            f.write_text(body)
            f.chmod(0o755)
        self.src = tmp / "src"
        (self.src / "configs").mkdir(parents=True)
        (self.src / "configs" / "models.yaml").write_text(
            f"m1:\n  base_url: http://localhost:{port}/v1\n  model: org/model\n  revision: abc123\n"
        )
        (self.src / "marker.txt").write_text("hello")
        (self.src / "runs").mkdir()
        (self.src / "runs" / "top.txt").write_text("cache")
        (self.src / "src" / "pkg" / "runs").mkdir(parents=True)
        (self.src / "src" / "pkg" / "runs" / "mod.py").write_text("X = 1")
        self.scratch = tmp / "scratch"
        self.scratch.mkdir()
        (self.scratch / "img.sif").write_text("")
        self.env = {
            **os.environ,
            "PATH": f"{self.stub / 'bin'}:{os.environ['PATH']}",
            "STUB_DIR": str(self.stub),
            "SCRATCH": str(self.scratch),
            "APPTAINER_IMAGE": str(self.scratch / "img.sif"),
            "SLURM_SUBMIT_DIR": str(self.src),
            "MODEL": "org/model",
            "REVISION": "abc123",
            "MODEL_ALIAS": "m1",
            "PYTHON": sys.executable,
            "READY_TIMEOUT_S": "20",
            "READY_POLL_S": "0.1",
        }

    def run(self, cmd: str, **extra: str) -> subprocess.CompletedProcess[str]:
        env = {**self.env, "CMD": cmd, **extra}
        return subprocess.run(  # noqa: S603 - our own script and stubs
            [BASH, str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60, check=False
        )

    def server_alive(self) -> bool:
        pid = int((self.stub / "server.pid").read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        return True

    def wait_server_dead(self, timeout: float = 10.0) -> bool:
        """Poll until the stub server is gone (the script stops it before it exits)."""
        deadline = time.monotonic() + timeout
        while self.server_alive():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True


def test_success_runs_cmd_in_scratch_copy_and_stops_server(tmp_path: Path) -> None:
    e = Env(tmp_path)
    r = e.run("cat marker.txt && pwd")
    assert r.returncode == 0, r.stderr
    assert "hello" in r.stdout
    assert str(e.scratch / "work") in r.stdout  # ran in the scratch working copy
    assert "OPENAI_BASE_URL" not in SCRIPT.read_text()
    args = (e.stub / "apptainer.args").read_text()
    assert "--revision abc123" in args
    assert "vllm serve org/model" in args
    assert "--max-time 5" in (e.stub / "curl.args").read_text()
    assert "127.0.0.1:8000/v1/models" in (e.stub / "curl.args").read_text()
    assert e.wait_server_dead()


def test_cmd_failure_propagates_exit_code_and_stops_server(tmp_path: Path) -> None:
    e = Env(tmp_path)
    r = e.run("exit 7")
    assert r.returncode == 7
    assert e.wait_server_dead()


def test_readiness_timeout_fails_and_stops_server(tmp_path: Path) -> None:
    e = Env(tmp_path)
    r = e.run("echo should-not-run", STUB_NEVER_READY="1", READY_TIMEOUT_S="1")
    assert r.returncode == 1
    assert "timed out" in r.stderr
    assert "should-not-run" not in r.stdout
    assert e.wait_server_dead()


def test_port_must_match_models_yaml(tmp_path: Path) -> None:
    e = Env(tmp_path, port=9999)
    r = e.run("echo no")
    assert r.returncode == 2
    assert "9999" in r.stderr
    assert not (e.stub / "server.pid").exists()


@pytest.mark.parametrize("missing", ["MODEL_ALIAS"])
def test_required_variables(tmp_path: Path, missing: str) -> None:
    e = Env(tmp_path)
    del e.env[missing]
    r = e.run("echo no")
    assert r.returncode != 0
    assert missing in r.stderr


def test_model_and_revision_default_to_the_yaml_entry(tmp_path: Path) -> None:
    e = Env(tmp_path)
    del e.env["MODEL"], e.env["REVISION"]
    r = e.run("echo ok")
    assert r.returncode == 0, r.stderr
    args = (e.stub / "apptainer.args").read_text()
    assert "vllm serve org/model --revision abc123" in args


@pytest.mark.parametrize("empty", ["revision: null\n", "revision: ''\n", ""])
def test_null_or_missing_yaml_revision_fails_before_serving(tmp_path: Path, empty: str) -> None:
    e = Env(tmp_path)
    (e.src / "configs" / "models.yaml").write_text(
        f"m1:\n  base_url: http://localhost:8000/v1\n  model: org/model\n  {empty}"
    )
    r = e.run("echo no")
    assert r.returncode == 2
    assert "no revision" in r.stderr
    assert not (e.stub / "server.pid").exists()


@pytest.mark.parametrize(("var", "value"), [("REVISION", "deadbeef"), ("MODEL", "other/model")])
def test_env_model_or_revision_mismatching_yaml_fails(tmp_path: Path, var: str, value: str) -> None:
    e = Env(tmp_path)
    r = e.run("echo no", **{var: value})
    assert r.returncode == 2
    assert f"{var}={value} differs" in r.stderr
    assert not (e.stub / "server.pid").exists()


def test_vllm_args_are_split_without_globbing(tmp_path: Path) -> None:
    e = Env(tmp_path)
    r = e.run("echo ok", VLLM_ARGS="--max-model-len 32768 *")
    assert r.returncode == 0, r.stderr
    args = (e.stub / "apptainer.args").read_text().split()
    assert args[-3:] == ["--max-model-len", "32768", "*"]  # the star stays literal


def test_sigterm_stops_server_and_exits_143(tmp_path: Path) -> None:
    e = Env(tmp_path)
    started = e.stub / "cmd.started"
    proc = subprocess.Popen(  # noqa: S603
        [BASH, str(SCRIPT)],
        env={**e.env, "CMD": f"touch {started}; exec sleep 100"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 30
    while not started.exists() and time.time() < deadline:  # CMD is running; the script waits
        time.sleep(0.02)
    assert started.exists()
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=30)
    assert proc.returncode == 143
    assert e.wait_server_dead()


def test_rsync_excludes_only_top_level_runs(tmp_path: Path) -> None:
    e = Env(tmp_path)
    r = e.run("pwd")
    assert r.returncode == 0, r.stderr
    work = next((e.scratch / "work").iterdir())
    assert (work / "src" / "pkg" / "runs" / "mod.py").read_text() == "X = 1"
    assert not (work / "runs").exists()


VLLM_STUB = """#!/bin/bash
echo "$@" > "$STUB_DIR/vllm.args"
echo "$HF_HOME" > "$STUB_DIR/vllm.hf_home"
echo $$ > "$STUB_DIR/server.pid"
touch "$STUB_DIR/ready"
exec sleep 300
"""


def test_vllm_bin_serves_directly_without_apptainer(tmp_path: Path) -> None:
    e = Env(tmp_path)
    (e.stub / "bin" / "apptainer").unlink()
    (e.scratch / "img.sif").unlink()
    vllm = e.stub / "vllm"
    vllm.write_text(VLLM_STUB)
    vllm.chmod(0o755)
    e.env["APPTAINER_IMAGE"] = str(e.scratch / "missing.sif")
    r = e.run("echo ran-cmd", VLLM_BIN=str(vllm), VLLM_ARGS="--max-model-len 32768")
    assert r.returncode == 0, r.stderr
    assert "ran-cmd" in r.stdout
    assert (e.stub / "vllm.args").read_text().split() == [
        *("serve", "org/model", "--revision", "abc123", "--port", "8000"),
        *("--host", "127.0.0.1", "--max-model-len", "32768"),
    ]
    assert (e.stub / "vllm.hf_home").read_text().strip() == str(e.scratch / "hf")
    assert not (e.stub / "apptainer.args").exists()
    assert e.wait_server_dead()


def test_vllm_bin_must_be_an_executable_file(tmp_path: Path) -> None:
    e = Env(tmp_path)
    not_exec = e.stub / "vllm"
    not_exec.write_text(VLLM_STUB)
    not_exec.chmod(0o644)
    r = e.run("echo no", VLLM_BIN=str(not_exec))
    assert r.returncode == 2
    assert f"VLLM_BIN is not an executable file: {not_exec}" in r.stderr
    assert not (e.stub / "server.pid").exists()
