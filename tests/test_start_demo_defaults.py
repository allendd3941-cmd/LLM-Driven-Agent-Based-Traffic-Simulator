"""Defaults and cleanup of start_demo.sh.

- GPU memory: the 7B model uses 0.70 when two models share the GPU and 0.95 when it runs alone.
- vLLM and the web server listen on 127.0.0.1 unless VLLM_HOST / WEB_HOST say otherwise (remote access
  goes through an SSH tunnel).

Only extracted parts of the script are evaluated in bash; no server is started.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "start_demo.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")


_VARS = ("MODEL", "GPU_UTIL", "SMALL_MODEL", "SMALL_GPU_UTIL", "VLLM_HOST", "WEB_HOST")


def _config_block() -> str:
    lines = _SCRIPT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith('MODEL="${MODEL:-'))
    end = next(i for i, s in enumerate(lines) if s.startswith('VLLM_WAIT_S="'))
    return "\n".join(lines[start:end + 1])


def _eval(env_overrides: dict[str, str], unset: tuple[str, ...] = ()) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in _VARS and k not in unset}
    env.update(env_overrides)
    script = "set -euo pipefail\n" + _config_block() + \
        '\nprintf "%s|" ' + " ".join(f'"${{{v}:-}}"' for v in _VARS) + "\n"
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout
    return dict(zip(_VARS, out.split("|")))


def test_default_two_models_share_gpu():
    v = _eval({})
    assert v["SMALL_MODEL"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert v["GPU_UTIL"] == "0.70" and v["SMALL_GPU_UTIL"] == "0.20"
    assert float(v["GPU_UTIL"]) + float(v["SMALL_GPU_UTIL"]) < 1.0


def test_7b_only_keeps_full_gpu_utilization():
    v = _eval({"SMALL_MODEL": ""})
    assert v["SMALL_MODEL"] == ""
    assert v["GPU_UTIL"] == "0.95"


def test_explicit_gpu_util_wins_in_both_modes():
    assert _eval({"GPU_UTIL": "0.80"})["GPU_UTIL"] == "0.80"
    assert _eval({"GPU_UTIL": "0.80", "SMALL_MODEL": ""})["GPU_UTIL"] == "0.80"


def test_default_binds_vllm_and_web_to_localhost_only():
    v = _eval({})
    assert v["VLLM_HOST"] == "127.0.0.1"
    assert v["WEB_HOST"] == "127.0.0.1"


def test_hosts_can_be_overridden():
    v = _eval({"VLLM_HOST": "0.0.0.0", "WEB_HOST": "0.0.0.0"})
    assert v["VLLM_HOST"] == "0.0.0.0" and v["WEB_HOST"] == "0.0.0.0"


def test_servers_are_launched_with_the_configured_hosts():
    text = _SCRIPT.read_text(encoding="utf-8")
    serve = text[text.index("vllm.entrypoints.cli.main serve"):]
    serve = serve[:serve.index("&\n")]
    assert '--host "$VLLM_HOST"' in serve
    web = text[text.index("python -m uvicorn llm_abm_simulator.web.app:app"):]
    assert '--host "$WEB_HOST"' in web
    assert "--host 0.0.0.0" not in web


# Cleanup: Ctrl+C must stop both vLLM servers (faked by setsid bash processes, no GPU).
def _cleanup_funcs() -> str:
    lines = _SCRIPT.read_text(encoding="utf-8").splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith("ok()"))
    end = next(i for i, s in enumerate(lines) if s.startswith("# start_vllm"))
    return "\n".join(lines[start:end])


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_second_ctrl_c_during_cleanup_still_stops_both_vllms(tmp_path):
    # The fake 1.5B server takes 3 s to exit after TERM; a second Ctrl+C meanwhile must not keep 7B alive.
    # A terminal sends Ctrl+C to the whole foreground process group, so the script runs in its own group and
    # the group gets SIGINT; the fake servers have their own sessions and do not.
    pids = tmp_path / "pids"
    script = "set -euo pipefail\n" + _cleanup_funcs() + f"""
setsid bash -c 'trap "sleep 3; exit 0" TERM; while :; do sleep 0.2; done' </dev/null >/dev/null 2>&1 &
SMALL_VLLM_PID=$!
setsid bash -c 'while :; do sleep 0.2; done' </dev/null >/dev/null 2>&1 &
VLLM_PID=$!
echo "$SMALL_VLLM_PID $VLLM_PID" > {pids}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
while :; do sleep 0.2; done
"""
    proc = subprocess.Popen(["bash", "-c", script], start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if pids.exists() and len(pids.read_text().split()) == 2:
                break
            time.sleep(0.1)
        time.sleep(0.5)
        os.killpg(proc.pid, signal.SIGINT)  # first Ctrl+C: cleanup starts with 1.5B
        time.sleep(1.0)
        try:
            os.killpg(proc.pid, signal.SIGINT)  # second Ctrl+C during cleanup
        except ProcessLookupError:
            pass
        proc.wait(timeout=60)
        small, big = (int(x) for x in pids.read_text().split())
        for _ in range(20):  # give TERM time to take effect
            if not _alive(big) and not _alive(small):
                break
            time.sleep(0.25)
        assert not _alive(big), "7B 沒被關掉（第二次 Ctrl+C 中斷了清理）"
        assert not _alive(small), "1.5B 沒被關掉"
    finally:
        if proc.poll() is None:
            proc.kill()
        for p in pids.read_text().split() if pids.exists() else []:
            try:
                os.killpg(int(p), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def test_vllm_does_not_inherit_script_port_variables():
    # vLLM reads VLLM_PORT itself as the base of its internal ports; an inherited VLLM_PORT=8001 could take
    # port 8002 from the 1.5B server.
    text = _SCRIPT.read_text(encoding="utf-8")
    launch = next(s for s in text.splitlines() if "vllm.entrypoints.cli.main serve" in s)
    assert launch.lstrip().startswith("env ") and "-u VLLM_PORT" in launch


def test_web_log_tee_survives_ctrl_c():
    text = _SCRIPT.read_text(encoding="utf-8")
    assert 'tee -i "$WEB_LOG"' in text


def test_missing_persona_pool_only_warns():
    """A fresh clone has no persona pool; the web server generates it on first start, so only warn."""
    lines = [s for s in _SCRIPT.read_text(encoding="utf-8").splitlines() if "人物池不存在" in s]
    assert lines, "start_demo.sh 應檢查人物池"
    assert all(s.lstrip().startswith("|| warn ") for s in lines), lines


def _allowed_hosts(env_overrides: dict[str, str]) -> str:
    """Run the ALLOWED_HOSTS block of the script (with is_loopback) and return the exported value."""
    lines = _SCRIPT.read_text(encoding="utf-8").splitlines()
    loop = next(s for s in lines if s.startswith("is_loopback()"))
    start = next(i for i, s in enumerate(lines) if s.startswith("# When exposed"))
    end = next(i for i, s in enumerate(lines) if s.startswith("export ALLOWED_HOSTS"))
    script = "set -euo pipefail\n" + loop + "\n" + "\n".join(lines[start:end + 1]) + '\nprintf "%s" "$ALLOWED_HOSTS"\n'
    env = {k: v for k, v in os.environ.items() if k not in ("ALLOWED_HOSTS", "WEB_HOST")}
    env.update(env_overrides)
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout


def test_allowed_hosts_empty_when_local_only():
    assert _allowed_hosts({"WEB_HOST": "127.0.0.1"}) == ""


def test_allowed_hosts_lists_this_machine_when_exposed():
    import socket
    assert socket.gethostname() in _allowed_hosts({"WEB_HOST": "0.0.0.0"}).split(",")


def test_allowed_hosts_explicit_value_wins():
    assert _allowed_hosts({"WEB_HOST": "0.0.0.0", "ALLOWED_HOSTS": "demo.lan"}) == "demo.lan"


@pytest.mark.parametrize("line,expected", [
    ("CARTO_KEY=abc123", "abc123"),
    ('CARTO_KEY="abc123"', "abc123"),
    ("  CARTO_KEY = 'abc123'  ", "abc123"),
    ("CARTO_KEY=abc123 # my key", "abc123"),
    ("CARTO_KEY=abc123\r", "abc123"),
])
def test_carto_key_parsed_from_env_file(tmp_path, line, expected):
    src = next(s for s in _SCRIPT.read_text(encoding="utf-8").splitlines() if "CARTO_KEY=$(sed" in s).strip()
    (tmp_path / ".env").write_text("OTHER=1\n" + line + "\n", encoding="utf-8")
    script = "set -euo pipefail\n" + src + '\nprintf "%s" "$CARTO_KEY"\n'
    out = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    assert out == expected
