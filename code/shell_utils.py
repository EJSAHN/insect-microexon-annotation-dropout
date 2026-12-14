#!/usr/bin/env python3
"""Cross-platform execution and path helper for bioinformatics binaries
(native Linux POSIX execution vs. Windows-to-WSL bridge).
Eliminates hardcoded local paths, broken POSIX path slicing, and shell f-string errors."""
import os
import re
import shlex
import subprocess
import sys
import tempfile


def is_windows():
    return sys.platform.startswith("win")


def to_tool_path(path):
    """Convert a local filesystem path to a POSIX path usable by Linux/WSL binaries.
    Leaves native POSIX absolute paths (starting with '/') completely untouched."""
    s = str(path)
    if s.startswith("/"):
        return s
    p = os.path.abspath(s)
    if is_windows():
        m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
        if m:
            drive = m.group(1).lower()
            rest = m.group(2).replace("\\", "/")
            return f"/mnt/{drive}/{rest}"
    return p


def get_tmpdir_posix():
    """Return a safe POSIX temporary directory (honoring BIO_TMPDIR / TMPDIR env vars)."""
    env_tmp = os.environ.get("BIO_TMPDIR") or os.environ.get("TMPDIR")
    if env_tmp:
        return to_tool_path(env_tmp)
    if is_windows():
        proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        local_tmp = os.path.join(os.path.dirname(proj_root), ".tmp")
        os.makedirs(local_tmp, exist_ok=True)
        return to_tool_path(local_tmp)
    return tempfile.gettempdir()


def bio_path_prefix():
    """Optional extra binary directory via BIO_BIN_DIR without clobbering existing PATH."""
    extra = os.environ.get("BIO_BIN_DIR", "").strip()
    if extra:
        return f'export PATH="{extra}:$PATH"; '
    return ""


def run_bio_cmd(cmd_str, check=True, capture_output=False):
    """Execute a shell command containing Linux bioinformatics binaries (hmmsearch,
    diamond, miniprot, hisat2, samtools, compleasm) natively on Linux or via WSL on Windows."""
    tmp_posix = get_tmpdir_posix()
    full_cmd = f"{bio_path_prefix()}export TMPDIR={shlex.quote(tmp_posix)}; mkdir -p \"$TMPDIR\"; {cmd_str}"
    if is_windows():
        return subprocess.run(
            ["wsl", "-e", "bash", "-c", full_cmd],
            check=check,
            capture_output=capture_output,
            text=True,
        )
    env = dict(os.environ)
    env["TMPDIR"] = tmp_posix
    return subprocess.run(
        ["bash", "-c", full_cmd],
        check=check,
        capture_output=capture_output,
        text=True,
        env=env,
    )


def run_bio_script(script_path, check=True, capture_output=False):
    """Execute a bash script natively on Linux or via WSL on Windows, forwarding BIO_BIN_DIR & TMPDIR."""
    sp = to_tool_path(script_path)
    return run_bio_cmd(f"bash {shlex.quote(sp)}", check=check, capture_output=capture_output)
