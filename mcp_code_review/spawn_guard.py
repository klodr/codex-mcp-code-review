import os
import re
import subprocess
from typing import Iterable, Iterator, Mapping, Optional


# Marker set in the *environment* of the `codex app-server` process this server
# spawns. Codex 0.179 rejects every `-c` key it does not know (including the former
# `-c codex_mcp_code_review_spawn_guard=true` command-line marker), whereas an
# environment variable needs no cooperation from Codex: it cannot be refused, and it
# does not change Codex's behaviour. A review server started below that app-server
# (directly, or through any chain of child processes) finds it by reading the
# environment of its ancestors, see `find_guarded_app_server_ancestor_cmdline`.
# The name avoids the substrings (KEY, SECRET, TOKEN) that Codex's default shell
# environment policy strips, so that shell commands run by the reviewing model also
# inherit it.
SPAWN_GUARD_ENV_VAR = "CODEX_MCP_CODE_REVIEW_SPAWN_GUARD"
SPAWN_GUARD_ENV_VALUE = "1"

# Former marker, a `-c` argument on the app-server command line. No longer passed
# (Codex 0.179 refuses it) but still recognised, so that an app-server started by an
# older copy of this server is still seen as guarded.
LEGACY_SPAWN_GUARD_CONFIG_KEY = "codex_mcp_code_review_spawn_guard"
LEGACY_SPAWN_GUARD_CONFIG_VALUE = "true"
LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT = f"{LEGACY_SPAWN_GUARD_CONFIG_KEY}={LEGACY_SPAWN_GUARD_CONFIG_VALUE}"

_ENV_MARKER_IN_TEXT = re.compile(
    rf"(?:^|\s){re.escape(SPAWN_GUARD_ENV_VAR)}={re.escape(SPAWN_GUARD_ENV_VALUE)}(?=\s|$)"
)


def spawn_guard_env() -> dict[str, str]:
    return {SPAWN_GUARD_ENV_VAR: SPAWN_GUARD_ENV_VALUE}


def is_guarded_environ(environ: Mapping[str, str]) -> bool:
    return environ.get(SPAWN_GUARD_ENV_VAR) == SPAWN_GUARD_ENV_VALUE


def has_guard_env_marker(text: str) -> bool:
    """Whether `ps -E` style output (`command arg... NAME=value NAME=value...`) carries the marker."""
    return bool(text) and _ENV_MARKER_IN_TEXT.search(text) is not None


def is_guarded_app_server_cmdline(cmdline: str) -> bool:
    # Legacy command-line marker only; the environment marker is read separately.
    if not cmdline:
        return False
    lowered = cmdline.lower()
    return "app-server" in lowered and LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT in lowered


def find_guarded_app_server_in_cmdlines(cmdlines: Iterable[str]) -> Optional[str]:
    for cmdline in cmdlines:
        if is_guarded_app_server_cmdline(cmdline):
            return cmdline
    return None


def _ps_output(args: list[str]) -> Optional[str]:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    output = result.stdout.strip()
    return output if output else None


def _read_via_ps(pid: int, field: str) -> Optional[str]:
    # Fallback for systems where /proc isn't available (macOS, *BSD). Uses
    # `ps -p PID -o <field>=` which is POSIX-standard. `field` is always a
    # literal ("command" or "ppid") from this module — no injection surface.
    return _ps_output(["ps", "-p", str(pid), "-o", f"{field}="])


def read_proc_cmdline(pid: int) -> Optional[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            data = handle.read()
    except OSError:
        # /proc isn't available on macOS/BSD — fall back to `ps`.
        return _read_via_ps(pid, "command")
    if not data:
        return None
    return data.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()


def read_proc_parent_pid(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith("PPid:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return int(parts[1])
    except OSError:
        # /proc isn't available on macOS/BSD — fall back to `ps`.
        ppid = _read_via_ps(pid, "ppid")
        if ppid is None:
            return None
        return int(ppid) if ppid.isdigit() else None
    return None


def process_has_guard_env_marker(pid: int) -> bool:
    """Whether the environment of process `pid` (as it was at launch) carries the marker.

    Linux: `/proc/PID/environ`. macOS/BSD: `ps -E` (checked on macOS for a process of
    the same user: the environment is appended to the command). A process whose
    environment cannot be read (another user, restricted `ps`) counts as unmarked.
    """
    if pid == os.getpid():
        return is_guarded_environ(os.environ)
    try:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            data = handle.read()
    except OSError:
        text = _ps_output(["ps", "-ww", "-E", "-p", str(pid), "-o", "command="])
        return has_guard_env_marker(text or "")
    entries = data.decode("utf-8", errors="ignore").split("\x00")
    return f"{SPAWN_GUARD_ENV_VAR}={SPAWN_GUARD_ENV_VALUE}" in entries


def iter_ancestor_pids(max_depth: int = 16) -> Iterator[int]:
    """This process, then its parent, grandparent... (at most `max_depth` processes)."""
    pid = os.getpid()
    for _ in range(max_depth):
        yield pid
        parent_pid = read_proc_parent_pid(pid)
        if parent_pid is None or parent_pid <= 0 or parent_pid == pid:
            break
        pid = parent_pid


def iter_ancestor_cmdlines(max_depth: int = 16) -> Iterator[str]:
    for pid in iter_ancestor_pids(max_depth=max_depth):
        cmdline = read_proc_cmdline(pid)
        if cmdline:
            yield cmdline


def find_guarded_app_server_ancestor_cmdline(max_depth: int = 16) -> Optional[str]:
    """Command line of the first guarded process among this process and its ancestors.

    A process is guarded when its environment carries SPAWN_GUARD_ENV_VAR (set on the
    app-server this server spawns, and inherited by what the app-server runs), or when
    it is an app-server started with the legacy command-line marker. Returns None when
    this server was not started below a spawned app-server.
    """
    for pid in iter_ancestor_pids(max_depth=max_depth):
        cmdline = read_proc_cmdline(pid)
        if cmdline and is_guarded_app_server_cmdline(cmdline):
            return cmdline
        if process_has_guard_env_marker(pid):
            return cmdline or f"process {pid} (spawn guard environment marker)"
    return None


__all__ = [
    "LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT",
    "LEGACY_SPAWN_GUARD_CONFIG_KEY",
    "LEGACY_SPAWN_GUARD_CONFIG_VALUE",
    "SPAWN_GUARD_ENV_VALUE",
    "SPAWN_GUARD_ENV_VAR",
    "find_guarded_app_server_ancestor_cmdline",
    "find_guarded_app_server_in_cmdlines",
    "has_guard_env_marker",
    "is_guarded_app_server_cmdline",
    "is_guarded_environ",
    "process_has_guard_env_marker",
    "spawn_guard_env",
]
