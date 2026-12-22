import asyncio
import contextlib
import json
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from mcp_code_review.review import ReviewResult, parse_review_output
from mcp_code_review.review_prompts import (
    append_additional_review_instructions,
    build_full_repo_review_prompt,
    build_uncommitted_changes_review_prompt,
)
from mcp_code_review.spawn_guard import spawn_guard_env


class AppServerError(RuntimeError):
    pass


class ConcurrencyNotSupported(AppServerError):
    pass


MCP_SERVER_LIST_ATTEMPTS = 2  # Initial attempt plus one retry.
BANNED_APP_SERVER_FEATURES = (
    "apps",
    "collab",
    "multi_agent",
    "multi_agent_v2",
    "memory_tool",
    "spawn_csv",
    "enable_fanout",
)
MCP_DISABLED_ERROR_TEXT = "spawned codex attempted MCP tool call; MCP servers must stay disabled"
FEATURE_BAN_ERROR_TEXT = "codex did not apply the feature ban"
FEATURE_PROBE_TIMEOUT_SECONDS = 30
_PREFER_PROCESS_MODE = False
# Removed features already named on stderr: reviews start many app-servers, say it once.
_REPORTED_REMOVED_FEATURES: set[str] = set()

# Codex's `read-only` sandbox only forbids *writes*: on macOS (Seatbelt) and Linux
# (Landlock) it still lets every shell command the model runs read the whole disk
# (home directory, ~/.ssh, browser data, other repositories...), and whatever is read
# is sent to the model provider. Reviews therefore run under a dedicated Codex
# *permissions profile* that only allows reading the minimal platform paths, the
# reviewed repository (`:project_roots`) and the package-manager prefixes that hold
# the tools (codex itself, git, rg), with no network access.
REVIEW_PERMISSION_PROFILE = "mcp-code-review"
# Package-manager prefixes outside the platform's minimal set (Homebrew on Apple
# Silicon and Intel). Their `etc/` and `var/` stay denied: they hold service
# configuration and local databases, not tools.
TOOL_PREFIX_CANDIDATES = ("/opt/homebrew", "/usr/local")
TOOL_PREFIX_DENIED_SUBDIRS = ("etc", "var")
# git must not read the user's or the system's config files (both unreadable under
# the profile, and the user's may embed credentials in URL rewrites). The user's
# global excludes file is kept (and made readable): dropping it would turn files
# the user ignores globally (e.g. `.env`) into untracked files sent for review.
GIT_ISOLATION_ENV = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
}
PERMISSION_PROFILE_ERROR_TEXT = "codex did not apply the read-restricting permissions profile"


def detect_tool_prefixes(candidates: Optional[tuple[str, ...]] = None) -> List[str]:
    prefixes: List[str] = []
    for candidate in candidates if candidates is not None else TOOL_PREFIX_CANDIDATES:
        if candidate not in prefixes and os.path.isdir(os.path.join(candidate, "bin")):
            prefixes.append(candidate)
    return prefixes


def _git_output(args: List[str], env: Dict[str, str], cwd: Optional[str] = None) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = result.stdout.strip()
    return output if result.returncode == 0 and output else None


def resolve_global_excludes_file(env: Dict[str, str]) -> Optional[str]:
    """The user's global gitignore, as git itself would find it (read with the user's env)."""
    path = _git_output(["config", "--global", "--path", "--get", "core.excludesFile"], env)
    if path is None:
        config_home = env.get("XDG_CONFIG_HOME") or os.path.join(env.get("HOME", ""), ".config")
        path = os.path.join(config_home, "git", "ignore")
    path = os.path.abspath(os.path.expanduser(path))
    return path if os.path.isfile(path) else None


def resolve_git_paths(cwd: Optional[str], env: Dict[str, str]) -> tuple[Optional[str], Optional[str]]:
    """(worktree top level, git common dir when it lies outside it), resolved with the user's env.

    The metadata of a linked worktree lives in the main repository, outside `cwd`.
    A top level resolved here means the user's own git trusts the repository
    (ownership or `safe.directory`), a decision the isolated env must keep.
    """
    if not cwd:
        return None, None
    toplevel = _git_output(["rev-parse", "--show-toplevel"], env, cwd=cwd)
    common_dir = _git_output(["rev-parse", "--path-format=absolute", "--git-common-dir"], env, cwd=cwd)
    if toplevel is None:
        return None, None
    toplevel = os.path.realpath(toplevel)
    if common_dir is None:
        return toplevel, None
    common_dir = os.path.realpath(common_dir)
    if common_dir == toplevel or common_dir.startswith(toplevel + os.sep):
        return toplevel, None  # Already inside :project_roots.
    return toplevel, common_dir


def resolve_git_common_dir(cwd: Optional[str], env: Dict[str, str]) -> Optional[str]:
    return resolve_git_paths(cwd, env)[1]


def build_review_filesystem_policy(
    tool_prefixes: Optional[List[str]] = None,
    extra_readable_paths: Optional[List[str]] = None,
) -> Dict[str, str]:
    policy: Dict[str, str] = {":minimal": "read", ":project_roots": "read"}
    for prefix in tool_prefixes if tool_prefixes is not None else detect_tool_prefixes():
        policy[prefix] = "read"
        for subdir in TOOL_PREFIX_DENIED_SUBDIRS:
            policy[os.path.join(prefix, subdir)] = "deny"
    for path in extra_readable_paths or []:
        policy[path] = "read"
    return policy


def _toml_basic_string(value: str) -> str:
    # Not json.dumps: it escapes non-BMP characters as surrogate pairs, invalid in TOML.
    out = []
    for char in value:
        code = ord(char)
        if char in ('"', "\\"):
            out.append("\\" + char)
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{code:04X}")
        else:
            out.append(char)
    return '"' + "".join(out) + '"'


def _toml_inline_table(entries: Dict[str, str]) -> str:
    return "{" + ",".join(f"{_toml_basic_string(key)}={_toml_basic_string(value)}" for key, value in entries.items()) + "}"


def build_review_permission_assignments(
    tool_prefixes: Optional[List[str]] = None,
    extra_readable_paths: Optional[List[str]] = None,
) -> List[str]:
    profile = REVIEW_PERMISSION_PROFILE
    filesystem = build_review_filesystem_policy(tool_prefixes, extra_readable_paths)
    return [
        f'default_permissions="{profile}"',
        f"permissions.{profile}.filesystem={_toml_inline_table(filesystem)}",
        f"permissions.{profile}.network.enabled=false",
    ]


def build_app_server_env(
    base: Optional[Dict[str, str]] = None,
    excludes_file: Optional[str] = None,
    safe_directories: Optional[List[str]] = None,
) -> Dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.update(GIT_ISOLATION_ENV)
    # Spawn guard: a review server found below this app-server refuses to start.
    env.update(spawn_guard_env())
    for key in [k for k in env if k.startswith("GIT_CONFIG_KEY_") or k.startswith("GIT_CONFIG_VALUE_")]:
        del env[key]
    env.pop("GIT_CONFIG_COUNT", None)
    entries: List[tuple[str, str]] = []
    if excludes_file:
        entries.append(("core.excludesFile", excludes_file))
    # Command-scope config (GIT_CONFIG_COUNT) is "protected": git honours safe.directory there.
    for directory in dict.fromkeys(safe_directories or []):
        entries.append(("safe.directory", directory))
    if entries:
        env["GIT_CONFIG_COUNT"] = str(len(entries))
        for index, (key, value) in enumerate(entries):
            env[f"GIT_CONFIG_KEY_{index}"] = key
            env[f"GIT_CONFIG_VALUE_{index}"] = value
    return env


def ensure_review_permission_profile(thread_response: Optional[Dict[str, Any]]) -> None:
    active = (thread_response or {}).get("activePermissionProfile") or {}
    active_id = active.get("id") if isinstance(active, dict) else None
    if active_id != REVIEW_PERMISSION_PROFILE:
        raise AppServerError(
            f"{PERMISSION_PROFILE_ERROR_TEXT} {REVIEW_PERMISSION_PROFILE!r} "
            f"(active: {active_id!r}); refusing to review"
        )


def is_concurrency_error(message: str) -> bool:
    if not message:
        return False
    msg = message.lower()
    patterns = [
        "already in progress",
        "already running",
        "only one",
        "single active",
        "busy",
        "concurrent",
        "another turn",
        "one active",
    ]
    return any(pattern in msg for pattern in patterns)


def should_fallback_to_process_mode(error: Exception) -> bool:
    if isinstance(error, AppServerError):
        message = str(error)
        if MCP_DISABLED_ERROR_TEXT in message:
            return False
        if PERMISSION_PROFILE_ERROR_TEXT in message:
            return False
        if FEATURE_BAN_ERROR_TEXT in message:
            return False
        if "codex review timed out after" in message.lower():
            return False
    return True


def matches_thread_turn(params: Optional[Dict[str, Any]], thread_id: str, turn_id: str) -> bool:
    if not params:
        return True
    thread_value = params.get("threadId")
    turn_value = params.get("turnId")
    thread_matches = thread_value is None or thread_value == thread_id
    turn_matches = turn_value is None or turn_value == turn_id
    return thread_matches and turn_matches


def timeout_error(timeout_seconds: int) -> AppServerError:
    return AppServerError(f"codex review timed out after {timeout_seconds}s")


def build_disabled_feature_assignments(features: Sequence[str]) -> List[str]:
    return [f"features.{feature}=false" for feature in features]


_FEATURE_LINE = re.compile(r"^([a-z][a-z0-9_]*)\s+.*\s(true|false)$")


def parse_feature_states(raw: str) -> Dict[str, bool]:
    """`codex features list` output (`name  stage  enabled` per line) as {name: enabled}."""
    states: Dict[str, bool] = {}
    for line in raw.splitlines():
        match = _FEATURE_LINE.match(line.strip())
        if match:
            states[match.group(1)] = match.group(2) == "true"
    return states


async def _run_feature_probe(
    codex_bin: str, overrides: Sequence[str], env: Optional[Dict[str, str]]
) -> tuple[int, str, str]:
    command = [codex_bin]
    for assignment in overrides:
        command.extend(["-c", assignment])
    command.extend(["features", "list"])
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
    except OSError as exc:
        raise AppServerError(f"{FEATURE_BAN_ERROR_TEXT}: failed to launch `codex features list`") from exc
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=FEATURE_PROBE_TIMEOUT_SECONDS)
    except asyncio.TimeoutError as exc:
        process.kill()
        await process.wait()
        raise AppServerError(f"{FEATURE_BAN_ERROR_TEXT}: `codex features list` timed out") from exc
    return (
        process.returncode if process.returncode is not None else -1,
        stdout.decode("utf-8", errors="ignore"),
        stderr.decode("utf-8", errors="ignore").strip(),
    )


def _is_unknown_field_error(stderr_text: str, key: str) -> bool:
    # Codex 0.179: "unknown configuration field `features.spawn_csv` for -c/--config".
    lowered = stderr_text.lower()
    return "unknown" in lowered and key.lower() in lowered


async def resolve_banned_features(
    codex_bin: str,
    env: Optional[Dict[str, str]] = None,
    features: Sequence[str] = BANNED_APP_SERVER_FEATURES,
) -> List[str]:
    """The entries of `features` that can be banned with this Codex, checked against it.

    Codex refuses every `-c features.<name>=false` whose name it does not know
    (Codex 0.179: "unknown configuration field"), and that makes `codex app-server`
    exit before serving anything. Each feature is therefore tried on `codex features
    list`, which loads the same overrides and reports the resulting state:

    - accepted: the feature is banned; and when the baseline `features list` shows the
      feature, the listing run with the override must report it disabled, otherwise
      Codex did not apply the ban (e.g. pinned by a managed configuration) or its
      output cannot be read, and starting is refused;
    - refused as an unknown field and absent from `features list`: the feature no
      longer exists in this Codex (renamed or removed), so there is nothing left to
      ban. It is dropped and reported on stderr;
    - refused for any other reason, or listed by `features list`: the feature may
      exist and cannot be disabled. Starting is refused rather than leaving it on.

    `features list` alone is not a safe oracle: it omits aliases that `-c` still
    accepts (`collab`, `memory_tool`), so acceptance by `-c` decides; the listing and
    the error text only tell a removed feature from one that cannot be disabled. A
    Codex that words its error differently makes the server refuse to start with the
    message Codex gave, never run with a feature left on.
    """
    base_code, base_out, base_err = await _run_feature_probe(codex_bin, [], env)
    if base_code != 0:
        details = f": {base_err}" if base_err else ""
        raise AppServerError(f"{FEATURE_BAN_ERROR_TEXT}: `codex features list` exited with {base_code}{details}")
    known = parse_feature_states(base_out)
    if not known:
        raise AppServerError(f"{FEATURE_BAN_ERROR_TEXT}: cannot read `codex features list` output")

    names = list(dict.fromkeys(features))
    outcomes = await asyncio.gather(
        *(_run_feature_probe(codex_bin, build_disabled_feature_assignments([name]), env) for name in names),
        return_exceptions=True,
    )
    banned: List[str] = []
    removed: List[str] = []
    for name, outcome in zip(names, outcomes):
        if isinstance(outcome, BaseException):
            raise outcome
        code, out, err = outcome
        if code == 0:
            # Only a feature the baseline listed must be reported again: an alias that
            # `-c` accepts but the list omits (collab, memory_tool) has no row to check.
            state = parse_feature_states(out).get(name)
            if state is True or (state is None and name in known):
                reported = "still enabled" if state else "not reported (unreadable `features list` output)"
                raise AppServerError(
                    f"{FEATURE_BAN_ERROR_TEXT}: feature {name!r} is {reported} after "
                    f"`-c features.{name}=false`; refusing to start"
                )
            banned.append(name)
        elif name not in known and _is_unknown_field_error(err, f"features.{name}"):
            removed.append(name)
        else:
            details = f": {err}" if err else ""
            why = "is a known feature" if name in known else "was not reported as an unknown field"
            raise AppServerError(
                f"{FEATURE_BAN_ERROR_TEXT}: codex refused `features.{name}=false` but "
                f"{name!r} {why}{details}; refusing to start"
            )
    new_removed = [name for name in removed if name not in _REPORTED_REMOVED_FEATURES]
    if new_removed:
        _REPORTED_REMOVED_FEATURES.update(new_removed)
        print(
            "codex-mcp-code-review: not banning feature(s) unknown to this codex "
            f"(removed or renamed): {', '.join(new_removed)}",
            file=sys.stderr,
        )
    return banned


def parse_mcp_server_names(raw_json: str) -> List[str]:
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise AppServerError("failed to parse `codex mcp list --json` output") from exc
    if not isinstance(payload, list):
        raise AppServerError("`codex mcp list --json` returned unexpected payload type")

    names: List[str] = []
    seen: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if isinstance(name, str) and name and name not in seen:
            names.append(name)
            seen.add(name)
    return names


async def _list_mcp_server_names_once(
    codex_bin: str,
    profile: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> List[str]:
    command = [codex_bin]
    if profile:
        command.extend(["-c", f"profile={profile}"])
    command.extend(["mcp", "list", "--json"])
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
    except OSError as exc:
        raise AppServerError("failed to launch `codex mcp list --json`") from exc

    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        stderr_text = stderr.decode("utf-8", errors="ignore").strip()
        details = f": {stderr_text}" if stderr_text else ""
        raise AppServerError(f"`codex mcp list --json` exited with {process.returncode}{details}")

    return parse_mcp_server_names(stdout.decode("utf-8", errors="ignore"))


async def list_mcp_server_names_with_retry(
    codex_bin: str,
    profile: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> List[str]:
    last_error: Optional[AppServerError] = None
    for _ in range(MCP_SERVER_LIST_ATTEMPTS):
        try:
            return await _list_mcp_server_names_once(codex_bin, profile=profile, env=env)
        except AppServerError as exc:
            last_error = exc
    raise AppServerError(
        "failed to enumerate MCP servers after retry; refusing to start spawned codex app-server"
    ) from last_error


def build_app_server_command(
    codex_bin: str,
    profile: Optional[str],
    mcp_server_names: List[str],
    extra_config_overrides: Optional[List[str]] = None,
    extra_readable_paths: Optional[List[str]] = None,
    banned_features: Optional[Sequence[str]] = None,
) -> List[str]:
    # `banned_features` is what resolve_banned_features() found this Codex accepts;
    # None means every feature of BANNED_APP_SERVER_FEATURES (a Codex that knows them all).
    # The spawn guard marker is not an argument: it is set in the app-server's
    # environment (build_app_server_env), as Codex refuses unknown `-c` keys.
    command = [codex_bin]
    if profile:
        command.extend(["-c", f"profile={profile}"])
    features = BANNED_APP_SERVER_FEATURES if banned_features is None else banned_features
    for assignment in build_disabled_feature_assignments(features):
        command.extend(["-c", assignment])
    for name in mcp_server_names:
        command.extend(["-c", f"mcp_servers.{name}.enabled=false"])
    # Caller-supplied overrides come last so they take precedence over the
    # MCP server's own defaults. Each entry is passed verbatim as a `-c`
    # assignment (e.g. `model_reasoning_effort=high`). The caller is
    # trusted (server-side only — never originates from MCP tool input).
    for assignment in extra_config_overrides or []:
        command.extend(["-c", assignment])
    # The read restriction comes after every other override so that nothing,
    # caller-supplied or not, can widen what the reviewing model may read.
    for assignment in build_review_permission_assignments(extra_readable_paths=extra_readable_paths):
        command.extend(["-c", assignment])
    command.append("app-server")
    return command


def is_mcp_tool_call_notification(message: Dict[str, Any]) -> bool:
    method = message.get("method")
    if not isinstance(method, str):
        return False

    lowered_method = method.lower()
    if lowered_method in {"item/mcptoolcall/progress", "mcp_tool_call_begin", "mcp_tool_call_end"}:
        return True

    params = message.get("params")
    if not isinstance(params, dict):
        return False

    # app-server emits multiple event shapes across versions. Match all known variants.
    if method == "item/completed":
        item = params.get("item")
        if isinstance(item, dict):
            item_type = item.get("type")
            if isinstance(item_type, str):
                normalized = item_type.lower()
                if "mcptoolcall" in normalized or "mcp_tool_call" in normalized:
                    return True

    for key in ("msg", "event", "item"):
        nested = params.get(key)
        if not isinstance(nested, dict):
            continue
        nested_type = nested.get("type")
        if not isinstance(nested_type, str):
            continue
        normalized = nested_type.lower()
        if "mcptoolcall" in normalized or "mcp_tool_call" in normalized:
            return True

    return False


@dataclass
class ReviewTracker:
    thread_id: str
    turn_id: str
    future: asyncio.Future
    review_text: Optional[str] = None

    def handle_notification(self, message: Dict[str, Any]) -> None:
        method = message.get("method")
        params = message.get("params")
        if not matches_thread_turn(params, self.thread_id, self.turn_id):
            return

        if method == "item/completed":
            item = (params or {}).get("item", {})
            if item.get("type") == "exitedReviewMode":
                review = item.get("review")
                if isinstance(review, str):
                    self.review_text = review
        elif method == "turn/completed":
            turn = (params or {}).get("turn", {})
            status = turn.get("status")
            if status == "failed":
                error_msg = (
                    (turn.get("error") or {}).get("message")
                    if isinstance(turn.get("error"), dict)
                    else None
                )
                message_text = error_msg or "codex turn failed"
                if not self.future.done():
                    self.future.set_exception(AppServerError(message_text))
            else:
                if self.review_text is None:
                    if not self.future.done():
                        self.future.set_exception(
                            AppServerError("codex review missing review text")
                        )
                elif not self.future.done():
                    self.future.set_result(self.review_text)


class AppServerClient:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self._stdin = process.stdin
        self._stdout = process.stdout
        self._pending: Dict[str, asyncio.Future] = {}
        self._trackers: List[ReviewTracker] = []
        self._buffer = bytearray()
        self._write_lock = asyncio.Lock()
        self._closed = asyncio.Event()
        self._mcp_violation_error: Optional[AppServerError] = None
        self._reader_task = asyncio.create_task(self._reader_loop())

    @classmethod
    async def start(
        cls,
        codex_bin: str,
        env: Optional[Dict[str, str]] = None,
        profile: Optional[str] = None,
        extra_config_overrides: Optional[List[str]] = None,
        cwd: Optional[str] = None,
    ) -> "AppServerClient":
        user_env = dict(os.environ if env is None else env)
        excludes_file = resolve_global_excludes_file(user_env)
        toplevel, common_dir = resolve_git_paths(cwd, user_env)
        readable = [path for path in (excludes_file, common_dir) if path]
        safe_directories = [path for path in (toplevel, common_dir and os.path.dirname(common_dir)) if path]
        env = build_app_server_env(user_env, excludes_file=excludes_file, safe_directories=safe_directories)
        mcp_server_names = await list_mcp_server_names_with_retry(codex_bin, profile=profile, env=env)
        banned_features = await resolve_banned_features(codex_bin, env=env)
        cmd = build_app_server_command(
            codex_bin,
            profile,
            mcp_server_names,
            extra_config_overrides=extra_config_overrides,
            extra_readable_paths=readable,
            banned_features=banned_features,
        )
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            env=env,
        )
        if process.stdin is None or process.stdout is None:
            process.terminate()
            raise AppServerError("failed to open codex app-server pipes")
        return cls(process)

    async def initialize(self) -> None:
        await self.request(
            "initialize",
            {
                "clientInfo": {
                    "name": "codex-mcp-code-review",
                    "title": "Codex MCP Code Review",
                    "version": "0.1.0",
                }
            },
        )
        await self.notify("initialized")

    async def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        if self._reader_task:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
        if self._process.returncode is None:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._process.kill()
                await self._process.wait()

    async def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if self._mcp_violation_error is not None:
            raise self._mcp_violation_error
        request_id = str(uuid.uuid4())
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        payload = {"id": request_id, "method": method}
        if params is not None:
            payload["params"] = params
        await self._send(payload)
        return await future

    async def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        if self._mcp_violation_error is not None:
            raise self._mcp_violation_error
        payload = {"method": method}
        if params is not None:
            payload["params"] = params
        await self._send(payload)

    def add_tracker(self, tracker: ReviewTracker) -> None:
        if self._mcp_violation_error is not None:
            if not tracker.future.done():
                tracker.future.set_exception(self._mcp_violation_error)
            return
        self._trackers.append(tracker)

    async def _send(self, payload: Dict[str, Any]) -> None:
        if self._stdin is None:
            raise AppServerError("codex app-server stdin closed")
        line = json.dumps(payload)
        async with self._write_lock:
            self._stdin.write(line.encode("utf-8"))
            self._stdin.write(b"\n")
            await self._stdin.drain()

    async def _reader_loop(self) -> None:
        assert self._stdout is not None
        try:
            while True:
                chunk = await self._stdout.read(65536)
                if not chunk:
                    break
                self._buffer.extend(chunk)
                while True:
                    newline_index = self._buffer.find(b"\n")
                    if newline_index == -1:
                        break
                    line = bytes(self._buffer[: newline_index + 1])
                    del self._buffer[: newline_index + 1]
                    decoded = line.decode("utf-8", errors="ignore").strip()
                    if not decoded:
                        continue
                    try:
                        message = json.loads(decoded)
                    except json.JSONDecodeError:
                        continue

                    if "method" in message and "id" in message:
                        await self._handle_server_request(message)
                        continue
                    if "id" in message:
                        await self._handle_response(message)
                        continue
                    if "method" in message:
                        self._dispatch_notification(message)
        finally:
            error = AppServerError("codex app-server closed stdout")
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(error)
            self._pending.clear()
            for tracker in self._trackers:
                if not tracker.future.done():
                    tracker.future.set_exception(error)
            self._trackers.clear()

    async def _handle_server_request(self, message: Dict[str, Any]) -> None:
        method = message.get("method")
        request_id = message.get("id")
        if method == "item/commandExecution/requestApproval":
            decision = "accept"
        elif method == "item/fileChange/requestApproval":
            decision = "decline"
        else:
            response = {
                "id": request_id,
                "error": {"message": "unsupported request"},
            }
            await self._send(response)
            return

        response = {"id": request_id, "result": {"decision": decision}}
        await self._send(response)

    async def _handle_response(self, message: Dict[str, Any]) -> None:
        request_id = str(message.get("id"))
        future = self._pending.pop(request_id, None)
        if future is None:
            return
        if "error" in message:
            future.set_exception(AppServerError(str(message["error"])))
        else:
            future.set_result(message.get("result"))

    def _dispatch_notification(self, message: Dict[str, Any]) -> None:
        if is_mcp_tool_call_notification(message):
            self._register_mcp_violation()
            return
        if not self._trackers:
            return
        for tracker in list(self._trackers):
            tracker.handle_notification(message)
            if tracker.future.done():
                self._trackers.remove(tracker)

    def _register_mcp_violation(self) -> None:
        if self._mcp_violation_error is not None:
            return
        error = AppServerError(MCP_DISABLED_ERROR_TEXT)
        self._mcp_violation_error = error
        for future in self._pending.values():
            if not future.done():
                future.set_exception(error)
        self._pending.clear()
        for tracker in self._trackers:
            if not tracker.future.done():
                tracker.future.set_exception(error)
        self._trackers.clear()


async def run_single_review(
    client: AppServerClient,
    cwd: str,
    timeout_seconds: int,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    additional_developer_instructions: Optional[str] = None,
    review_mode: str = "uncommitted",
) -> ReviewResult:
    # No `sandbox` mode here: an explicit sandbox mode replaces the permissions
    # profile set on the app-server command line (REVIEW_PERMISSION_PROFILE), and
    # Codex's `read-only` mode would let the model read the whole disk again.
    thread_params: Dict[str, Any] = {
        "cwd": cwd,
        "approvalPolicy": "never",
    }
    if model:
        thread_params["model"] = model
    if model_provider:
        thread_params["modelProvider"] = model_provider

    thread_response = await client.request("thread/start", thread_params)
    ensure_review_permission_profile(thread_response)
    thread = (thread_response or {}).get("thread", {})
    thread_id = thread.get("id")
    if not thread_id:
        raise AppServerError("thread/start missing thread id")

    if review_mode == "full_repo":
        # Custom target — Codex has no native full-repo review API, so we
        # send the audit prompt as a `custom` target instructing the model
        # to walk the codebase end-to-end. The sub-process still runs under
        # REVIEW_PERMISSION_PROFILE with approvalPolicy=never.
        base_prompt = build_full_repo_review_prompt()
        target: Dict[str, Any] = {
            "type": "custom",
            "instructions": (
                append_additional_review_instructions(base_prompt, additional_developer_instructions)
                if additional_developer_instructions
                else base_prompt
            ),
        }
    else:
        target = {"type": "uncommittedChanges"}
        if additional_developer_instructions:
            # This intentionally mirrors codex-gitlab-code-review: issue-evaluation context belongs on
            # the review target itself, not as generic thread-level developer instructions. Preserve
            # native uncommitted-changes semantics by starting from the synced upstream prompt and
            # appending the extra section.
            target = {
                "type": "custom",
                "instructions": append_additional_review_instructions(
                    build_uncommitted_changes_review_prompt(),
                    additional_developer_instructions,
                ),
            }

    review_response = await client.request(
        "review/start",
        {
            "threadId": thread_id,
            "delivery": "inline",
            "target": target,
        },
    )
    turn_id = (review_response or {}).get("turn", {}).get("id")
    if not turn_id:
        raise AppServerError("review/start missing turn id")
    review_thread_id = (review_response or {}).get("reviewThreadId", thread_id)

    tracker = ReviewTracker(
        thread_id=review_thread_id,
        turn_id=turn_id,
        future=asyncio.get_running_loop().create_future(),
    )
    client.add_tracker(tracker)
    try:
        review_text = await asyncio.wait_for(tracker.future, timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        raise timeout_error(timeout_seconds) from exc
    return parse_review_output(review_text)


async def run_reviews_threads(
    codex_bin: str,
    cwd: str,
    parallelism: int,
    timeout_seconds: int,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    profile: Optional[str] = None,
    additional_developer_instructions: Optional[str] = None,
    review_mode: str = "uncommitted",
    extra_config_overrides: Optional[List[str]] = None,
) -> List[ReviewResult]:
    client = await AppServerClient.start(
        codex_bin,
        profile=profile,
        extra_config_overrides=extra_config_overrides,
        cwd=cwd,
    )
    try:
        await client.initialize()
        tasks = [
            asyncio.create_task(
                run_single_review(
                    client,
                    cwd,
                    timeout_seconds,
                    model=model,
                    model_provider=model_provider,
                    additional_developer_instructions=additional_developer_instructions,
                    review_mode=review_mode,
                )
            )
            for _ in range(parallelism)
        ]
        results: List[ReviewResult] = []
        concurrency_error: Optional[Exception] = None
        for task in tasks:
            try:
                results.append(await task)
            except AppServerError as exc:
                if is_concurrency_error(str(exc)):
                    concurrency_error = exc
                    break
                raise
        if concurrency_error is not None:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise ConcurrencyNotSupported("app-server concurrency not supported") from concurrency_error
        return results
    finally:
        await client.close()


async def run_review_process(
    codex_bin: str,
    cwd: str,
    timeout_seconds: int,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    profile: Optional[str] = None,
    additional_developer_instructions: Optional[str] = None,
    review_mode: str = "uncommitted",
    extra_config_overrides: Optional[List[str]] = None,
) -> ReviewResult:
    client = await AppServerClient.start(
        codex_bin,
        profile=profile,
        extra_config_overrides=extra_config_overrides,
        cwd=cwd,
    )
    try:
        await client.initialize()
        return await run_single_review(
            client,
            cwd,
            timeout_seconds,
            model=model,
            model_provider=model_provider,
            additional_developer_instructions=additional_developer_instructions,
            review_mode=review_mode,
        )
    finally:
        await client.close()


async def run_reviews_processes(
    codex_bin: str,
    cwd: str,
    parallelism: int,
    timeout_seconds: int,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    profile: Optional[str] = None,
    additional_developer_instructions: Optional[str] = None,
    review_mode: str = "uncommitted",
    extra_config_overrides: Optional[List[str]] = None,
) -> List[ReviewResult]:
    tasks = [
        asyncio.create_task(
            run_review_process(
                codex_bin,
                cwd,
                timeout_seconds,
                model=model,
                model_provider=model_provider,
                profile=profile,
                additional_developer_instructions=additional_developer_instructions,
                review_mode=review_mode,
                extra_config_overrides=extra_config_overrides,
            )
        )
        for _ in range(parallelism)
    ]
    return await asyncio.gather(*tasks)


async def run_reviews(
    codex_bin: str,
    cwd: str,
    parallelism: int,
    timeout_seconds: int,
    concurrency_mode: str,
    model: Optional[str] = None,
    model_provider: Optional[str] = None,
    profile: Optional[str] = None,
    additional_developer_instructions: Optional[str] = None,
    review_mode: str = "uncommitted",
    extra_config_overrides: Optional[List[str]] = None,
) -> List[ReviewResult]:
    global _PREFER_PROCESS_MODE

    async def run_with_thread_fallback() -> List[ReviewResult]:
        global _PREFER_PROCESS_MODE
        try:
            return await run_reviews_threads(
                codex_bin,
                cwd,
                parallelism,
                timeout_seconds,
                model=model,
                model_provider=model_provider,
                profile=profile,
                additional_developer_instructions=additional_developer_instructions,
                review_mode=review_mode,
                extra_config_overrides=extra_config_overrides,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not should_fallback_to_process_mode(exc):
                raise
            process_results = await run_reviews_processes(
                codex_bin,
                cwd,
                parallelism,
                timeout_seconds,
                model=model,
                model_provider=model_provider,
                profile=profile,
                additional_developer_instructions=additional_developer_instructions,
                review_mode=review_mode,
                extra_config_overrides=extra_config_overrides,
            )
            _PREFER_PROCESS_MODE = True
            return process_results

    async def run_with_preferred_process_mode() -> List[ReviewResult]:
        global _PREFER_PROCESS_MODE
        try:
            return await run_reviews_processes(
                codex_bin,
                cwd,
                parallelism,
                timeout_seconds,
                model=model,
                model_provider=model_provider,
                profile=profile,
                additional_developer_instructions=additional_developer_instructions,
                review_mode=review_mode,
                extra_config_overrides=extra_config_overrides,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not should_fallback_to_process_mode(exc):
                _PREFER_PROCESS_MODE = False
                raise
            # Preferred process mode should not lock the server in a failing path.
            _PREFER_PROCESS_MODE = False
            return await run_with_thread_fallback()

    if parallelism < 1:
        raise ValueError("parallelism must be >= 1")
    concurrency_mode = concurrency_mode.lower()
    use_process_mode = _PREFER_PROCESS_MODE and concurrency_mode in {"threads", "auto"}
    if concurrency_mode == "threads":
        if use_process_mode:
            return await run_with_preferred_process_mode()
        return await run_with_thread_fallback()
    if concurrency_mode == "processes":
        return await run_reviews_processes(
            codex_bin,
            cwd,
            parallelism,
            timeout_seconds,
            model=model,
            model_provider=model_provider,
            profile=profile,
            additional_developer_instructions=additional_developer_instructions,
        )
    if concurrency_mode != "auto":
        raise ValueError(f"unsupported concurrency mode: {concurrency_mode}")

    if use_process_mode:
        return await run_with_preferred_process_mode()
    return await run_with_thread_fallback()


def resolve_cwd(path: Optional[str]) -> str:
    if path:
        return os.path.abspath(path)
    return os.getcwd()


__all__ = [
    "AppServerError",
    "BANNED_APP_SERVER_FEATURES",
    "ConcurrencyNotSupported",
    "MCP_DISABLED_ERROR_TEXT",
    "MCP_SERVER_LIST_ATTEMPTS",
    "build_app_server_command",
    "is_concurrency_error",
    "is_mcp_tool_call_notification",
    "list_mcp_server_names_with_retry",
    "matches_thread_turn",
    "parse_mcp_server_names",
    "resolve_banned_features",
    "timeout_error",
    "run_reviews",
    "resolve_cwd",
    "ReviewResult",
]
