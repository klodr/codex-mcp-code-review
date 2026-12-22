import asyncio
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from mcp_code_review.app_server import (
    AppServerClient,
    AppServerError,
    BANNED_APP_SERVER_FEATURES,
    FEATURE_BAN_ERROR_TEXT,
    GIT_ISOLATION_ENV,
    MCP_DISABLED_ERROR_TEXT,
    MCP_SERVER_LIST_ATTEMPTS,
    REVIEW_PERMISSION_PROFILE,
    build_app_server_command,
    build_app_server_env,
    build_review_filesystem_policy,
    build_review_permission_assignments,
    detect_tool_prefixes,
    ensure_review_permission_profile,
    is_mcp_tool_call_notification,
    resolve_git_common_dir,
    resolve_git_paths,
    resolve_global_excludes_file,
    list_mcp_server_names_with_retry,
    parse_feature_states,
    parse_mcp_server_names,
    resolve_banned_features,
    run_reviews,
    run_single_review,
    should_fallback_to_process_mode,
)
from mcp_code_review.spawn_guard import (
    LEGACY_SPAWN_GUARD_CONFIG_KEY,
    SPAWN_GUARD_ENV_VALUE,
    SPAWN_GUARD_ENV_VAR,
)


class TestAppServerSpawnConfig(unittest.TestCase):
    def test_parse_mcp_server_names_deduplicates(self):
        payload = """
        [
          {"name": "review"},
          {"name": "serena"},
          {"name": "review"},
          {"name": 123},
          {}
        ]
        """
        self.assertEqual(parse_mcp_server_names(payload), ["review", "serena"])

    def test_parse_mcp_server_names_rejects_invalid_json(self):
        with self.assertRaises(AppServerError):
            parse_mcp_server_names("{not json")

    def test_build_app_server_command_disables_mcp_servers_and_banned_features(self):
        command = build_app_server_command(
            codex_bin="codex",
            profile="review",
            mcp_server_names=["review", "serena"],
        )

        self.assertEqual(command[0], "codex")
        self.assertEqual(command[-1], "app-server")
        self.assertIn("profile=review", command)
        self.assertEqual(
            BANNED_APP_SERVER_FEATURES,
            (
                "apps",
                "collab",
                "multi_agent",
                "multi_agent_v2",
                "memory_tool",
                "spawn_csv",
                "enable_fanout",
            ),
        )
        for feature in BANNED_APP_SERVER_FEATURES:
            self.assertIn(f"features.{feature}=false", command)
        # Codex 0.179 refuses unknown `-c` keys: the spawn guard is an environment marker.
        self.assertFalse(any(LEGACY_SPAWN_GUARD_CONFIG_KEY in part for part in command))
        self.assertFalse(any(SPAWN_GUARD_ENV_VAR in part for part in command))
        self.assertIn("mcp_servers.review.enabled=false", command)
        self.assertIn("mcp_servers.serena.enabled=false", command)

    def test_build_app_server_command_bans_only_the_given_features(self):
        command = build_app_server_command(
            codex_bin="codex",
            profile=None,
            mcp_server_names=[],
            banned_features=["apps", "collab"],
        )
        self.assertIn("features.apps=false", command)
        self.assertIn("features.collab=false", command)
        self.assertFalse(any(part.startswith("features.spawn_csv") for part in command))
        self.assertEqual(sum(part.startswith("features.") for part in command), 2)

    def test_build_app_server_command_without_any_ban(self):
        command = build_app_server_command("codex", None, [], banned_features=[])
        self.assertFalse(any(part.startswith("features.") for part in command))

    def test_build_app_server_command_restricts_reads_after_every_override(self):
        command = build_app_server_command(
            codex_bin="codex",
            profile=None,
            mcp_server_names=[],
            extra_config_overrides=['default_permissions=":danger-no-sandbox"'],
        )
        expected = build_review_permission_assignments()
        # The restriction is the last group of `-c` assignments before `app-server`,
        # so a caller-supplied override cannot widen it.
        tail = command[-(2 * len(expected) + 1):-1]
        self.assertEqual(tail[1::2], expected)
        self.assertEqual(set(tail[0::2]), {"-c"})
        self.assertEqual(expected[0], f'default_permissions="{REVIEW_PERMISSION_PROFILE}"')
        self.assertIn(f"permissions.{REVIEW_PERMISSION_PROFILE}.network.enabled=false", expected)

    def test_review_filesystem_policy_reads_only_platform_project_and_tools(self):
        policy = build_review_filesystem_policy(["/opt/homebrew"])
        self.assertEqual(
            policy,
            {
                ":minimal": "read",
                ":project_roots": "read",
                "/opt/homebrew": "read",
                "/opt/homebrew/etc": "deny",
                "/opt/homebrew/var": "deny",
            },
        )
        self.assertNotIn(":root", policy)
        self.assertFalse(any(path.startswith("/Users") or path.startswith("/home") for path in policy))

    def test_review_permission_assignment_is_a_toml_inline_table(self):
        assignment = build_review_permission_assignments(["/opt/homebrew"])[1]
        self.assertEqual(
            assignment,
            f"permissions.{REVIEW_PERMISSION_PROFILE}.filesystem="
            '{":minimal"="read",":project_roots"="read","/opt/homebrew"="read",'
            '"/opt/homebrew/etc"="deny","/opt/homebrew/var"="deny"}',
        )

    def test_detect_tool_prefixes_keeps_existing_prefixes_with_bin(self):
        with patch("mcp_code_review.app_server.os.path.isdir", side_effect=lambda p: p == "/opt/homebrew/bin"):
            self.assertEqual(detect_tool_prefixes(("/opt/homebrew", "/usr/local", "/opt/homebrew")), ["/opt/homebrew"])

    def test_app_server_env_isolates_git_config_and_keeps_base(self):
        env = build_app_server_env(
            {
                "PATH": "/usr/bin",
                "GIT_CONFIG_GLOBAL": "/Users/x/.gitconfig",
                "GIT_CONFIG_COUNT": "2",
                "GIT_CONFIG_KEY_1": "url.https://tok@x/.insteadOf",
                "GIT_CONFIG_VALUE_1": "https://x/",
            }
        )
        self.assertEqual(env["PATH"], "/usr/bin")
        for key, value in GIT_ISOLATION_ENV.items():
            self.assertEqual(env[key], value)
        self.assertNotIn("GIT_CONFIG_COUNT", env)
        self.assertNotIn("GIT_CONFIG_KEY_1", env)
        self.assertNotIn("GIT_CONFIG_VALUE_1", env)

    def test_app_server_env_carries_the_spawn_guard_marker(self):
        env = build_app_server_env({"PATH": "/usr/bin"})
        self.assertEqual(env[SPAWN_GUARD_ENV_VAR], SPAWN_GUARD_ENV_VALUE)
        # An inherited value (e.g. "0") cannot switch the marker off.
        env = build_app_server_env({SPAWN_GUARD_ENV_VAR: "0"})
        self.assertEqual(env[SPAWN_GUARD_ENV_VAR], SPAWN_GUARD_ENV_VALUE)

    def test_app_server_env_keeps_the_global_excludes_file(self):
        env = build_app_server_env({"PATH": "/usr/bin"}, excludes_file="/home/u/.config/git/ignore")
        self.assertEqual(env["GIT_CONFIG_COUNT"], "1")
        self.assertEqual(env["GIT_CONFIG_KEY_0"], "core.excludesFile")
        self.assertEqual(env["GIT_CONFIG_VALUE_0"], "/home/u/.config/git/ignore")

    def test_review_filesystem_policy_adds_extra_readable_paths(self):
        policy = build_review_filesystem_policy([], ["/repo/.git", "/home/u/.config/git/ignore"])
        self.assertEqual(policy["/repo/.git"], "read")
        self.assertEqual(policy["/home/u/.config/git/ignore"], "read")

    def test_permission_assignment_parses_as_toml_with_unusual_paths(self):
        odd = '/home/u/dossier \U0001F600 "cité" \\ tab\there/.config/git/ignore'
        assignment = build_review_permission_assignments([], [odd])[1]
        key, _, value = assignment.partition("=")
        parsed = tomllib.loads(f"x = {value}")["x"]
        self.assertEqual(parsed[odd], "read")
        self.assertEqual(parsed[":project_roots"], "read")
        self.assertTrue(key.endswith(".filesystem"))

    def test_app_server_env_declares_safe_directories(self):
        env = build_app_server_env({}, excludes_file="/h/ignore", safe_directories=["/r", "/m", "/r"])
        self.assertEqual(env["GIT_CONFIG_COUNT"], "3")
        self.assertEqual((env["GIT_CONFIG_KEY_0"], env["GIT_CONFIG_VALUE_0"]), ("core.excludesFile", "/h/ignore"))
        self.assertEqual((env["GIT_CONFIG_KEY_1"], env["GIT_CONFIG_VALUE_1"]), ("safe.directory", "/r"))
        self.assertEqual((env["GIT_CONFIG_KEY_2"], env["GIT_CONFIG_VALUE_2"]), ("safe.directory", "/m"))
        self.assertNotIn("GIT_CONFIG_KEY_3", env)

    def test_ensure_review_permission_profile(self):
        ensure_review_permission_profile({"activePermissionProfile": {"id": REVIEW_PERMISSION_PROFILE}})
        for response in (None, {}, {"activePermissionProfile": {"id": ":read-only"}}, {"activePermissionProfile": "x"}):
            with self.assertRaises(AppServerError):
                ensure_review_permission_profile(response)


def _git(*args, cwd):
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", *args],
        cwd=cwd, check=True, capture_output=True,
    )


class TestGitPathsForReview(unittest.TestCase):
    def test_global_excludes_file_defaults_to_xdg_location(self):
        with tempfile.TemporaryDirectory() as home:
            env = {"HOME": home, "PATH": os.environ.get("PATH", "")}
            self.assertIsNone(resolve_global_excludes_file(env))
            ignore = os.path.join(home, ".config", "git", "ignore")
            os.makedirs(os.path.dirname(ignore))
            with open(ignore, "w") as fh:
                fh.write("*.env\n")
            self.assertEqual(resolve_global_excludes_file(env), os.path.abspath(ignore))

    def test_git_common_dir_only_for_linked_worktrees(self):
        with tempfile.TemporaryDirectory() as root:
            main = os.path.join(root, "main")
            linked = os.path.join(root, "linked")
            os.makedirs(main)
            _git("init", "-q", cwd=main)
            with open(os.path.join(main, "f"), "w") as fh:
                fh.write("x\n")
            _git("add", "f", cwd=main)
            _git("commit", "-q", "-m", "init", cwd=main)
            _git("worktree", "add", "-q", linked, cwd=main)
            env = dict(os.environ)
            self.assertEqual(resolve_git_paths(main, env), (os.path.realpath(main), None))
            self.assertEqual(
                resolve_git_paths(linked, env),
                (os.path.realpath(linked), os.path.realpath(os.path.join(main, ".git"))),
            )
            self.assertIsNone(resolve_git_common_dir(main, env))
            self.assertEqual(
                resolve_git_common_dir(linked, env), os.path.realpath(os.path.join(main, ".git"))
            )
            self.assertIsNone(resolve_git_common_dir(root, env))
            self.assertIsNone(resolve_git_common_dir(None, env))

    def test_is_mcp_tool_call_notification_variants(self):
        self.assertTrue(
            is_mcp_tool_call_notification({"method": "item/mcpToolCall/progress", "params": {}})
        )
        self.assertTrue(
            is_mcp_tool_call_notification(
                {"method": "event/msg", "params": {"msg": {"type": "mcp_tool_call_begin"}}}
            )
        )
        self.assertTrue(
            is_mcp_tool_call_notification(
                {"method": "item/completed", "params": {"item": {"type": "mcpToolCall"}}}
            )
        )
        self.assertFalse(
            is_mcp_tool_call_notification(
                {"method": "item/completed", "params": {"item": {"type": "exitedReviewMode"}}}
            )
        )


def _make_fake_codex(
    directory, listed, refused=(), pinned=(), baseline_exit=0, garbage=False, garbage_with_overrides=False,
    refused_otherwise=(),
):
    """A stand-in `codex` that only implements `[-c k=v]... features list`.

    `listed`: {feature: (stage, enabled)} shown by `features list`;
    `garbage`: unreadable output, always / only when overrides are given (`garbage_with_overrides`);
    `refused`: features whose `-c features.<name>=...` is rejected as unknown (they may
    or may not be listed, aliases accepted by `-c` but absent from the list are simply
    not in `listed`); `refused_otherwise`: rejected for another reason; `pinned`: listed features that stay as they are whatever `-c` says.
    """
    config = {
        "listed": {name: list(value) for name, value in listed.items()},
        "refused": list(refused),
        "pinned": list(pinned),
        "baseline_exit": baseline_exit,
        "garbage": garbage,
        "garbage_with_overrides": garbage_with_overrides,
        "refused_otherwise": list(refused_otherwise),
    }
    script = os.path.join(directory, "fake_codex.py")
    path = os.path.join(directory, "codex")
    with open(script, "w") as handle:
        handle.write(
            textwrap.dedent(
                f"""\
                import sys
                config = {config!r}
                args = sys.argv[1:]
                overrides = []
                while args[:1] == ["-c"]:
                    overrides.append(args[1])
                    args = args[2:]
                if args != ["features", "list"]:
                    sys.stderr.write("unexpected arguments\\n")
                    sys.exit(64)
                if not overrides and config["baseline_exit"]:
                    sys.stderr.write("features list failed\\n")
                    sys.exit(config["baseline_exit"])
                states = config["listed"]
                for override in overrides:
                    key, _, value = override.partition("=")
                    name = key[len("features."):]
                    if name in config["refused"]:
                        sys.stderr.write(
                            "Error: unknown configuration field `%s` for -c/--config.\\n" % key
                        )
                        sys.exit(1)
                    if name in config["refused_otherwise"]:
                        sys.stderr.write("Error: features.%s is pinned by requirements.toml\\n" % name)
                        sys.exit(1)
                    if name in states and name not in config["pinned"]:
                        states[name][1] = value == "true"
                if config["garbage"] or (overrides and config["garbage_with_overrides"]):
                    print("<<not a feature table>>")
                else:
                    for name, (stage, enabled) in states.items():
                        print("%-40s %-18s %s" % (name, stage, "true" if enabled else "false"))
                """
            )
        )
    # A shell wrapper rather than a shebang on the interpreter: no limit on the path length.
    with open(path, "w") as handle:
        handle.write(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(script)} \"$@\"\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
    return path


# What Codex 0.179.0 reports for the features this server bans (checked by hand): `collab`
# and `memory_tool` are accepted by `-c` but absent from the list, `spawn_csv` is unknown.
CODEX_0179_LISTED = {
    "apps": ("stable", True),
    "multi_agent": ("deprecated", True),
    "multi_agent_v2": ("stable", False),
    "enable_fanout": ("removed", False),
    "memories": ("stable", False),
    "agent_message_board": ("under development", False),
}


class TestParseFeatureStates(unittest.TestCase):
    def test_parses_name_stage_and_state(self):
        raw = (
            "apps                                     stable             true\n"
            "apply_patch_freeform                     removed            false\n"
            "code_mode_only_strict_3p_tools           under development  false\n"
            "\n"
        )
        self.assertEqual(
            parse_feature_states(raw),
            {"apps": True, "apply_patch_freeform": False, "code_mode_only_strict_3p_tools": False},
        )

    def test_ignores_lines_that_are_not_feature_rows(self):
        self.assertEqual(parse_feature_states("Error: boom\n<<not a feature table>>\n"), {})
        self.assertEqual(parse_feature_states(""), {})


class TestResolveBannedFeatures(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _codex(self, **kwargs):
        return _make_fake_codex(self._tmp.name, **kwargs)

    async def test_keeps_accepted_features_aliases_included_and_drops_removed_ones(self):
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["spawn_csv"])
        with patch("mcp_code_review.app_server._REPORTED_REMOVED_FEATURES", set()), patch("sys.stderr") as stderr:
            banned = await resolve_banned_features(codex)
            await resolve_banned_features(codex)
        self.assertEqual(
            banned,
            ["apps", "collab", "multi_agent", "multi_agent_v2", "memory_tool", "enable_fanout"],
        )
        written = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("spawn_csv", written)
        self.assertNotIn("apps", written)
        self.assertEqual(written.count("spawn_csv"), 1)  # named once, not at every start

    async def test_bans_everything_when_codex_knows_every_feature(self):
        listed = {name: ("stable", True) for name in BANNED_APP_SERVER_FEATURES}
        self.assertEqual(
            await resolve_banned_features(self._codex(listed=listed)),
            list(BANNED_APP_SERVER_FEATURES),
        )

    async def test_a_feature_codex_cannot_disable_but_still_lists_is_an_error(self):
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["multi_agent"])
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(codex)
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))
        self.assertIn("multi_agent", str(ctx.exception))

    async def test_an_unlisted_feature_refused_for_another_reason_is_an_error(self):
        # Not listed (like the aliases) and refused, but not as an unknown field: it may exist.
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["spawn_csv"], refused_otherwise=["memory_tool"])
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(codex)
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))
        self.assertIn("memory_tool", str(ctx.exception))
        self.assertIn("pinned by requirements.toml", str(ctx.exception))

    async def test_a_ban_codex_accepts_but_does_not_apply_is_an_error(self):
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["spawn_csv"], pinned=["apps"])
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(codex)
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))
        self.assertIn("apps", str(ctx.exception))

    async def test_refuses_to_guess_when_features_list_fails(self):
        codex = self._codex(listed=CODEX_0179_LISTED, baseline_exit=3)
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(codex)
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))

    async def test_refuses_to_guess_when_features_list_is_unreadable(self):
        # Without the listing a refused feature cannot be told from a removed one.
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["spawn_csv"], garbage=True)
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(codex)
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))

    async def test_a_listed_feature_that_cannot_be_read_back_is_an_error(self):
        # Valid baseline, but the run with the override prints nothing usable: a listed
        # feature cannot be confirmed disabled, whereas an alias missing from the list can.
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["spawn_csv"], garbage_with_overrides=True)
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(codex)
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))
        self.assertIn("apps", str(ctx.exception))
        self.assertEqual(await resolve_banned_features(codex, features=("collab", "memory_tool")), ["collab", "memory_tool"])

    async def test_missing_codex_binary_is_an_error(self):
        with self.assertRaises(AppServerError) as ctx:
            await resolve_banned_features(os.path.join(self._tmp.name, "no-such-codex"))
        self.assertIn(FEATURE_BAN_ERROR_TEXT, str(ctx.exception))

    async def test_explicit_feature_list_is_deduplicated_and_checked(self):
        codex = self._codex(listed=CODEX_0179_LISTED, refused=["spawn_csv"])
        banned = await resolve_banned_features(codex, features=("apps", "apps", "spawn_csv", "collab"))
        self.assertEqual(banned, ["apps", "collab"])

    async def test_ban_error_never_falls_back_to_process_mode(self):
        self.assertFalse(should_fallback_to_process_mode(AppServerError(f"{FEATURE_BAN_ERROR_TEXT}: x")))
        self.assertTrue(should_fallback_to_process_mode(AppServerError("codex app-server closed stdout")))


@unittest.skipUnless(shutil.which("codex"), "codex is not installed")
class TestRealCodexFeatureBan(unittest.IsolatedAsyncioTestCase):
    """Checks the probe against the installed Codex, whatever its version."""

    @staticmethod
    def _accepts(feature):
        result = subprocess.run(
            ["codex", "-c", f"features.{feature}=false", "features", "list"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return result.returncode == 0

    async def test_probe_agrees_with_the_installed_codex(self):
        banned = await resolve_banned_features("codex")
        self.assertTrue(set(banned) <= set(BANNED_APP_SERVER_FEATURES))
        for feature in BANNED_APP_SERVER_FEATURES:
            self.assertEqual(feature in banned, self._accepts(feature), feature)


class _EmptyStdout:
    async def read(self, _size):
        return b""


class TestStartUsesProbedFeatures(unittest.IsolatedAsyncioTestCase):
    async def test_start_bans_the_probed_features_and_marks_the_environment(self):
        captured = {}

        async def fake_exec(*cmd, **kwargs):
            captured["cmd"] = list(cmd)
            captured["env"] = kwargs["env"]
            return SimpleNamespace(stdin=MagicMock(), stdout=_EmptyStdout(), returncode=0)

        with (
            patch("mcp_code_review.app_server.list_mcp_server_names_with_retry", new=AsyncMock(return_value=["m"])),
            patch("mcp_code_review.app_server.resolve_banned_features", new=AsyncMock(return_value=["apps"])),
            patch("mcp_code_review.app_server.asyncio.create_subprocess_exec", new=fake_exec),
        ):
            client = await AppServerClient.start("codex", env={"PATH": "/usr/bin"})
            await client.close()

        cmd = captured["cmd"]
        self.assertEqual(cmd[-1], "app-server")
        self.assertIn("features.apps=false", cmd)
        self.assertFalse(any(part.startswith("features.") and part != "features.apps=false" for part in cmd))
        self.assertFalse(any(LEGACY_SPAWN_GUARD_CONFIG_KEY in part for part in cmd))
        self.assertIn("mcp_servers.m.enabled=false", cmd)
        self.assertEqual(captured["env"][SPAWN_GUARD_ENV_VAR], SPAWN_GUARD_ENV_VALUE)

    async def test_start_does_not_launch_app_server_when_the_ban_cannot_be_applied(self):
        launched = AsyncMock()
        with (
            patch("mcp_code_review.app_server.list_mcp_server_names_with_retry", new=AsyncMock(return_value=[])),
            patch(
                "mcp_code_review.app_server.resolve_banned_features",
                new=AsyncMock(side_effect=AppServerError(f"{FEATURE_BAN_ERROR_TEXT}: x")),
            ),
            patch("mcp_code_review.app_server.asyncio.create_subprocess_exec", new=launched),
        ):
            with self.assertRaises(AppServerError):
                await AppServerClient.start("codex", env={"PATH": "/usr/bin"})
        launched.assert_not_called()


class TestMcpServerNameRetry(unittest.IsolatedAsyncioTestCase):
    async def test_list_mcp_server_names_retries_once(self):
        list_once = AsyncMock(side_effect=[AppServerError("transient"), ["review"]])
        with patch("mcp_code_review.app_server._list_mcp_server_names_once", list_once):
            names = await list_mcp_server_names_with_retry("codex", profile="review")

        self.assertEqual(names, ["review"])
        self.assertEqual(list_once.await_count, 2)

    async def test_list_mcp_server_names_fails_after_retry(self):
        list_once = AsyncMock(
            side_effect=[AppServerError("first"), AppServerError("second")]
        )
        with patch("mcp_code_review.app_server._list_mcp_server_names_once", list_once):
            with self.assertRaises(AppServerError):
                await list_mcp_server_names_with_retry("codex", profile=None)

        self.assertEqual(list_once.await_count, MCP_SERVER_LIST_ATTEMPTS)


class TestRunReviewsFallback(unittest.IsolatedAsyncioTestCase):
    async def test_auto_falls_back_to_process_mode_on_thread_failure(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=AppServerError("codex app-server closed stdout")),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(return_value=["process-result"]),
            ) as run_processes,
        ):
            result = await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertEqual(result, ["process-result"])
        self.assertEqual(run_threads.await_count, 1)
        self.assertEqual(run_processes.await_count, 1)

    async def test_auto_remembers_thread_failure_and_starts_next_review_in_process_mode(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=AppServerError("thread failure")),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(side_effect=[["first"], ["second"]]),
            ) as run_processes,
        ):
            first = await run_reviews("codex", "/tmp/repo", 2, 30, "auto")
            second = await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertEqual(first, ["first"])
        self.assertEqual(second, ["second"])
        self.assertEqual(run_threads.await_count, 1)
        self.assertEqual(run_processes.await_count, 2)

    async def test_threads_mode_falls_back_to_process_mode_on_failure(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=AppServerError("thread failure")),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(return_value=["process-result"]),
            ) as run_processes,
        ):
            result = await run_reviews("codex", "/tmp/repo", 2, 30, "threads")

        self.assertEqual(result, ["process-result"])
        self.assertEqual(run_threads.await_count, 1)
        self.assertEqual(run_processes.await_count, 1)

    async def test_threads_mode_uses_process_mode_when_memory_prefers_processes(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", True),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(return_value=["thread-result"]),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(return_value=["process-result"]),
            ) as run_processes,
        ):
            result = await run_reviews("codex", "/tmp/repo", 2, 30, "threads")

        self.assertEqual(result, ["process-result"])
        self.assertEqual(run_threads.await_count, 0)
        self.assertEqual(run_processes.await_count, 1)

    async def test_auto_does_not_remember_process_mode_when_fallback_fails(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=[AppServerError("thread failure"), ["thread-result"]]),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(side_effect=[AppServerError("process failure")]),
            ) as run_processes,
        ):
            with self.assertRaises(AppServerError):
                await run_reviews("codex", "/tmp/repo", 2, 30, "auto")
            second = await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertEqual(second, ["thread-result"])
        self.assertEqual(run_threads.await_count, 2)
        self.assertEqual(run_processes.await_count, 1)

    async def test_auto_does_not_fallback_on_mcp_policy_violation(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=AppServerError(MCP_DISABLED_ERROR_TEXT)),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(return_value=["process-result"]),
            ) as run_processes,
        ):
            with self.assertRaises(AppServerError) as ctx:
                await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertEqual(str(ctx.exception), MCP_DISABLED_ERROR_TEXT)
        self.assertEqual(run_threads.await_count, 1)
        self.assertEqual(run_processes.await_count, 0)

    async def test_auto_does_not_fallback_on_wrapped_mcp_policy_violation(self):
        wrapped_error = (
            "{'code': -32000, 'message': "
            f"'{MCP_DISABLED_ERROR_TEXT}'"
            "}"
        )
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=AppServerError(wrapped_error)),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(return_value=["process-result"]),
            ) as run_processes,
        ):
            with self.assertRaises(AppServerError) as ctx:
                await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertIn(MCP_DISABLED_ERROR_TEXT, str(ctx.exception))
        self.assertEqual(run_threads.await_count, 1)
        self.assertEqual(run_processes.await_count, 0)

    async def test_auto_does_not_fallback_on_timeout_error(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", False),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(side_effect=AppServerError("codex review timed out after 30s")),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(return_value=["process-result"]),
            ) as run_processes,
        ):
            with self.assertRaises(AppServerError) as ctx:
                await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertIn("timed out", str(ctx.exception).lower())
        self.assertEqual(run_threads.await_count, 1)
        self.assertEqual(run_processes.await_count, 0)

    async def test_auto_recovers_to_threads_when_preferred_process_mode_fails(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", True),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(return_value=["thread-result"]),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(side_effect=AppServerError("process failure")),
            ) as run_processes,
        ):
            result = await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertEqual(result, ["thread-result"])
        self.assertEqual(run_processes.await_count, 1)
        self.assertEqual(run_threads.await_count, 1)

    async def test_auto_preferred_process_mode_does_not_retry_threads_on_mcp_policy_violation(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", True),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(return_value=["thread-result"]),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(side_effect=AppServerError(MCP_DISABLED_ERROR_TEXT)),
            ) as run_processes,
        ):
            with self.assertRaises(AppServerError) as ctx:
                await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertEqual(str(ctx.exception), MCP_DISABLED_ERROR_TEXT)
        self.assertEqual(run_processes.await_count, 1)
        self.assertEqual(run_threads.await_count, 0)

    async def test_auto_preferred_process_mode_clears_memory_on_hard_process_error(self):
        with (
            patch("mcp_code_review.app_server._PREFER_PROCESS_MODE", True),
            patch(
                "mcp_code_review.app_server.run_reviews_threads",
                new=AsyncMock(return_value=["thread-result"]),
            ) as run_threads,
            patch(
                "mcp_code_review.app_server.run_reviews_processes",
                new=AsyncMock(side_effect=[AppServerError("codex review timed out after 30s")]),
            ) as run_processes,
        ):
            with self.assertRaises(AppServerError) as ctx:
                await run_reviews("codex", "/tmp/repo", 2, 30, "auto")
            second = await run_reviews("codex", "/tmp/repo", 2, 30, "auto")

        self.assertIn("timed out", str(ctx.exception).lower())
        self.assertEqual(second, ["thread-result"])
        self.assertEqual(run_processes.await_count, 1)
        self.assertEqual(run_threads.await_count, 1)


class _RecordingClient:
    def __init__(self) -> None:
        self.requests = []

    async def request(self, method, params=None):
        self.requests.append((method, params))
        if method == "thread/start":
            return {
                "thread": {"id": "thread-1"},
                "activePermissionProfile": {"id": REVIEW_PERMISSION_PROFILE, "extends": None},
            }
        if method == "review/start":
            return {"turn": {"id": "turn-1"}, "reviewThreadId": "thread-1"}
        raise AssertionError(f"unexpected method: {method}")

    def add_tracker(self, tracker):
        tracker.future.set_result(
            '{"verdict":"pass","summary":"ok","comment_markdown":""}'
        )


class TestRunSingleReview(unittest.IsolatedAsyncioTestCase):
    async def test_refuses_to_review_without_the_permission_profile(self):
        client = _RecordingClient()

        async def request(method, params=None):
            client.requests.append((method, params))
            return {"thread": {"id": "thread-1"}}

        client.request = request
        with self.assertRaises(AppServerError):
            await run_single_review(client, cwd="/tmp/project", timeout_seconds=5)
        self.assertEqual([m for m, _ in client.requests], ["thread/start"])

    async def test_thread_start_payload_omits_base_instructions(self):
        client = _RecordingClient()

        result = await run_single_review(
            client,
            cwd="/tmp/project",
            timeout_seconds=5,
            model="gpt-5",
            model_provider="openai",
        )

        self.assertEqual(result.verdict, "pass")
        self.assertEqual(client.requests[0][0], "thread/start")
        thread_start_payload = client.requests[0][1]
        self.assertEqual(thread_start_payload["cwd"], "/tmp/project")
        self.assertEqual(thread_start_payload["approvalPolicy"], "never")
        # An explicit sandbox mode would replace the read-restricting permissions
        # profile set on the app-server command line.
        self.assertNotIn("sandbox", thread_start_payload)
        self.assertNotIn("sandboxPolicy", thread_start_payload)
        self.assertEqual(thread_start_payload["model"], "gpt-5")
        self.assertEqual(thread_start_payload["modelProvider"], "openai")
        self.assertNotIn("baseInstructions", thread_start_payload)

    async def test_review_start_uses_uncommitted_changes_without_extra_instructions(self):
        client = _RecordingClient()

        await run_single_review(
            client,
            cwd="/tmp/project",
            timeout_seconds=5,
        )

        self.assertEqual(client.requests[1][0], "review/start")
        review_start_payload = client.requests[1][1]
        self.assertEqual(review_start_payload["delivery"], "inline")
        self.assertEqual(review_start_payload["target"], {"type": "uncommittedChanges"})

    async def test_review_start_uses_custom_prompt_with_extra_instructions(self):
        client = _RecordingClient()

        await run_single_review(
            client,
            cwd="/tmp/project",
            timeout_seconds=5,
            additional_developer_instructions="  Check generated files carefully.  ",
        )

        self.assertEqual(client.requests[1][0], "review/start")
        review_start_payload = client.requests[1][1]
        self.assertEqual(review_start_payload["delivery"], "inline")
        self.assertEqual(review_start_payload["target"]["type"], "custom")
        self.assertIn(
            "Review the current code changes (staged, unstaged, and untracked files)",
            review_start_payload["target"]["instructions"],
        )
        self.assertIn(
            "Additional review instructions:\nCheck generated files carefully.",
            review_start_payload["target"]["instructions"],
        )


if __name__ == "__main__":
    unittest.main()
