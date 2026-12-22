import contextlib
import io
import os
import subprocess
import sys
import textwrap
import time
import unittest
from unittest.mock import patch

from mcp_code_review import server
from mcp_code_review.server import RecursiveReviewCallError
from mcp_code_review.server import ensure_not_recursive_review_call
from mcp_code_review.spawn_guard import LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT
from mcp_code_review.spawn_guard import SPAWN_GUARD_ENV_VALUE
from mcp_code_review.spawn_guard import SPAWN_GUARD_ENV_VAR
from mcp_code_review.spawn_guard import find_guarded_app_server_ancestor_cmdline
from mcp_code_review.spawn_guard import find_guarded_app_server_in_cmdlines
from mcp_code_review.spawn_guard import has_guard_env_marker
from mcp_code_review.spawn_guard import is_guarded_app_server_cmdline
from mcp_code_review.spawn_guard import is_guarded_environ
from mcp_code_review.spawn_guard import process_has_guard_env_marker
from mcp_code_review.spawn_guard import spawn_guard_env

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKER = f"{SPAWN_GUARD_ENV_VAR}={SPAWN_GUARD_ENV_VALUE}"


def _env(marked: bool) -> dict:
    env = {k: v for k, v in os.environ.items() if k != SPAWN_GUARD_ENV_VAR}
    env["PYTHONPATH"] = REPO_ROOT
    if marked:
        env.update(spawn_guard_env())
    return env


def _outside_a_guarded_process() -> bool:
    return find_guarded_app_server_ancestor_cmdline() is None


class TestLegacyCommandLineMarker(unittest.TestCase):
    def test_is_guarded_app_server_cmdline_detects_marker(self):
        cmdline = f"codex -c {LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT} app-server"
        self.assertTrue(is_guarded_app_server_cmdline(cmdline))

    def test_is_guarded_app_server_cmdline_requires_both_parts(self):
        self.assertFalse(is_guarded_app_server_cmdline("codex app-server"))
        self.assertFalse(is_guarded_app_server_cmdline(LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT))

    def test_find_guarded_app_server_in_cmdlines(self):
        cmdlines = [
            "uv run -m mcp_code_review.server",
            "codex -c profile=review app-server",
            f"codex -c {LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT} app-server",
        ]
        guarded = find_guarded_app_server_in_cmdlines(cmdlines)
        self.assertEqual(guarded, cmdlines[2])


class TestEnvironmentMarker(unittest.TestCase):
    def test_spawn_guard_env_is_the_marker(self):
        self.assertEqual(spawn_guard_env(), {SPAWN_GUARD_ENV_VAR: SPAWN_GUARD_ENV_VALUE})

    def test_is_guarded_environ(self):
        self.assertTrue(is_guarded_environ({SPAWN_GUARD_ENV_VAR: SPAWN_GUARD_ENV_VALUE}))
        self.assertFalse(is_guarded_environ({}))
        self.assertFalse(is_guarded_environ({SPAWN_GUARD_ENV_VAR: "0"}))

    def test_marker_in_ps_style_output(self):
        self.assertTrue(has_guard_env_marker(f"codex app-server HOME=/Users/x {MARKER} PATH=/usr/bin"))
        self.assertTrue(has_guard_env_marker(f"{MARKER} PATH=/usr/bin"))
        self.assertTrue(has_guard_env_marker(f"codex app-server PATH=/usr/bin {MARKER}"))

    def test_marker_must_match_exactly(self):
        self.assertFalse(has_guard_env_marker(""))
        self.assertFalse(has_guard_env_marker("codex app-server PATH=/usr/bin"))
        self.assertFalse(has_guard_env_marker(f"codex app-server X{MARKER}"))
        self.assertFalse(has_guard_env_marker(f"codex app-server {MARKER}0"))
        self.assertFalse(has_guard_env_marker(f"codex app-server {SPAWN_GUARD_ENV_VAR}=0"))
        self.assertFalse(has_guard_env_marker(f"codex app-server {SPAWN_GUARD_ENV_VAR}_X={SPAWN_GUARD_ENV_VALUE}"))

    def test_own_process_uses_its_own_environment(self):
        with patch.dict(os.environ, {SPAWN_GUARD_ENV_VAR: SPAWN_GUARD_ENV_VALUE}):
            self.assertTrue(process_has_guard_env_marker(os.getpid()))
        with patch.dict(os.environ):
            os.environ.pop(SPAWN_GUARD_ENV_VAR, None)
            self.assertFalse(process_has_guard_env_marker(os.getpid()))


class TestRealProcesses(unittest.TestCase):
    """Real child processes: reads the environment as Linux (/proc) or macOS (ps -E) does."""

    def _sleeper(self, marked: bool) -> subprocess.Popen:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            env=_env(marked),
            stdin=subprocess.DEVNULL,
        )
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        # `ps -E` needs the process to have finished exec.
        deadline = time.time() + 10
        while time.time() < deadline and not process_has_guard_env_marker(child.pid) == marked:
            time.sleep(0.05)
        return child

    def test_marker_is_read_from_another_process(self):
        self.assertTrue(process_has_guard_env_marker(self._sleeper(marked=True).pid))

    def test_unmarked_process_is_not_guarded(self):
        self.assertFalse(process_has_guard_env_marker(self._sleeper(marked=False).pid))

    def test_unreadable_process_is_not_guarded(self):
        # A process that does not exist has no readable environment.
        child = subprocess.Popen([sys.executable, "-c", "pass"], env=_env(True))
        child.wait()
        self.assertFalse(process_has_guard_env_marker(child.pid))


class TestAncestorDetection(unittest.TestCase):
    """The review server started below a marked process (the spawned app-server) is refused."""

    # Stands for the spawned `codex app-server`: its own environment is marked (or not), and
    # it starts the review server in a *clean* environment, so that only the ancestor's
    # environment can reveal the guard (an MCP server started by Codex gets a filtered one).
    _APP_SERVER_STAND_IN = textwrap.dedent(
        """\
        import os, subprocess, sys
        env = {k: v for k, v in os.environ.items() if k != sys.argv[1]}
        child = subprocess.run(
            [sys.executable, "-c", sys.argv[2]],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
        )
        sys.stdout.write(child.stdout)
        sys.stderr.write(child.stderr)
        sys.exit(child.returncode)
        """
    )

    def _run_below(self, marked: bool, grandchild_code: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-c", self._APP_SERVER_STAND_IN, SPAWN_GUARD_ENV_VAR, grandchild_code],
            env=_env(marked),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=180,
        )

    def setUp(self):
        if not _outside_a_guarded_process():
            self.skipTest("the tests themselves run below a guarded process")

    def test_a_process_below_a_marked_one_finds_the_marker(self):
        code = (
            "from mcp_code_review.spawn_guard import find_guarded_app_server_ancestor_cmdline as f;"
            "print('GUARDED' if f() else 'FREE')"
        )
        result = self._run_below(True, code)
        self.assertEqual(result.stdout.strip(), "GUARDED", result.stderr)

    def test_a_process_below_an_unmarked_one_is_free(self):
        code = (
            "from mcp_code_review.spawn_guard import find_guarded_app_server_ancestor_cmdline as f;"
            "print('GUARDED' if f() else 'FREE')"
        )
        result = self._run_below(False, code)
        self.assertEqual(result.stdout.strip(), "FREE", result.stderr)

    def test_review_server_refuses_to_start_below_a_marked_process(self):
        result = self._run_below(True, "from mcp_code_review.server import main; main()")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(server.RECURSIVE_REVIEW_ERROR_TEXT, result.stderr)

    def test_review_server_starts_below_an_unmarked_process(self):
        result = self._run_below(False, "from mcp_code_review.server import main; main()")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(server.RECURSIVE_REVIEW_ERROR_TEXT, result.stderr)

    def test_review_server_refuses_to_start_with_the_marker_in_its_own_environment(self):
        # What a shell command run by the reviewing model inherits from the app-server.
        result = subprocess.run(
            [sys.executable, "-m", "mcp_code_review.server"],
            env=_env(True),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(server.RECURSIVE_REVIEW_ERROR_TEXT, result.stderr)


class TestEnsureNotRecursiveReviewCall(unittest.TestCase):
    def test_ensure_not_recursive_review_call_allows_non_guarded(self):
        with patch(
            "mcp_code_review.server.find_guarded_app_server_ancestor_cmdline",
            return_value=None,
        ):
            ensure_not_recursive_review_call()

    def test_ensure_not_recursive_review_call_blocks_guarded_context(self):
        with patch(
            "mcp_code_review.server.find_guarded_app_server_ancestor_cmdline",
            return_value=f"codex -c {LEGACY_SPAWN_GUARD_CONFIG_ASSIGNMENT} app-server",
        ):
            with self.assertRaises(RecursiveReviewCallError):
                ensure_not_recursive_review_call()

    def test_main_exits_with_status_2_in_a_guarded_context(self):
        stderr = io.StringIO()
        with (
            patch("mcp_code_review.server.find_guarded_app_server_ancestor_cmdline", return_value="x"),
            contextlib.redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as ctx:
                server.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn(server.RECURSIVE_REVIEW_ERROR_TEXT, stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
