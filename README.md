# Codex MCP Code Review

Run Codex app-server reviews of uncommitted changes via an MCP tool. Compared to the built-in `/review`, this keeps review context clean while fixes happen in the main session that retains implementation knowledge, reducing regressions and enabling longer autonomous runs with better code quality.

## Requirements

- Codex CLI installed and authenticated.
- uv installed.

## Configure Codex (MCP)

Codex loads MCP servers from `~/.codex/config.toml` and supports configuring them via the `codex mcp` CLI.

### Review profile (recommended)

Profile example (gpt-5.5, xhigh reasoning effort):

```toml
# ~/.codex/config.toml
[profiles.review]
model = "gpt-5.5"
model_reasoning_effort = "xhigh"
```

AGENTS.md example instruction:

```text
for verification call `review_uncommitted_changes: runs=1` until no issues
```

### Tool timeout (required)

Set `tool_timeout_sec` for the MCP server in `~/.codex/config.toml` to a value larger than the review timeout (`--timeout-seconds` passed to the server command). Example: if the review timeout is 2700 seconds, set `tool_timeout_sec = 3000`.

### Option A: CLI (recommended)

This registers a stdio MCP server that Codex launches when a session starts.

```bash
codex mcp add codex-code-review -- \
  uv run -m mcp_code_review.server --parallelism 1 --concurrency-mode auto --timeout-seconds 2700 \
  --profile review
```

The `codex mcp add` workflow is the supported way to add MCP servers from the CLI. After adding the server, set `tool_timeout_sec` in `~/.codex/config.toml` (see Option B) so it is higher than `--timeout-seconds`.

Additional review instructions are enabled by default. Existing configurations that include
`--enable additional_review_instructions` still work for backward compatibility.

To disable additional review instructions, add:

```bash
--disable additional_review_instructions
```

### Option B: config.toml

Add an MCP server entry in `~/.codex/config.toml`:

```toml
[mcp_servers.codex-code-review]
command = "uv"
tool_timeout_sec = 3000
args = [
  "run",
  "-m",
  "mcp_code_review.server",
  "--parallelism",
  "1",
  "--concurrency-mode",
  "auto",
  "--timeout-seconds",
  "2700",
  "--profile",
  "review"
]
```

Codex reads MCP server entries from the `mcp_servers` table in `~/.codex/config.toml`.

## Configure with uvx (run directly from Git)

If you prefer not to clone locally, you can run the server directly from the Git repository using `uvx`.

Repository: `https://github.com/Szpadel/codex-mcp-code-review`

### Codex (CLI)

```bash
codex mcp add codex-code-review-uvx -- \
  uvx --from git+https://github.com/Szpadel/codex-mcp-code-review \
  python -m mcp_code_review.server --parallelism 1 --concurrency-mode auto --timeout-seconds 2700 \
  --profile review
```

### Codex (config.toml)

```toml
[mcp_servers.codex-code-review-uvx]
command = "uvx"
tool_timeout_sec = 3000
args = [
  "--from",
  "git+https://github.com/Szpadel/codex-mcp-code-review",
  "python",
  "-m",
  "mcp_code_review.server",
  "--parallelism",
  "1",
  "--concurrency-mode",
  "auto",
  "--timeout-seconds",
  "2700",
  "--profile",
  "review"
]
```

### Claude Code (.mcp.json)

```json
{
  "mcpServers": {
    "codex-code-review-uvx": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Szpadel/codex-mcp-code-review",
        "python",
        "-m",
        "mcp_code_review.server",
        "--parallelism",
        "1",
        "--concurrency-mode",
        "auto",
        "--timeout-seconds",
        "2700",
        "--profile",
        "review"
      ],
      "env": {}
    }
  }
}
```

## Developer mode (run from source path)

If you want Codex to run the server directly from this source checkout, point `uv` at the project path.

### CLI

```bash
codex mcp add codex-code-review-dev -- \
  uv run --project /absolute/path/to/codex-mcp-code-review -m mcp_code_review.server \
  --parallelism 1 --concurrency-mode auto --timeout-seconds 2700 --profile review
```

### config.toml

```toml
[mcp_servers.codex-code-review-dev]
command = "uv"
tool_timeout_sec = 3000
args = [
  "run",
  "--project",
  "/absolute/path/to/codex-mcp-code-review",
  "-m",
  "mcp_code_review.server",
  "--parallelism",
  "1",
  "--concurrency-mode",
  "auto",
  "--timeout-seconds",
  "2700",
  "--profile",
  "review"
]
```

## Tool behavior

- Tool name: `review_uncommitted_changes`.
- Uses the native app-server review target `uncommittedChanges` (includes untracked files).
- Additional review instructions are enabled by default, exposing the
  `additional_developer_instructions` tool argument.
- When that argument is set, the server switches that run to a custom review target
  prompt built from a synced copy of Codex's native uncommitted-changes instructions and appends an
  `Additional review instructions:` section.
- Existing `--enable additional_review_instructions` usage is still accepted for backward
  compatibility.
- When disabled with `--disable additional_review_instructions`, the tool schema does not advertise
  `additional_developer_instructions`, and requests that send it anyway are rejected.
- Default runs: 4 (override by setting `--parallelism` on the MCP server config).
- Approval policy: never. Reads are confined by a Codex permissions profile (`mcp-code-review`):
  the platform's minimal paths (`:minimal`), the reviewed repository (`:project_roots`) and the
  tool prefixes `/opt/homebrew` and `/usr/local` when present (their `etc/` and `var/` denied);
  no network. Codex's own `read-only` sandbox is *not* used: it forbids writes but lets the
  model read the whole disk (home directory, `~/.ssh`, other repositories), and anything read
  is sent to the model provider. git runs with `GIT_CONFIG_GLOBAL=/dev/null` and
  `GIT_CONFIG_NOSYSTEM=1`, since its config files are outside the readable set.
- Banned features: the spawned Codex runs with `features.<name>=false` for `apps`, `collab`,
  `multi_agent`, `multi_agent_v2`, `memory_tool`, `spawn_csv` and `enable_fanout`. Codex refuses a
  `-c` key it does not know (0.179: "unknown configuration field"), and then `codex app-server` does
  not start. Each feature is therefore tried first on `codex features list` with the same override:
  - accepted: the feature is banned, and if `features list` shows it, it must report it disabled;
  - refused and absent from `features list`: the feature no longer exists in that Codex (removed or
    renamed), so it is dropped from the command line and named on stderr;
  - refused although `features list` shows it, or still enabled after the override: the review is
    refused rather than run with the feature on.
- Recursion guard: the spawned `codex app-server` has `CODEX_MCP_CODE_REVIEW_SPAWN_GUARD=1` in its
  environment (an environment variable needs nothing from Codex, which refuses unknown `-c` keys).
  A review server started below it, directly or through any chain of processes, exits with status 2:
  it looks for the variable in its own environment and in the environment of its ancestor processes
  (`/proc/PID/environ` on Linux, `ps -E` on macOS). The former `-c codex_mcp_code_review_spawn_guard=true`
  marker is still recognised on the command line.
