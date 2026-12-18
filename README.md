# DevGovern

Harness-agnostic development governance kernel for AI-assisted coding.
Zero third-party dependencies (Python 3.10+ stdlib only), zero database, zero harness lock-in.

## Architecture: Two-Layer Design

- **Plumbing (Engine & State)**: Pure Python CLI + local human-readable files under `.govern/` (`.govern/ledger.json`, `.govern/evidence/<diff_hash>.json`, `.govern/reviews/<diff_hash>.json`, `.govern/briefs/`). Any AI harness (Claude Code, Antigravity, Cursor, Codex, or CI) reads and writes the exact same on-disk state with zero shared chat history.
- **Porcelain ("Lazy Mode" via MCP)**: Zero-dependency stdio JSON-RPC 2.0 MCP server (`devgovern mcp`) exposing 6 high-level tools (`govern_brief`, `govern_lock_intent`, `govern_check`, `govern_remember`, `govern_refute`, `govern_ingest_review`) paired with thin protocol snippets injected into `CLAUDE.md` and `.antigravity/rules.md` by `devgovern init`.

## 5 Core Invariants

1. **INV-001 — Zero Harness Coupling**: Core logic never depends on Claude Code hooks, Antigravity plugins, or proprietary session formats; all interaction is strictly CLI or standard MCP.
2. **INV-002 — Zero Heavy Infrastructure**: All governance state is local structured JSON/YAML with no external database or daemon.
3. **INV-003 — Evidence Bound to Candidate Snapshot**: Every `verify` and `review` credential binds to the exact workspace snapshot hash (`git diff` + untracked files). Changing a single byte invalidates prior passes (Fail-Closed).
4. **INV-004 — Isolated Context for Blind Review & PM Pre-Flight**: Reviewers and PM challengers run in fresh stateless calls without the implementer's conversation history. HTTP providers have zero filesystem write capability; CLI fallback runs in an isolated temp directory with sanitized `HOME`/config env, tool-disable flags, and pre/post snapshot + `.govern/` runtime hash checks.
5. **INV-005 — Never Block Exploration**: Governance only gates formal integration or pass claims; exploratory work is always unrestricted.

## Quick Install

Editable install (exposes `devgovern` on `PATH`):

```bash
pip install -e .
```

Zero-install mode (run directly from source on any Python 3.10+ machine):

```bash
# POSIX
PYTHONPATH=/path/to/DevGovern/src python -m devgovern --help

# PowerShell
$env:PYTHONPATH = "D:\Source\DevGovern\src"; python -m devgovern --help
```

## Daily "Lazy Mode" Setup

### 1. Initialize any repository

```bash
devgovern init
# Optional: also install an advisory .git/hooks/pre-commit hook (use --strict-hook to block on DENY)
devgovern init --hook
```

`devgovern init` is idempotent and non-destructive. It creates `.govern.json`, `.govern/ledger.json`, and appends marker-fenced protocol blocks to `CLAUDE.md` and `.antigravity/rules.md`.

Then configure at least one test/lint command in `.govern.json` under `verify.commands` (Fail-Closed until configured):

```json
{
  "verify": {
    "commands": [
      { "name": "unit_tests", "cmd": "python -m unittest discover -s tests", "timeout_sec": 300 }
    ]
  }
}
```

> **Tip**: Ensure build/test artifacts such as `__pycache__/` and `*.pyc` are in `.gitignore`, otherwise `verify` will detect workspace mutation during test runs and fail closed (INV-003).

### 2. Register `devgovern mcp` in your AI harness

**Claude Code** (`claude mcp add` or project `.mcp.json`):

```bash
claude mcp add devgovern -- devgovern mcp
```

Or drop `.mcp.json` in the repository root:

```json
{
  "mcpServers": {
    "devgovern": {
      "command": "devgovern",
      "args": ["mcp"]
    }
  }
}
```

**Antigravity** (standard MCP stdio config):

```json
{
  "mcpServers": {
    "devgovern": {
      "command": "python",
      "args": ["-m", "devgovern", "--root", "/path/to/your/repo", "mcp"],
      "env": {
        "PYTHONPATH": "/path/to/DevGovern/src"
      }
    }
  }
}
```

*(If installed via `pip install -e .`, you can use `"command": "devgovern"` and omit `PYTHONPATH`.)*

## Cross-Machine Portability (`provider: "auto"`)

DevGovern probes `review.providers` in `.govern.json` in order and selects the first reachable stateless provider:

1. **Machine 1 — Local HTTP Gateway (`http_openai` / `http_anthropic`)**: Calls a local or remote OpenAI/Anthropic-compatible endpoint (e.g. `http://127.0.0.1:15721/v1`) with zero filesystem write access. API keys are read from `api_key_env` (never stored inline).
2. **Machine 2 — Claude CLI Only (`cli`)**: When the HTTP gateway is unreachable, automatically falls back to `claude -p --no-session-persistence --tools "" --output-format text`, executed in an isolated temp directory with redirected `HOME`/`USERPROFILE`/`XDG_*` and pre/post tamper checks.
3. **Machine 3 — Antigravity / Host-Delegated Subagent (`--packet-only` + `govern_ingest_review`)**: When no direct API or CLI provider is available, generate a clean isolated prompt packet with `devgovern review --packet-only` (or `govern_brief` with `packet_only: true`), run it in a fresh zero-history host subagent, and ingest the resulting JSON via `govern_ingest_review` (MCP) or `devgovern review --ingest-file <file> --diff-hash <hash>` (CLI).

## Core CLI Reference

| Command | Purpose |
| :--- | :--- |
| `devgovern init [--hook \| --strict-hook]` | Idempotently initialize `.govern.json`, `.govern/ledger.json`, `CLAUDE.md`, `.antigravity/rules.md`, and optional pre-commit hook. |
| `devgovern brief "<request>" [--context <file>] [--packet-only]` | Tasteful PM pre-flight challenge (at most 3 high-leverage decisions with recommended defaults and non-goals). |
| `devgovern ledger show` | Inspect current intent, invariants, assumptions, and observations (`--json` supported on all commands). |
| `devgovern ledger set-intent "<summary>" [--non-goal "..."]` | Lock agreed intent and explicit non-goals. |
| `devgovern ledger add-invariant "<rule>" [--scope global]` | Persist a permanent project invariant. |
| `devgovern ledger add-assumption "<stmt>" [--depends-on ASM-001]` | Record an assumption with optional dependency chain. |
| `devgovern ledger refute <ASM-ID> --reason "<why>"` | Refute an assumption and cascade `invalidated` status to all dependents. |
| `devgovern verify [--name <cmd>]` | Run configured deterministic checks and write snapshot-bound evidence under `.govern/evidence/`. |
| `devgovern review [--request "..."] [--provider <name>]` | Run isolated negative-space blind review and write verdict under `.govern/reviews/`. Supports `--packet-only` and `--ingest-file <path> --diff-hash <hash>`. |
| `devgovern can integrate` | Deterministic rule gate (`ALLOW` exit `0` / `DENY` exit `1`) checking fresh verify + blind review bound to current snapshot. |
| `devgovern mcp` | Start the zero-dependency stdio MCP JSON-RPC 2.0 server bound to `--root` (or auto-detected repo root). |
