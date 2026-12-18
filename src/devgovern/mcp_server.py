"""Zero-dependency MCP stdio JSON-RPC 2.0 Server for DevGovern.

Exposes 6 governance tools bound to a single repository root fixed at startup:
- govern_brief
- govern_lock_intent
- govern_check
- govern_remember
- govern_refute
- govern_ingest_review

Never writes logs to stdout (JSON-RPC 2.0 frames only); diagnostics go to stderr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from devgovern import __version__
from devgovern.gate import evaluate_can_integrate
from devgovern.ledger import (
    add_assumption,
    add_invariant,
    add_observation,
    refute_assumption,
    set_intent,
)
from devgovern.review import ingest_external_review, run_brief, run_review
from devgovern.verify import run_verify

PROTOCOL_VERSION = "2024-11-05"

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

TOOLS: list[dict[str, Any]] = [
    {
        "name": "govern_brief",
        "description": (
            "Run tasteful PM pre-flight blind-spot challenge before coding. "
            "Returns at most 3 high-leverage decisions with recommended defaults, "
            "hidden assumptions, ledger conflicts, and suggested non-goals."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "The user requirement or task to challenge before coding.",
                },
                "context_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional repo-relative read-only context file paths.",
                },
                "provider": {
                    "type": "string",
                    "description": "Optional provider name override from .govern.json.",
                },
                "packet_only": {
                    "type": "boolean",
                    "description": "If true, emit the clean PM prompt packet without calling an LLM.",
                    "default": False,
                },
            },
            "required": ["request"],
            "additionalProperties": False,
        },
    },
    {
        "name": "govern_lock_intent",
        "description": (
            "Lock the agreed current intent summary and explicit non-goals into "
            ".govern/ledger.json."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Concise summary of the locked intent and decisions.",
                },
                "non_goals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of explicit non-goals out of scope for this iteration.",
                },
            },
            "required": ["summary"],
            "additionalProperties": False,
        },
    },
    {
        "name": "govern_check",
        "description": (
            "Run deterministic verification, isolated negative-space blind review, "
            "and deterministic integration gate (can integrate) in one call. "
            "If verify fails, skips blind review to save time/cost and returns DENY."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "Optional original user request for blind review context.",
                },
                "run_verify": {
                    "type": "boolean",
                    "description": "Whether to run configured deterministic verify commands first.",
                    "default": True,
                },
                "run_review": {
                    "type": "boolean",
                    "description": "Whether to run isolated blind review (skipped if verify fails).",
                    "default": True,
                },
                "provider": {
                    "type": "string",
                    "description": "Optional provider name override for blind review.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "govern_remember",
        "description": (
            "Record a durable invariant, assumption, or observation in .govern/ledger.json."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "statement": {
                    "type": "string",
                    "description": "The rule, assumption, or observation statement to record.",
                },
                "kind": {
                    "type": "string",
                    "enum": ["invariant", "assumption", "observation"],
                    "description": "Ledger entry kind.",
                    "default": "invariant",
                },
                "scope": {
                    "type": "string",
                    "description": "Scope for an invariant (default: 'global').",
                    "default": "global",
                },
                "depends_on": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Assumption IDs this assumption depends on (kind='assumption').",
                },
                "related_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Related ledger IDs for an observation (kind='observation').",
                },
            },
            "required": ["statement"],
            "additionalProperties": False,
        },
    },
    {
        "name": "govern_refute",
        "description": (
            "Refute an assumption in .govern/ledger.json and transitively invalidate "
            "all dependent assumptions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Assumption ID to refute (e.g. 'ASM-001').",
                },
                "reason": {
                    "type": "string",
                    "description": "Concrete reason or evidence disproving the assumption.",
                },
            },
            "required": ["id", "reason"],
            "additionalProperties": False,
        },
    },
    {
        "name": "govern_ingest_review",
        "description": (
            "Ingest and persist a blind review JSON report produced by an isolated "
            "host subagent (e.g. Antigravity), verifying snapshot diff_hash binding."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "review_json": {
                    "type": "string",
                    "description": "Raw JSON string of the blind review report.",
                },
                "expected_diff_hash": {
                    "type": "string",
                    "description": "Expected workspace snapshot diff_hash from the review packet.",
                },
                "provider_label": {
                    "type": "string",
                    "description": "Label identifying the external reviewer (default: 'host_subagent').",
                    "default": "host_subagent",
                },
                "request": {
                    "type": "string",
                    "description": "Optional original user request associated with this review.",
                },
            },
            "required": ["review_json", "expected_diff_hash"],
            "additionalProperties": False,
        },
    },
]

_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {t["name"]: t["inputSchema"] for t in TOOLS}
_TOOL_NAMES = frozenset(_TOOL_SCHEMAS.keys())


def _rpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _tool_response(payload: Any, is_error: bool = False) -> dict[str, Any]:
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False),
            }
        ],
        "isError": is_error,
    }


def _validate_tool_args(name: str, args: dict[str, Any]) -> None:
    schema = _TOOL_SCHEMAS[name]
    allowed = set(schema.get("properties", {}).keys())
    unknown = sorted(k for k in args.keys() if k not in allowed)
    if unknown:
        raise ValueError(
            f"Unknown argument(s) for '{name}': {', '.join(unknown)}."
        )
    null_keys = sorted(k for k, v in args.items() if v is None)
    if null_keys:
        raise ValueError(
            f"Null value not allowed for argument(s) in '{name}': {', '.join(null_keys)}."
        )


def _require_nonempty_str(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Argument '{key}' must be a non-empty string.")
    return val.strip()


def _optional_str(args: dict[str, Any], key: str, default: str | None = None) -> str | None:
    if key not in args:
        return default
    val = args[key]
    if not isinstance(val, str):
        raise ValueError(f"Argument '{key}' must be a string.")
    return val


def _optional_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    if key not in args:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise ValueError(f"Argument '{key}' must be a boolean.")
    return val


def _optional_str_list(args: dict[str, Any], key: str) -> list[str] | None:
    if key not in args:
        return None
    val = args[key]
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"Argument '{key}' must be a list of strings.")
    return list(val)


def _summarize_verify(bundle: dict[str, Any]) -> dict[str, Any]:
    summarized_results = []
    for r in bundle.get("results") or []:
        entry: dict[str, Any] = {
            "name": r.get("name"),
            "exit_code": r.get("exit_code"),
            "passed": r.get("passed"),
            "duration_sec": r.get("duration_sec"),
        }
        if not r.get("passed"):
            stderr = r.get("stderr") or ""
            stdout = r.get("stdout") or ""
            if stderr:
                entry["stderr_tail"] = stderr[-1500:]
            if stdout:
                entry["stdout_tail"] = stdout[-1500:]
        summarized_results.append(entry)
    return {
        "passed": bool(bundle.get("passed")),
        "diff_hash": bundle.get("diff_hash"),
        "bundle_sha256": bundle.get("bundle_sha256"),
        "commands_configured": bundle.get("commands_configured", 0),
        "mutated_during_verify": bool(bundle.get("mutated_during_verify", False)),
        "results": summarized_results,
    }


def _summarize_review(record: dict[str, Any]) -> dict[str, Any]:
    report = record.get("report") or {}
    return {
        "skipped": False,
        "diff_hash": record.get("diff_hash"),
        "evidence_bundle_sha256": record.get("evidence_bundle_sha256"),
        "provider": record.get("provider"),
        "coverage": record.get("coverage"),
        "summary": report.get("summary", ""),
        "expected": report.get("expected") or [],
        "unexpected": report.get("unexpected") or [],
        "could_not_verify": report.get("could_not_verify") or [],
    }


def _dispatch_tool(root: Path, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    _validate_tool_args(name, arguments)

    if name == "govern_brief":
        request_text = _require_nonempty_str(arguments, "request")
        context_paths = _optional_str_list(arguments, "context_paths")
        provider = _optional_str(arguments, "provider")
        packet_only = _optional_bool(arguments, "packet_only", default=False)
        return run_brief(
            root,
            request_text=request_text,
            context_paths=context_paths,
            preferred_provider=provider,
            emit_packet_only=packet_only,
        )

    if name == "govern_lock_intent":
        summary = _require_nonempty_str(arguments, "summary")
        non_goals = _optional_str_list(arguments, "non_goals")
        return set_intent(root, summary=summary, non_goals=non_goals)

    if name == "govern_check":
        request_text = _optional_str(arguments, "request", default="") or ""
        do_verify = _optional_bool(arguments, "run_verify", default=True)
        do_review = _optional_bool(arguments, "run_review", default=True)
        provider = _optional_str(arguments, "provider")

        verify_summary: dict[str, Any] | None = None
        verify_passed = True
        if do_verify:
            verify_bundle = run_verify(root)
            verify_passed = bool(verify_bundle.get("passed"))
            verify_summary = _summarize_verify(verify_bundle)

        review_summary: dict[str, Any] | None = None
        if do_review:
            if do_verify and not verify_passed:
                review_summary = {
                    "skipped": True,
                    "reason": "Skipped blind review because deterministic verify failed.",
                }
            else:
                review_record = run_review(
                    root,
                    request_text=request_text,
                    preferred_provider=provider,
                )
                review_summary = _summarize_review(review_record)

        gate = evaluate_can_integrate(root)
        return {
            "verdict": gate["verdict"],
            "allowed": gate["allowed"],
            "diff_hash": gate["diff_hash"],
            "reasons": gate["reasons"],
            "checks": gate["checks"],
            "verify": verify_summary,
            "review": review_summary,
        }

    if name == "govern_remember":
        statement = _require_nonempty_str(arguments, "statement")
        if "kind" in arguments:
            raw_kind = _optional_str(arguments, "kind")
            if raw_kind is None or not raw_kind.strip():
                raise ValueError("Invalid argument 'kind': expected one of 'invariant', 'assumption', 'observation'.")
            kind = raw_kind.strip()
        else:
            kind = "invariant"
        if kind == "invariant":
            scope = _optional_str(arguments, "scope", default="global") or "global"
            entry = add_invariant(root, statement=statement, scope=scope)
        elif kind == "assumption":
            depends_on = _optional_str_list(arguments, "depends_on")
            entry = add_assumption(root, statement=statement, depends_on=depends_on)
        elif kind == "observation":
            related_ids = _optional_str_list(arguments, "related_ids")
            entry = add_observation(root, statement=statement, related_ids=related_ids)
        else:
            raise ValueError(
                f"Invalid kind '{kind}': must be one of 'invariant', 'assumption', 'observation'."
            )
        return {"kind": kind, "entry": entry}

    if name == "govern_refute":
        assumption_id = _require_nonempty_str(arguments, "id")
        reason = _require_nonempty_str(arguments, "reason")
        return refute_assumption(root, assumption_id=assumption_id, reason=reason)

    if name == "govern_ingest_review":
        review_json = _require_nonempty_str(arguments, "review_json")
        expected_diff_hash = _require_nonempty_str(arguments, "expected_diff_hash")
        provider_label = _optional_str(arguments, "provider_label", default="host_subagent")
        if not provider_label or not provider_label.strip():
            raise ValueError("Argument 'provider_label' must be a non-empty string.")
        request_text = _optional_str(arguments, "request", default="") or ""
        return ingest_external_review(
            root,
            raw_json_text=review_json,
            expected_diff_hash=expected_diff_hash,
            provider_label=provider_label.strip(),
            request_text=request_text,
        )

    raise KeyError(f"Unknown tool: {name}")


def handle_request(root: Path, msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request/notification dict bound to `root`.

    Returns a JSON-RPC 2.0 response dict for requests, or None for notifications.
    """
    if not isinstance(msg, dict):
        return _rpc_error(None, JSONRPC_INVALID_REQUEST, "Invalid Request: expected JSON object.")

    is_notification = "id" not in msg
    req_id = msg.get("id")

    if msg.get("jsonrpc") != "2.0":
        if is_notification:
            return None
        return _rpc_error(req_id, JSONRPC_INVALID_REQUEST, "Invalid Request: 'jsonrpc' must be '2.0'.")

    method = msg.get("method")
    if not isinstance(method, str) or not method:
        if is_notification:
            return None
        return _rpc_error(req_id, JSONRPC_INVALID_REQUEST, "Invalid Request: missing string 'method'.")

    params = msg.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        if is_notification:
            return None
        return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, "Invalid params: expected JSON object.")

    # Notifications (no id, or explicit notification methods) produce no response
    if is_notification or method == "notifications/initialized" or method.startswith("notifications/"):
        return None

    if method == "initialize":
        return _rpc_result(
            req_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "devgovern",
                    "version": __version__,
                },
            },
        )

    if method == "ping":
        return _rpc_result(req_id, {})

    if method == "tools/list":
        return _rpc_result(req_id, {"tools": TOOLS})

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, "Missing or invalid tool 'name'.")
        if tool_name not in _TOOL_NAMES:
            return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, f"Unknown tool: {tool_name}")

        if "arguments" not in params:
            tool_args: dict[str, Any] = {}
        elif isinstance(params["arguments"], dict):
            tool_args = params["arguments"]
        else:
            return _rpc_error(req_id, JSONRPC_INVALID_PARAMS, "Tool 'arguments' must be an object.")

        try:
            result = _dispatch_tool(root, tool_name, tool_args)
        except Exception as exc:
            return _rpc_result(req_id, _tool_response({"error": str(exc)}, is_error=True))
        return _rpc_result(req_id, _tool_response(result, is_error=False))

    return _rpc_error(req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")


def serve_stdio(
    root: Path,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run line-delimited JSON-RPC 2.0 MCP server over stdio bound to `root`."""
    resolved_root = root.resolve()
    if stdin is None and hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if stdout is None and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"[devgovern mcp] JSON parse error: {exc}", file=err_stream)
            resp = _rpc_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}")
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()
            continue

        try:
            resp = handle_request(resolved_root, msg)
        except Exception as exc:  # pragma: no cover - defensive fallback
            print(f"[devgovern mcp] Internal error: {exc}", file=err_stream)
            req_id = msg.get("id") if isinstance(msg, dict) else None
            resp = _rpc_error(req_id, JSONRPC_INTERNAL_ERROR, f"Internal error: {exc}")

        if resp is not None:
            out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out_stream.flush()

    return 0
