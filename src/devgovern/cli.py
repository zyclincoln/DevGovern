"""Command-line interface for DevGovern."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from devgovern.config import find_repo_root
from devgovern.gate import evaluate_can_integrate
from devgovern.init_cmd import init_project
from devgovern.ledger import (
    add_assumption,
    add_invariant,
    add_observation,
    load_ledger,
    refute_assumption,
    set_intent,
)
from devgovern.mcp_server import serve_stdio
from devgovern.providers import ProviderError
from devgovern.review import ingest_external_review, run_brief, run_review
from devgovern.verify import run_verify


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _cmd_ledger(args: argparse.Namespace, root: Path) -> int:
    sub = args.ledger_action
    if sub == "show":
        _emit(load_ledger(root), args.json)
        return 0
    if sub == "set-intent":
        res = set_intent(root, args.summary, non_goals=args.non_goal)
        _emit(res, args.json)
        return 0
    if sub == "add-invariant":
        res = add_invariant(root, args.statement, scope=args.scope)
        _emit(res, args.json)
        return 0
    if sub == "add-assumption":
        res = add_assumption(root, args.statement, depends_on=args.depends_on)
        _emit(res, args.json)
        return 0
    if sub == "add-observation":
        res = add_observation(root, args.statement, related_ids=args.related)
        _emit(res, args.json)
        return 0
    if sub == "refute":
        res = refute_assumption(root, args.id, args.reason)
        _emit(res, args.json)
        return 0
    return 2


def _cmd_verify(args: argparse.Namespace, root: Path) -> int:
    bundle = run_verify(root, selected_names=args.name)
    if args.json:
        _emit(bundle, True)
    else:
        if bundle.get("partial_run"):
            status = (
                "PASS (PARTIAL - diagnostic only, not valid for gate)"
                if bundle["passed"]
                else "FAIL (PARTIAL)"
            )
        else:
            status = "PASS" if bundle["passed"] else "FAIL"
        print(f"[verify] {status}  snapshot={bundle['diff_hash'][:12]}")
        if bundle["mutated_during_verify"]:
            print("  ! Workspace mutated during verify (Fail-Closed)")
        if bundle["commands_configured"] == 0:
            print("  ! Zero verify commands configured (Fail-Closed)")
        for r in bundle["results"]:
            mark = "OK" if r["passed"] else f"FAIL(exit={r['exit_code']})"
            print(f"  - {r['name']}: {mark} ({r['duration_sec']}s)")
    return 0 if bundle["passed"] else 1


def _cmd_review(args: argparse.Namespace, root: Path) -> int:
    if args.ingest_file:
        if not args.diff_hash:
            print("[review] ERROR: --ingest-file requires --diff-hash to bind to snapshot.", file=sys.stderr)
            return 2
        raw = Path(args.ingest_file).read_text(encoding="utf-8")
        try:
            rec = ingest_external_review(
                root,
                raw_json_text=raw,
                expected_diff_hash=args.diff_hash,
                provider_label=args.provider or "host_subagent",
                request_text=args.request or "",
            )
        except ValueError as exc:
            print(f"[review] ERROR: {exc}", file=sys.stderr)
            return 2
        _emit(rec, True)
        return 0

    try:
        rec = run_review(
            root,
            request_text=args.request or "",
            preferred_provider=args.provider,
            emit_packet_only=args.packet_only,
        )
    except (ProviderError, ValueError) as exc:
        print(f"[review] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json or args.packet_only:
        _emit(rec, True)
    else:
        rep = rec["report"]
        prov = rec["provider"]
        print(
            f"[review] snapshot={rec['diff_hash'][:12]} "
            f"provider={prov['name']}/{prov['model']}"
        )
        print(f"  summary: {rep.get('summary', '')}")
        print(f"  expected: {len(rep['expected'])}")
        print(f"  unexpected: {len(rep['unexpected'])}")
        for f in rep["unexpected"]:
            print(f"    - [{f['severity']}/{f['category']}] {f['file']}: {f['detail']}")
        print(f"  could_not_verify: {len(rep['could_not_verify'])}")
        for c in rep["could_not_verify"]:
            print(f"    - {c.get('item')}: {c.get('reason')}")
    return 0


def _cmd_brief(args: argparse.Namespace, root: Path) -> int:
    try:
        rec = run_brief(
            root,
            request_text=args.request,
            context_paths=args.context,
            preferred_provider=args.provider,
            emit_packet_only=args.packet_only,
        )
    except (ProviderError, ValueError) as exc:
        print(f"[brief] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json or args.packet_only:
        _emit(rec, True)
    else:
        b = rec["brief"]
        prov = rec["provider"]
        print(f"[brief] provider={prov['name']}/{prov['model']} clear={b['clear_to_proceed']}")
        if b["hidden_assumptions"]:
            print("  Hidden Assumptions:")
            for ha in b["hidden_assumptions"]:
                print(f"    - {ha}")
        if b["conflicts_with_ledger"]:
            print("  Conflicts with Ledger:")
            for c in b["conflicts_with_ledger"]:
                print(f"    ! {c}")
        if b["decisions"]:
            print("  High-Leverage Decisions:")
            for d in b["decisions"]:
                print(f"    [{d.get('id')}] {d.get('question')} (Recommended: {d.get('recommended')})")
                for opt in d.get("options") or []:
                    print(f"      - {opt.get('key')}: {opt.get('label')} — {opt.get('tradeoff')}")
        if b["suggested_non_goals"]:
            print("  Suggested Non-Goals:")
            for ng in b["suggested_non_goals"]:
                print(f"    - {ng}")
    return 0


def _cmd_can(args: argparse.Namespace, root: Path) -> int:
    verdict = evaluate_can_integrate(root)
    if args.json:
        _emit(verdict, True)
    else:
        print(f"[can integrate] {verdict['verdict']}  snapshot={verdict['diff_hash'][:12]}")
        for r in verdict["reasons"]:
            print(f"  - BLOCKED: {r}")
    return 0 if verdict["allowed"] else 1


def _cmd_mcp(args: argparse.Namespace, root: Path) -> int:
    return serve_stdio(root)


def _cmd_init(args: argparse.Namespace, root: Path) -> int:
    install_hook = bool(args.hook or args.strict_hook)
    result = init_project(
        root,
        install_hook=install_hook,
        strict_hook=bool(args.strict_hook),
    )
    if args.json:
        _emit(result, True)
    else:
        print(f"[init] project={result['project']}  root={result['root']}")
        for path_key, status in result["actions"].items():
            print(f"  - {path_key}: {status}")
        for note in result["notes"]:
            print(f"  * NOTE: {note}")
        for warn in result["warnings"]:
            print(f"  ! WARNING: {warn}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="devgovern",
        description="Harness-agnostic development governance kernel.",
    )
    parser.add_argument("--root", type=str, default=None, help="Repository root path")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    # ledger
    p_ledger = sub.add_parser("ledger", help="Manage Intent, Invariants, Assumptions, Observations")
    lsub = p_ledger.add_subparsers(dest="ledger_action", required=True)
    lsub.add_parser("show", help="Show full ledger")

    p_si = lsub.add_parser("set-intent", help="Set current intent and optional non-goals")
    p_si.add_argument("summary", type=str)
    p_si.add_argument("--non-goal", action="append", default=None)

    p_inv = lsub.add_parser("add-invariant", help="Add a permanent invariant")
    p_inv.add_argument("statement", type=str)
    p_inv.add_argument("--scope", type=str, default="global")

    p_asm = lsub.add_parser("add-assumption", help="Add an assumption")
    p_asm.add_argument("statement", type=str)
    p_asm.add_argument("--depends-on", action="append", default=[])

    p_obs = lsub.add_parser("add-observation", help="Add an observation")
    p_obs.add_argument("statement", type=str)
    p_obs.add_argument("--related", action="append", default=[])

    p_ref = lsub.add_parser("refute", help="Refute an assumption and cascade invalidation")
    p_ref.add_argument("id", type=str)
    p_ref.add_argument("--reason", type=str, required=True)

    # verify
    p_ver = sub.add_parser("verify", help="Run deterministic verification & write evidence bundle")
    p_ver.add_argument("--name", action="append", default=None, help="Run only named verify command(s)")

    # review
    p_rev = sub.add_parser("review", help="Run isolated negative-space blind review")
    p_rev.add_argument("--request", type=str, default="", help="Original user request")
    p_rev.add_argument("--provider", type=str, default=None, help="Override configured provider")
    p_rev.add_argument(
        "--packet-only",
        action="store_true",
        help="Emit clean review prompt packet for host-delegated isolated subagent",
    )
    p_rev.add_argument(
        "--ingest-file",
        type=str,
        default=None,
        help="Ingest JSON review output from an isolated host subagent",
    )
    p_rev.add_argument(
        "--diff-hash",
        type=str,
        default=None,
        help="Expected snapshot diff_hash when using --ingest-file (required)",
    )

    # brief
    p_brf = sub.add_parser("brief", help="Run tasteful PM pre-flight blind-spot challenge")
    p_brf.add_argument("request", type=str, help="New requirement to challenge")
    p_brf.add_argument("--context", action="append", default=[], help="Read-only context file path")
    p_brf.add_argument("--provider", type=str, default=None, help="Override configured provider")
    p_brf.add_argument("--packet-only", action="store_true", help="Emit clean PM prompt packet")

    # can
    p_can = sub.add_parser("can", help="Deterministic rule gate")
    csub = p_can.add_subparsers(dest="can_action", required=True)
    csub.add_parser("integrate", help="Check whether current snapshot can be integrated")

    # mcp
    sub.add_parser("mcp", help="Run zero-dependency stdio MCP JSON-RPC 2.0 server")

    # init
    p_init = sub.add_parser("init", help="Idempotently initialize DevGovern in a repository")
    p_init.add_argument(
        "--hook",
        action="store_true",
        help="Install advisory .git/hooks/pre-commit hook",
    )
    p_init.add_argument(
        "--strict-hook",
        action="store_true",
        help="Install strict .git/hooks/pre-commit hook (blocks on DENY unless --no-verify)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = Path(args.root).resolve() if args.root else find_repo_root()

    if args.command == "ledger":
        return _cmd_ledger(args, root)
    if args.command == "verify":
        return _cmd_verify(args, root)
    if args.command == "review":
        return _cmd_review(args, root)
    if args.command == "brief":
        return _cmd_brief(args, root)
    if args.command == "can" and args.can_action == "integrate":
        return _cmd_can(args, root)
    if args.command == "mcp":
        return _cmd_mcp(args, root)
    if args.command == "init":
        return _cmd_init(args, root)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
