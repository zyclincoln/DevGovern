"""Deterministic integration gate (`can integrate`).

Pure rule-based verdict with zero LLM calls:
Checks that the current workspace snapshot hash has:
1. Fresh, integrity-checked, full-suite passing `verify` evidence (if policy.require_verify).
2. Fresh, integrity-checked `review` report (if policy.require_review) with zero
   blocking `unexpected` findings (and optionally zero `could_not_verify`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from devgovern.config import load_config
from devgovern.review import load_verified_review
from devgovern.snapshot import SnapshotError, compute_snapshot
from devgovern.verify import load_verified_evidence


_VALID_SEVERITIES = frozenset({"blocker", "high", "medium", "low"})


def _parse_policy(cfg: dict[str, Any]) -> tuple[dict[str, Any] | None, list[str]]:
    """Strictly validate policy types. Returns (parsed_policy, errors)."""
    if "policy" not in cfg:
        raw_policy: Any = {}
    else:
        raw_policy = cfg["policy"]
    if not isinstance(raw_policy, dict):
        return None, ["Invalid policy configuration: 'policy' must be a mapping/object (Fail-Closed)."]

    errors: list[str] = []
    bool_defaults = {
        "require_verify": True,
        "require_review": True,
        "block_on_could_not_verify": False,
    }
    parsed_bools: dict[str, bool] = {}
    for key, default in bool_defaults.items():
        if key in raw_policy:
            val = raw_policy[key]
            if not isinstance(val, bool):
                errors.append(
                    f"Invalid policy.{key}: expected boolean, got {type(val).__name__} ({val!r}) (Fail-Closed)."
                )
            else:
                parsed_bools[key] = val
        else:
            parsed_bools[key] = default

    if "block_on_unexpected_severity" in raw_policy:
        raw_sev = raw_policy["block_on_unexpected_severity"]
        if not isinstance(raw_sev, list):
            errors.append(
                "Invalid policy.block_on_unexpected_severity: expected list of severities "
                f"(blocker|high|medium|low), got {type(raw_sev).__name__} ({raw_sev!r}) (Fail-Closed)."
            )
            block_severities: set[str] = set()
        else:
            block_severities = set()
            for idx, item in enumerate(raw_sev):
                if not isinstance(item, str) or item.lower().strip() not in _VALID_SEVERITIES:
                    errors.append(
                        f"Invalid policy.block_on_unexpected_severity[{idx}]: "
                        f"expected one of {sorted(_VALID_SEVERITIES)}, got {item!r} (Fail-Closed)."
                    )
                else:
                    block_severities.add(item.lower().strip())
    else:
        block_severities = {"blocker", "high"}

    if errors:
        return None, errors

    return {
        "require_verify": parsed_bools["require_verify"],
        "require_review": parsed_bools["require_review"],
        "block_on_could_not_verify": parsed_bools["block_on_could_not_verify"],
        "block_severities": block_severities,
    }, []


def _extract_command_spec_pairs(specs: Any) -> list[tuple[str, str]] | None:
    if not isinstance(specs, list):
        return None
    pairs: list[tuple[str, str]] = []
    for item in specs:
        if not isinstance(item, dict):
            return None
        name = item.get("name")
        cmd = item.get("cmd")
        if not isinstance(name, str) or not isinstance(cmd, str):
            return None
        pairs.append((name, cmd.strip()))
    return pairs


def evaluate_can_integrate(root: Path) -> dict[str, Any]:
    try:
        cfg = load_config(root)
    except Exception as exc:
        return {
            "allowed": False,
            "verdict": "DENY",
            "diff_hash": "",
            "snapshot": {},
            "checks": {"config": {"ok": False, "detail": str(exc)}},
            "reasons": [f"Config load failed (Fail-Closed): {exc}"],
        }
    parsed_policy, policy_errors = _parse_policy(cfg)
    if policy_errors or parsed_policy is None:
        return {
            "allowed": False,
            "verdict": "DENY",
            "diff_hash": "",
            "snapshot": {},
            "checks": {"policy": {"ok": False, "detail": "; ".join(policy_errors)}},
            "reasons": policy_errors,
        }

    require_verify = parsed_policy["require_verify"]
    require_review = parsed_policy["require_review"]
    block_severities = parsed_policy["block_severities"]
    block_cnv = parsed_policy["block_on_could_not_verify"]

    try:
        snap = compute_snapshot(root, include_diff_text=False)
    except SnapshotError as exc:
        return {
            "allowed": False,
            "verdict": "DENY",
            "diff_hash": "",
            "snapshot": {},
            "checks": {"snapshot": {"ok": False, "detail": str(exc)}},
            "reasons": [f"Snapshot failed (Fail-Closed): {exc}"],
        }
    reasons: list[str] = []
    checks: dict[str, Any] = {}
    evidence: dict[str, Any] | None = None

    if require_verify:
        evidence, err = load_verified_evidence(root, snap.diff_hash)
        configured_cmds = cfg.get("verify", {}).get("commands") or []
        expected_cmds = [str(c.get("name") or "unnamed") for c in configured_cmds]
        expected_spec_pairs = sorted(
            (str(c.get("name") or "unnamed"), str(c.get("cmd") or "").strip())
            for c in configured_cmds
        )
        executed_spec_pairs = (
            _extract_command_spec_pairs(evidence.get("executed_command_specs"))
            if evidence
            else None
        )
        if err:
            reasons.append(err)
            checks["verify"] = {"ok": False, "detail": err}
        elif not evidence or not evidence.get("passed"):
            reasons.append(
                f"Verify failed for snapshot {snap.diff_hash[:12]} "
                f"(commands_configured={evidence.get('commands_configured') if evidence else 0}, "
                f"mutated={evidence.get('mutated_during_verify') if evidence else False})."
            )
            checks["verify"] = {"ok": False, "detail": "verify did not pass"}
        elif (
            evidence.get("partial_run")
            or set(evidence.get("executed_commands") or []) != set(expected_cmds)
            or executed_spec_pairs is None
            or sorted(executed_spec_pairs) != expected_spec_pairs
        ):
            reasons.append(
                f"Verify evidence for snapshot {snap.diff_hash[:12]} does not cover all configured command definitions."
            )
            checks["verify"] = {"ok": False, "detail": "incomplete or mismatched command coverage"}
        else:
            checks["verify"] = {
                "ok": True,
                "commands": evidence.get("commands_configured", 0),
                "timestamp": evidence.get("timestamp"),
            }
    else:
        checks["verify"] = {"ok": True, "skipped": True}

    if require_review:
        review_rec, err = load_verified_review(root, snap.diff_hash)
        if err:
            reasons.append(err)
            checks["review"] = {"ok": False, "detail": err}
        else:
            report = (review_rec or {}).get("report") or {}
            coverage = (review_rec or {}).get("coverage") or {}
            diff_truncated = bool(coverage.get("diff_truncated", False))
            unexpected = report.get("unexpected") or []
            blocking_findings = [
                f
                for f in unexpected
                if str(f.get("severity", "")).lower() in block_severities
            ]
            cnv = report.get("could_not_verify") or []

            evidence_mismatch = False
            if require_verify and evidence is not None:
                if (review_rec or {}).get("evidence_bundle_sha256") != evidence.get("bundle_sha256"):
                    evidence_mismatch = True
                    reasons.append(
                        "Blind review was not performed against the current verify evidence bundle; "
                        "re-run `devgovern review`."
                    )

            if diff_truncated:
                trunc_files = coverage.get("truncated_files") or []
                detail_suffix = (
                    f" (truncated files: {', '.join(str(x) for x in trunc_files)})"
                    if trunc_files
                    else ""
                )
                reasons.append(
                    f"Review diff was truncated for snapshot {snap.diff_hash[:12]}; "
                    f"incomplete review cannot authorize full-snapshot integration (Fail-Closed){detail_suffix}."
                )
            if blocking_findings:
                for f in blocking_findings:
                    reasons.append(
                        f"Blocking review finding [{f.get('severity')}/{f.get('category')}] "
                        f"{f.get('file')}: {f.get('detail')}"
                    )
            if block_cnv and cnv:
                reasons.append(
                    f"Policy blocks on could_not_verify ({len(cnv)} item(s) unverified)."
                )

            checks["review"] = {
                "ok": (
                    not evidence_mismatch
                    and not diff_truncated
                    and len(blocking_findings) == 0
                    and (not block_cnv or len(cnv) == 0)
                ),
                "provider": (review_rec or {}).get("provider"),
                "evidence_matched": not evidence_mismatch,
                "diff_truncated": diff_truncated,
                "blocking_findings": len(blocking_findings),
                "total_unexpected": len(unexpected),
                "could_not_verify": len(cnv),
                "timestamp": (review_rec or {}).get("timestamp"),
            }
    else:
        checks["review"] = {"ok": True, "skipped": True}

    allowed = len(reasons) == 0
    return {
        "allowed": allowed,
        "verdict": "ALLOW" if allowed else "DENY",
        "diff_hash": snap.diff_hash,
        "snapshot": snap.to_meta(),
        "checks": checks,
        "reasons": reasons,
    }
