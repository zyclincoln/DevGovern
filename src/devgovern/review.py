"""Isolated Negative-Space Blind Review & Tasteful PM Pre-Flight (brief).

Guarantees INV-004:
- Never reads implementer chat history.
- Only feeds explicit inputs: original request + ledger + git diff + verify evidence.
- Zero write permissions to repository source files.
- Strict structured JSON output; unparseable output fails closed.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from devgovern.config import govern_dir, load_config, load_structured, save_structured, utc_now
from devgovern.ledger import load_ledger
from devgovern.providers import ProviderError, call_stateless_llm
from devgovern.snapshot import compute_snapshot
from devgovern.verify import load_verified_evidence

MAX_DIFF_CHARS = 250_000

REVIEW_SYSTEM_PROMPT = """You are an independent, adversarial Negative-Space Code Reviewer.
You have ZERO access to the implementer's chat history and ZERO write permissions.
Your job is NOT to praise code. Your job is to detect:
1. Unrequested semantic changes (silently altered defaults, swallowed exit codes/errors, unrequested disk/network writes, scope creep).
2. Violations of project Invariants or active Assumptions in the Ledger.
3. Gaps between what the diff changed and what the Verify Evidence actually tested.

You MUST respond with ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:
{
  "diff_hash": "<echo the exact SNAPSHOT DIFF_HASH from the prompt>",
  "evidence_bundle_sha256": "<exact bundle_sha256 from VERIFY EVIDENCE, or null>",
  "summary": "one-sentence verdict summary",
  "expected": [
    {"item": "short description of an authorized change matching request/ledger", "file": "path or general"}
  ],
  "unexpected": [
    {
      "severity": "blocker | high | medium | low",
      "category": "unauthorized_change | invariant_violation | swallowed_error | default_mutation | unrequested_io | scope_creep | bug",
      "file": "relative/path.py",
      "detail": "concrete defect and why it violates request/invariants"
    }
  ],
  "could_not_verify": [
    {"item": "what could not be verified from diff + evidence alone", "reason": "why"}
  ]
}

Rules:
- Echo the exact `SNAPSHOT DIFF_HASH` from the prompt in `diff_hash`.
- Echo the exact `evidence_bundle_sha256` from `VERIFY EVIDENCE` (`bundle_sha256`) in `evidence_bundle_sha256`, or `null` if no verify evidence bundle is present.
- Be high-signal and low-noise. Do NOT invent nitpicks to look thorough.
- Distinguish real, concrete engineering defects (bugs, swallowed errors, silently mutated defaults, unrequested I/O, actual violations of stated Invariants) from speculative threat-modeling or hypothetical user misconfiguration.
- Do NOT escalate speculative edge cases (e.g. 'what if a user manually commits a chat log into git' or 'what if an external host violates its own isolation') to `blocker` or `high`. If something cannot be proven from the diff+evidence alone, put it in `could_not_verify`, NOT in `unexpected`.
- If all stated requirements and Invariants are reasonably satisfied with passing verify evidence and no concrete bugs or unauthorized changes exist, `unexpected` MUST be empty (or contain only `low`/`medium` suggestions).
- If a change is authorized by the request and ledger and backed by passing evidence, put it in `expected` and leave `unexpected` empty.
- Only use `blocker` or `high` for real defects, invariant violations, or unauthorized behavioral changes.
"""

BRIEF_SYSTEM_PROMPT = """You are a tasteful, high-leverage Product Manager & Architecture Challenger.
You run in a clean, stateless context before coding starts so you are NOT biased by the main conversation.
Your job is to spot blind spots in the user's request BEFORE a single line of code is written.

Taste rules (strictly enforced):
1. Extreme restraint: Output AT MOST 3 high-leverage decisions (`decisions` array length <= 3). If the request is already crystal clear, return an empty `decisions` array and set `clear_to_proceed: true`. NEVER ask trivial questions just to look thorough.
2. Lead with judgment: Every decision MUST include a `recommended` default option and concrete trade-offs (`options`), so the user can decide in 10 seconds ("1A, 2B").
3. Protect scope: Explicitly suggest `suggested_non_goals` (things that should NOT be touched in this iteration).
4. Grounded in reality: Flag any conflict with existing project `invariants` or `assumptions`.

You MUST respond with ONLY a single valid JSON object (no markdown fences, no commentary) matching this exact schema:
{
  "clear_to_proceed": true,
  "hidden_assumptions": ["implicit assumption required for this request to work"],
  "conflicts_with_ledger": ["conflict with existing invariant/assumption, if any"],
  "suggested_non_goals": ["thing explicitly out of scope for now"],
  "decisions": [
    {
      "id": "D1",
      "topic": "short topic name",
      "question": "sharp, concise question",
      "recommended": "A",
      "options": [
        {"key": "A", "label": "short label", "tradeoff": "concrete upside/downside"},
        {"key": "B", "label": "short label", "tradeoff": "concrete upside/downside"}
      ]
    }
  ]
}
"""


def reviews_dir(root: Path) -> Path:
    return govern_dir(root) / "reviews"


def briefs_dir(root: Path) -> Path:
    return govern_dir(root) / "briefs"


def review_path_for(root: Path, diff_hash: str) -> Path:
    return reviews_dir(root) / f"{diff_hash}.json"


def _compute_sig(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _hash_govern_runtime(root: Path) -> str:
    """Hash all files under .govern/{evidence,reviews,briefs}/ to detect provider tampering (INV-004)."""
    hasher = hashlib.sha256()
    gdir = govern_dir(root)
    for subdir_name in ("evidence", "reviews", "briefs"):
        subdir = gdir / subdir_name
        hasher.update(f"DIR:{subdir_name}\0".encode("utf-8"))
        if not subdir.exists() or not subdir.is_dir():
            continue
        entries: list[tuple[str, Path]] = []
        for p in subdir.rglob("*"):
            if p.is_file() or p.is_symlink():
                rel = p.relative_to(gdir).as_posix()
                entries.append((rel, p))
        entries.sort(key=lambda x: x[0])
        for rel, p in entries:
            hasher.update(f"FILE:{rel}\0".encode("utf-8"))
            if p.is_symlink():
                hasher.update(b"SYMLINK:")
                hasher.update(str(p.readlink()).encode("utf-8", errors="surrogateescape"))
            else:
                data = p.read_bytes()
                hasher.update(hashlib.sha256(data).hexdigest().encode("ascii"))
                hasher.update(f":{len(data)}".encode("ascii"))
            hasher.update(b"\n")
    return hasher.hexdigest()


_FENCED_JSON_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```$", re.IGNORECASE)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM output, accepting only pure JSON or a single fenced block."""
    text = raw_text.strip()
    if not text:
        raise ValueError("LLM response was empty; expected a JSON object.")

    m = _FENCED_JSON_RE.match(text)
    if m is not None:
        text = m.group(1).strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "LLM response must be a pure JSON object or a single fenced ```json ... ``` block."
        ) from exc

    if not isinstance(obj, dict):
        raise ValueError("LLM response JSON must be an object.")
    return obj


def _validate_review_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    summary = parsed.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Review JSON missing required non-empty string field: 'summary'.")
    for key in ("expected", "unexpected", "could_not_verify"):
        if key not in parsed or not isinstance(parsed[key], list):
            raise ValueError(f"Review JSON missing required list field: '{key}'")
    for idx, entry in enumerate(parsed["expected"]):
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed expected entry at index {idx}: expected object.")
        ev_item = entry.get("item")
        if not isinstance(ev_item, str) or not ev_item.strip():
            raise ValueError(
                f"Malformed expected entry at index {idx}: missing non-empty string 'item'."
            )
    for idx, entry in enumerate(parsed["could_not_verify"]):
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed could_not_verify entry at index {idx}: expected object.")
        cnv_item = entry.get("item")
        if not isinstance(cnv_item, str) or not cnv_item.strip():
            raise ValueError(
                f"Malformed could_not_verify entry at index {idx}: missing non-empty string 'item'."
            )
        cnv_reason = entry.get("reason")
        if not isinstance(cnv_reason, str) or not cnv_reason.strip():
            raise ValueError(
                f"Malformed could_not_verify entry at index {idx}: missing non-empty string 'reason'."
            )
    normalized_unexpected = []
    for idx, item in enumerate(parsed["unexpected"]):
        if not isinstance(item, dict):
            raise ValueError(f"Malformed unexpected finding at index {idx}: expected object.")
        raw_sev = item.get("severity")
        if not isinstance(raw_sev, str) or raw_sev.lower().strip() not in (
            "blocker",
            "high",
            "medium",
            "low",
        ):
            raise ValueError(
                f"Malformed unexpected finding at index {idx}: invalid or missing severity '{raw_sev}'."
            )
        sev = raw_sev.lower().strip()
        for field in ("category", "file", "detail"):
            fval = item.get(field)
            if not isinstance(fval, str) or not fval.strip():
                raise ValueError(
                    f"Malformed unexpected finding at index {idx}: missing non-empty string '{field}'."
                )
        normalized_unexpected.append(
            {
                "severity": sev,
                "category": item["category"].strip(),
                "file": item["file"].strip(),
                "detail": item["detail"].strip(),
            }
        )
    return {
        "summary": summary.strip(),
        "expected": parsed["expected"],
        "unexpected": normalized_unexpected,
        "could_not_verify": parsed["could_not_verify"],
    }


def _validate_brief_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    if "decisions" not in parsed or not isinstance(parsed["decisions"], list):
        raise ValueError("Brief JSON missing required list field: 'decisions'.")
    raw_clear = parsed.get("clear_to_proceed")
    if not isinstance(raw_clear, bool):
        raise ValueError("Brief JSON missing required boolean field: 'clear_to_proceed'.")
    validated_lists: dict[str, list[str]] = {}
    for field in ("hidden_assumptions", "conflicts_with_ledger", "suggested_non_goals"):
        if field not in parsed:
            validated_lists[field] = []
        else:
            val = parsed[field]
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(
                    f"Brief JSON field '{field}' must be a list of strings."
                )
            validated_lists[field] = list(val)
    decisions = parsed["decisions"][:3]
    for idx, dec in enumerate(decisions):
        if not isinstance(dec, dict):
            raise ValueError(f"Brief decision at index {idx} must be an object.")
        question = dec.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Brief decision at index {idx} missing non-empty 'question'.")
        recommended = dec.get("recommended")
        if not isinstance(recommended, str) or not recommended.strip():
            raise ValueError(f"Brief decision at index {idx} missing non-empty 'recommended'.")
        options = dec.get("options")
        if not isinstance(options, list) or len(options) == 0:
            raise ValueError(f"Brief decision at index {idx} must have a non-empty 'options' list.")
        option_keys: set[str] = set()
        for opt_idx, opt in enumerate(options):
            if not isinstance(opt, dict):
                raise ValueError(
                    f"Brief decision at index {idx} option at index {opt_idx} must be an object."
                )
            for field in ("key", "label", "tradeoff"):
                val = opt.get(field)
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(
                        f"Brief decision at index {idx} option at index {opt_idx} "
                        f"missing non-empty '{field}'."
                    )
            option_keys.add(opt["key"].strip())
        if recommended.strip() not in option_keys:
            raise ValueError(
                f"Brief decision at index {idx} 'recommended' ({recommended!r}) "
                f"does not match any option key ({sorted(option_keys)})."
            )
    return {
        "clear_to_proceed": raw_clear,
        "hidden_assumptions": validated_lists["hidden_assumptions"],
        "conflicts_with_ledger": validated_lists["conflicts_with_ledger"],
        "suggested_non_goals": validated_lists["suggested_non_goals"],
        "decisions": decisions,
    }


def build_review_prompt(
    request_text: str,
    ledger: dict[str, Any],
    diff_text: str,
    evidence: dict[str, Any] | None,
    evidence_error: str | None = None,
    diff_hash: str = "",
) -> str:
    clipped_diff = diff_text
    if len(clipped_diff) > MAX_DIFF_CHARS:
        clipped_diff = clipped_diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"

    evidence_summary: Any
    if evidence is None:
        if evidence_error:
            err_lower = evidence_error.lower()
            if "tampered" in err_lower or "integrity" in err_lower:
                status = "TAMPERED"
            elif "corrupted" in err_lower or "invalid" in err_lower or "mismatch" in err_lower:
                status = "CORRUPTED"
            elif "missing" in err_lower:
                status = "MISSING"
            else:
                status = "ERROR"
            evidence_summary = {
                "status": status,
                "reason": evidence_error,
            }
        else:
            evidence_summary = {
                "status": "MISSING",
                "reason": "NONE (verify has NOT been run for this snapshot)",
            }
    else:
        evidence_summary = {
            "diff_hash": evidence.get("diff_hash"),
            "mutated_during_verify": evidence.get("mutated_during_verify"),
            "partial_run": evidence.get("partial_run", False),
            "bundle_sha256": evidence.get("bundle_sha256"),
            "passed": evidence.get("passed"),
            "commands_configured": evidence.get("commands_configured"),
            "results": [
                {
                    "name": r.get("name"),
                    "cmd": r.get("cmd"),
                    "exit_code": r.get("exit_code"),
                    "passed": r.get("passed"),
                    "stderr_tail": (r.get("stderr") or "")[-1000:],
                    "stdout_tail": (r.get("stdout") or "")[-1000:],
                }
                for r in (evidence.get("results") or [])
            ],
        }

    evidence_bundle_sha256 = evidence.get("bundle_sha256") if evidence else None
    hash_section = f"## SNAPSHOT DIFF_HASH\n{diff_hash}\n\n" if diff_hash else ""
    evidence_sha_section = (
        "## EVIDENCE BUNDLE SHA256\n"
        f"{evidence_bundle_sha256 if evidence_bundle_sha256 is not None else 'null'}\n\n"
    )
    return (
        f"{hash_section}"
        f"{evidence_sha_section}"
        "## ORIGINAL REQUEST\n"
        f"{request_text.strip() or '(no explicit request provided; use ledger.intent)'}\n\n"
        "## LEDGER (Intent, Invariants, Assumptions)\n"
        f"{json.dumps(ledger, indent=2, ensure_ascii=False)}\n\n"
        "## VERIFY EVIDENCE\n"
        f"{json.dumps(evidence_summary, indent=2, ensure_ascii=False)}\n\n"
        "## GIT DIFF (Candidate Snapshot)\n"
        f"{clipped_diff or '(empty diff)'}\n"
    )


def build_brief_prompt(
    request_text: str,
    ledger: dict[str, Any],
    context_files: list[tuple[str, str]] | None = None,
) -> str:
    ctx_section = ""
    if context_files:
        blocks = []
        for rel, content in context_files:
            blocks.append(f"### {rel}\n{content[:6000]}")
        ctx_section = "\n## RELEVANT CODE CONTEXT (Read-Only)\n" + "\n\n".join(blocks) + "\n"

    return (
        "## NEW REQUEST TO CHALLENGE\n"
        f"{request_text.strip()}\n\n"
        "## CURRENT PROJECT LEDGER\n"
        f"{json.dumps(ledger, indent=2, ensure_ascii=False)}\n"
        f"{ctx_section}"
    )


def run_review(
    root: Path,
    request_text: str = "",
    preferred_provider: str | None = None,
    emit_packet_only: bool = False,
) -> dict[str, Any]:
    """Run an isolated negative-space blind review bound to current snapshot."""
    cfg = load_config(root)
    ledger = load_ledger(root)
    snap = compute_snapshot(root, include_diff_text=True)
    evidence, evidence_err = load_verified_evidence(root, snap.diff_hash)

    diff_truncated = bool(snap.diff_truncated or len(snap.diff_text) > MAX_DIFF_CHARS)
    coverage = {
        "diff_truncated": diff_truncated,
        "truncated_files": list(snap.truncated_files),
    }

    effective_request = request_text.strip() or str((ledger.get("intent") or {}).get("summary") or "")
    user_prompt = build_review_prompt(
        effective_request,
        ledger,
        snap.diff_text,
        evidence,
        evidence_error=evidence_err,
        diff_hash=snap.diff_hash,
    )

    if emit_packet_only:
        return {
            "mode": "packet_only",
            "diff_hash": snap.diff_hash,
            "evidence_bundle_sha256": evidence.get("bundle_sha256") if evidence else None,
            "coverage": coverage,
            "system_prompt": REVIEW_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
        }

    runtime_before = _hash_govern_runtime(root)
    provider_res = None
    try:
        provider_res = call_stateless_llm(
            cfg.get("review") or {},
            REVIEW_SYSTEM_PROMPT,
            user_prompt,
            preferred_provider=preferred_provider,
        )
    finally:
        # Always re-check snapshot & .govern runtime state on both success and failure paths (INV-004)
        snap_after = compute_snapshot(root, include_diff_text=False)
        runtime_after = _hash_govern_runtime(root)
        if snap_after.diff_hash != snap.diff_hash or runtime_after != runtime_before:
            raise ProviderError(
                "Workspace or .govern runtime state mutated during provider execution (INV-004 violation)."
            )

    raw_obj = extract_json_object(provider_res.text)
    report_diff_hash = raw_obj.get("diff_hash")
    if not isinstance(report_diff_hash, str) or report_diff_hash.strip() != snap.diff_hash:
        raise ValueError(
            "Provider review report missing or mismatched 'diff_hash' "
            f"(got {report_diff_hash!r}, expected {snap.diff_hash!r})."
        )
    expected_ev_sha = evidence.get("bundle_sha256") if evidence else None
    if "evidence_bundle_sha256" not in raw_obj:
        raise ValueError(
            "Provider review report missing required 'evidence_bundle_sha256' field."
        )
    report_ev_sha = raw_obj["evidence_bundle_sha256"]
    if report_ev_sha is not None and not isinstance(report_ev_sha, str):
        raise ValueError(
            "Provider review report 'evidence_bundle_sha256' must be a string or null."
        )
    norm_report_ev_sha = report_ev_sha.strip() if isinstance(report_ev_sha, str) else None
    if norm_report_ev_sha != expected_ev_sha:
        raise ValueError(
            "Provider review report mismatched 'evidence_bundle_sha256' "
            f"(got {norm_report_ev_sha!r}, expected {expected_ev_sha!r})."
        )
    parsed = _validate_review_payload(raw_obj)

    core = {
        "schema_version": 1,
        "timestamp": utc_now(),
        "diff_hash": snap.diff_hash,
        "evidence_bundle_sha256": norm_report_ev_sha,
        "snapshot": snap.to_meta(),
        "coverage": coverage,
        "provider": {
            "name": provider_res.provider_name,
            "type": provider_res.provider_type,
            "model": provider_res.model,
        },
        "request": effective_request,
        "report": parsed,
    }
    record = dict(core)
    record["review_sha256"] = _compute_sig(core)

    save_structured(review_path_for(root, snap.diff_hash), record)
    return record


def ingest_external_review(
    root: Path,
    raw_json_text: str,
    expected_diff_hash: str,
    provider_label: str = "host_subagent",
    request_text: str = "",
) -> dict[str, Any]:
    """Record a blind review produced by an isolated external/host subagent (e.g. Antigravity).

    Requires `expected_diff_hash` from the review packet to match the live workspace
    snapshot hash, requires the report JSON itself to echo `diff_hash` matching
    `expected_diff_hash`, and requires explicit `evidence_bundle_sha256` (string or null)
    echoed by the reviewer rather than silently overwriting from live disk (Fail-Closed, INV-003).
    """
    if not expected_diff_hash or not expected_diff_hash.strip():
        raise ValueError("ingest_external_review requires expected_diff_hash (Fail-Closed).")
    expected = expected_diff_hash.strip()
    snap = compute_snapshot(root, include_diff_text=True)
    if expected != snap.diff_hash:
        raise ValueError(
            f"Stale delegated review rejected: packet diff_hash {expected[:12]} "
            f"!= current workspace {snap.diff_hash[:12]}."
        )
    raw_obj = extract_json_object(raw_json_text)
    report_diff_hash = raw_obj.get("diff_hash")
    if not isinstance(report_diff_hash, str) or report_diff_hash.strip() != expected:
        raise ValueError(
            "Delegated review report missing or mismatched 'diff_hash' "
            f"(got {report_diff_hash!r}, expected {expected!r})."
        )
    if "evidence_bundle_sha256" not in raw_obj:
        raise ValueError(
            "Delegated review report missing required 'evidence_bundle_sha256' field."
        )
    report_ev_sha = raw_obj["evidence_bundle_sha256"]
    if report_ev_sha is not None and not isinstance(report_ev_sha, str):
        raise ValueError(
            "Delegated review report 'evidence_bundle_sha256' must be a string or null."
        )
    persisted_ev_sha = report_ev_sha.strip() if isinstance(report_ev_sha, str) else None
    parsed = _validate_review_payload(raw_obj)
    diff_truncated = bool(snap.diff_truncated or len(snap.diff_text) > MAX_DIFF_CHARS)
    coverage = {
        "diff_truncated": diff_truncated,
        "truncated_files": list(snap.truncated_files),
    }
    core = {
        "schema_version": 1,
        "timestamp": utc_now(),
        "diff_hash": snap.diff_hash,
        "evidence_bundle_sha256": persisted_ev_sha,
        "snapshot": snap.to_meta(),
        "coverage": coverage,
        "provider": {
            "name": provider_label,
            "type": "host_delegated",
            "model": provider_label,
        },
        "request": request_text.strip(),
        "report": parsed,
    }
    record = dict(core)
    record["review_sha256"] = _compute_sig(core)
    save_structured(review_path_for(root, snap.diff_hash), record)
    return record


def load_verified_review(root: Path, diff_hash: str) -> tuple[dict[str, Any] | None, str | None]:
    p = review_path_for(root, diff_hash)
    if not p.exists():
        return None, f"Missing blind review report for snapshot {diff_hash[:12]}."
    try:
        record = load_structured(p)
    except Exception as exc:
        return None, f"Corrupted review report {p}: {exc}"

    if not isinstance(record, dict):
        return None, f"Invalid review report structure in {p}."

    recorded_sig = record.get("review_sha256")
    core = {k: v for k, v in record.items() if k != "review_sha256"}
    if recorded_sig != _compute_sig(core):
        return None, f"Review report integrity check failed (tampered file): {p}"

    if record.get("diff_hash") != diff_hash:
        return None, f"Review diff_hash mismatch in {p}."

    return record, None


def run_brief(
    root: Path,
    request_text: str,
    context_paths: list[str] | None = None,
    preferred_provider: str | None = None,
    emit_packet_only: bool = False,
) -> dict[str, Any]:
    """Run tasteful PM pre-flight blind-spot challenge before coding."""
    cfg = load_config(root)
    ledger = load_ledger(root)

    resolved_root = root.resolve()
    ctx_files: list[tuple[str, str]] = []
    for rel in context_paths or []:
        full = (resolved_root / rel).resolve()
        try:
            full.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"Context path '{rel}' resolves outside repository root '{resolved_root}'."
            ) from exc
        if full.is_file():
            ctx_files.append((rel, full.read_text(encoding="utf-8", errors="replace")))

    user_prompt = build_brief_prompt(request_text, ledger, ctx_files)
    if emit_packet_only:
        return {
            "mode": "packet_only",
            "system_prompt": BRIEF_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
        }

    snap_before = compute_snapshot(root, include_diff_text=False)
    runtime_before = _hash_govern_runtime(root)
    provider_res = None
    try:
        provider_res = call_stateless_llm(
            cfg.get("review") or {},
            BRIEF_SYSTEM_PROMPT,
            user_prompt,
            preferred_provider=preferred_provider,
        )
    finally:
        snap_after = compute_snapshot(root, include_diff_text=False)
        runtime_after = _hash_govern_runtime(root)
        if snap_after.diff_hash != snap_before.diff_hash or runtime_after != runtime_before:
            raise ProviderError(
                "Workspace or .govern runtime state mutated during provider execution (INV-004 violation)."
            )
    parsed = _validate_brief_payload(extract_json_object(provider_res.text))

    ts = utc_now()
    record = {
        "schema_version": 1,
        "timestamp": ts,
        "provider": {
            "name": provider_res.provider_name,
            "type": provider_res.provider_type,
            "model": provider_res.model,
        },
        "request": request_text.strip(),
        "brief": parsed,
    }
    slug = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')}_{secrets.token_hex(3)}"
    save_structured(briefs_dir(root) / f"brief_{slug}.json", record)
    return record
