"""Deterministic verification runner & tamper-evident evidence bundle writer.

Implements INV-003: every verification result is bound to the exact pre-run and
post-run workspace snapshot hash. If the workspace mutates during verification,
or if any configured command fails, or if zero commands are configured, the
result is Fail-Closed (`passed: false`).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from devgovern.config import govern_dir, load_config, load_structured, save_structured, utc_now
from devgovern.snapshot import compute_snapshot

MAX_LOG_CHARS = 32_000


def evidence_dir(root: Path) -> Path:
    return govern_dir(root) / "evidence"


def evidence_path_for(root: Path, diff_hash: str) -> Path:
    return evidence_dir(root) / f"{diff_hash}.json"


def _compute_bundle_sha256(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _truncate(text: str, limit: int = MAX_LOG_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def run_verify(root: Path, selected_names: list[str] | None = None) -> dict[str, Any]:
    cfg = load_config(root)
    all_commands: list[dict[str, Any]] = list(cfg.get("verify", {}).get("commands") or [])
    expected_names = [str(c.get("name") or "unnamed") for c in all_commands]
    expected_specs = [
        {
            "name": str(c.get("name") or "unnamed"),
            "cmd": str(c.get("cmd") or "").strip(),
            "timeout_sec": int(c.get("timeout_sec") or 120),
        }
        for c in all_commands
    ]
    if selected_names:
        wanted = set(selected_names)
        commands = [c for c in all_commands if c.get("name") in wanted]
        partial_run = len(commands) < len(all_commands)
    else:
        commands = all_commands
        partial_run = False

    snap_before = compute_snapshot(root, include_diff_text=False)
    results: list[dict[str, Any]] = []
    executed_specs: list[dict[str, Any]] = []
    all_passed = True
    mutated_during_verify = False

    if not commands:
        all_passed = False

    for entry in commands:
        name = str(entry.get("name") or "unnamed")
        cmd = str(entry.get("cmd") or "").strip()
        timeout_sec = int(entry.get("timeout_sec") or 120)
        executed_specs.append({"name": name, "cmd": cmd, "timeout_sec": timeout_sec})
        if not cmd:
            results.append(
                {
                    "name": name,
                    "cmd": cmd,
                    "exit_code": 2,
                    "duration_sec": 0.0,
                    "stdout": "",
                    "stderr": "Empty verify command in configuration.",
                    "passed": False,
                }
            )
            all_passed = False
            continue

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(root),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_sec,
                check=False,
            )
            duration = round(time.monotonic() - t0, 3)
            stdout = _truncate(proc.stdout.decode("utf-8", errors="replace"))
            stderr = _truncate(proc.stderr.decode("utf-8", errors="replace"))
            passed = proc.returncode == 0
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            duration = round(time.monotonic() - t0, 3)
            stdout = _truncate((exc.stdout or b"").decode("utf-8", errors="replace"))
            stderr = _truncate(
                ((exc.stderr or b"").decode("utf-8", errors="replace"))
                + f"\n[TIMEOUT after {timeout_sec}s]"
            )
            passed = False
            exit_code = 124

        # Check candidate consistency at every command boundary so a setup/cleanup pair
        # cannot temporarily mutate and restore the workspace undetected (INV-003).
        snap_step = compute_snapshot(root, include_diff_text=False)
        if snap_step.diff_hash != snap_before.diff_hash:
            mutated_during_verify = True
            passed = False

        if not passed:
            all_passed = False

        results.append(
            {
                "name": name,
                "cmd": cmd,
                "exit_code": exit_code,
                "duration_sec": duration,
                "stdout": stdout,
                "stderr": stderr,
                "passed": passed,
            }
        )

    snap_after = compute_snapshot(root, include_diff_text=False)
    if snap_before.diff_hash != snap_after.diff_hash:
        mutated_during_verify = True
    if mutated_during_verify:
        all_passed = False

    core: dict[str, Any] = {
        "schema_version": 1,
        "timestamp": utc_now(),
        "snapshot": snap_after.to_meta(),
        "diff_hash": snap_after.diff_hash,
        "mutated_during_verify": mutated_during_verify,
        "partial_run": partial_run,
        "expected_commands": expected_names,
        "executed_commands": [r["name"] for r in results],
        "expected_command_specs": expected_specs,
        "executed_command_specs": executed_specs,
        "commands_configured": len(all_commands),
        "passed": all_passed,
        "results": results,
    }
    bundle = dict(core)
    bundle["bundle_sha256"] = _compute_bundle_sha256(core)

    # Partial runs (--name) are diagnostic only and must never overwrite full-suite gate evidence
    if not partial_run:
        out_path = evidence_path_for(root, snap_after.diff_hash)
        save_structured(out_path, bundle)
    return bundle


def load_verified_evidence(root: Path, diff_hash: str) -> tuple[dict[str, Any] | None, str | None]:
    """Load evidence for `diff_hash` and verify its integrity hash."""
    p = evidence_path_for(root, diff_hash)
    if not p.exists():
        return None, f"Missing verify evidence for snapshot {diff_hash[:12]}."
    try:
        bundle = load_structured(p)
    except Exception as exc:
        return None, f"Corrupted verify evidence file {p}: {exc}"

    if not isinstance(bundle, dict):
        return None, f"Invalid verify evidence structure in {p}."

    recorded_sig = bundle.get("bundle_sha256")
    core = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    expected_sig = _compute_bundle_sha256(core)
    if recorded_sig != expected_sig:
        return None, f"Evidence integrity check failed (tampered file): {p}"

    if bundle.get("diff_hash") != diff_hash:
        return None, f"Evidence diff_hash mismatch in {p}."

    return bundle, None
